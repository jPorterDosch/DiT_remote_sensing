"""geo_heldout_captions.py on a synthetic arrow shard and a synthetic reference: the captions follow the
(shard, row) of rows.csv, the copy keeps the source pixel identity, and each guard fires on the mismatch
it exists to catch. CPU only."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "experiments", "isaac", "git10m")):
    if p not in sys.path:
        sys.path.insert(0, p)

import geo_heldout_captions as C  # noqa: E402
import prompt_gen as PG  # noqa: E402
from datasets import git10m as G  # noqa: E402
from eval.gen_metrics import image_identity  # noqa: E402

N_ROWS = 150  # three 64-row batches: rows past the first batch must resolve
PICK = [3, 70, 149]  # reference rows, one per batch


def _shard(path, names, caps):
    with pa.OSFile(str(path), "wb") as sink:
        w = ipc.new_file(sink, G.SCHEMA)
        for off in range(0, len(names), G.BATCH_ROWS):
            n = len(names[off : off + G.BATCH_ROWS])
            w.write_batch(
                pa.RecordBatch.from_pydict(
                    {
                        "img_name": names[off : off + G.BATCH_ROWS],
                        "image_bytes": [b"x"] * n,
                        "caption": caps[off : off + G.BATCH_ROWS],
                        "resolution": ["1"] * n,
                        "Google_location": [None] * n,
                        "img_quality_score": [0.5] * n,
                    },
                    schema=G.SCHEMA,
                )
            )
        w.close()


@pytest.fixture
def world(tmp_path):
    arrow = tmp_path / "arrow"
    arrow.mkdir()
    names = [f"Google-10-10_{i}_5.jpg" for i in range(N_ROWS)]
    caps = [f" caption of row {i} " for i in range(N_ROWS)]  # padded: the builder strips
    _shard(arrow / G.shard_name(0), names, caps)
    ref = tmp_path / "ref"
    ref.mkdir()
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 255, (len(PICK), 8, 8, 3), dtype=np.uint8)
    for k in range(len(PICK)):
        Image.fromarray(imgs[k]).save(ref / f"{k:05d}.png")
    rows = pd.DataFrame(
        {"shard": 0, "row": PICK, "img_name": [names[r] for r in PICK], "datasets": ["m_eurosat"] * len(PICK)}
    )
    rows.to_csv(ref / "rows.csv", index=False)
    man = {"kind": "synthetic", "n": len(PICK), "img_size": 8, "identity": image_identity(imgs)}
    (ref / "manifest.json").write_text(json.dumps(man))
    return tmp_path, arrow, ref, names


def _run(tmp, arrow, ref, out="out"):
    return C.main(["--ref", str(ref), "--arrow-dir", str(arrow), "--out", str(tmp / out)])


def test_end_to_end(world):
    tmp, arrow, ref, names = world
    assert _run(tmp, arrow, ref) == 0
    prompts = json.load(open(tmp / "out" / "prompts.json"))
    assert [p["caption"] for p in prompts] == [f"caption of row {r}" for r in PICK]
    assert [(p["idx"], p["row"], p["img_name"]) for p in prompts] == [
        (k, r, names[r]) for k, r in enumerate(PICK)
    ]
    man = json.load(open(tmp / "out" / "manifest.json"))
    src = json.load(open(ref / "manifest.json"))
    assert man["size"] == 8 and man["n"] == len(PICK) and man["identity"] == src["identity"]
    assert man["captions_sha1"] == PG.captions_sha1([p["caption"] for p in prompts])
    for k in range(len(PICK)):  # byte copies of the source PNGs
        assert (tmp / "out" / f"{k:05d}.png").read_bytes() == (ref / f"{k:05d}.png").read_bytes()
    with pytest.raises(SystemExit, match="never overwritten"):
        _run(tmp, arrow, ref)


def test_refuses_a_row_that_names_another_image(world):
    tmp, arrow, ref, names = world
    rows = pd.read_csv(ref / "rows.csv")
    rows.loc[1, "img_name"] = names[71]  # row 70 holds names[70]
    rows.to_csv(ref / "rows.csv", index=False)
    with pytest.raises(SystemExit, match="arrow img_name"):
        _run(tmp, arrow, ref)


def test_refuses_a_blank_caption(world):
    tmp, arrow, ref, names = world
    caps = [f"caption of row {i}" for i in range(N_ROWS)]
    caps[149] = "  "
    os.remove(arrow / G.shard_name(0))
    _shard(arrow / G.shard_name(0), names, caps)
    with pytest.raises(SystemExit, match="no caption"):
        _run(tmp, arrow, ref)


def test_refuses_images_that_differ_from_the_source_identity(world):
    tmp, arrow, ref, _ = world
    a, b = (ref / "00000.png").read_bytes(), (ref / "00001.png").read_bytes()
    (ref / "00000.png").write_bytes(b)  # swapped order: same images, different identity
    (ref / "00001.png").write_bytes(a)
    with pytest.raises(SystemExit, match="GEO_HELDOUT_CAPTIONS_FAIL"):
        _run(tmp, arrow, ref)


def test_refuses_a_row_count_that_differs_from_the_manifest(world):
    tmp, arrow, ref, _ = world
    pd.read_csv(ref / "rows.csv").iloc[:2].to_csv(ref / "rows.csv", index=False)
    with pytest.raises(SystemExit, match="manifest n"):
        _run(tmp, arrow, ref)
