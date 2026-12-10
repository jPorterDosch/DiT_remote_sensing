"""Captioned copy of the geographically held-out reference, for prompted in-domain sampling.

Every arm was trained and scored at the null prompt. The held-out FID row (geo_heldout_ref.py,
$STORE/git10m/fid_ref_geoheldout_n5000) therefore says nothing about what a caption does to an
adapted model. Git-10M ships one caption per row, so the reference rows have captions: this
writes a reference directory in the layout prompt_gen.py --ref reads (the COCO layout of
coco_ref.py), holding the SAME images in the SAME order plus each row's own caption. A prompted
run scored against it is then comparable with the null-prompt row: same reference images, same n.

  * Captions are read from the arrow shards by the (shard, row) of <ref>/rows.csv; the arrow
    img_name must equal the one in rows.csv (the guard geo_heldout_ref.py uses).
  * The PNGs are copied, never re-decoded, and the pixel identity of the copy must equal the
    identity stamped in the source manifest: a reordered or altered copy stops the build.
  * A row with an empty caption stops the build (it would be sampled at a prompt that is neither
    the null embedding nor a caption).

Writes <out>/{00000..}.png, <out>/prompts.json ([{"idx", "shard", "row", "img_name", "datasets",
"caption"}, ...]) and <out>/manifest.json ("size" and "identity" as prompt_gen.py expects, the
source reference, the caption-list sha1 and caption length statistics). The source reference is
only read. Prints GEO_HELDOUT_CAPTIONS_OK.

    python experiments/isaac/git10m/geo_heldout_captions.py \
        --out $STORE/git10m/fid_ref_geoheldout_n5000_captions
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
from datasets.git10m import BATCH_ROWS, shard_name  # noqa: E402
from eval.gen_metrics import image_identity  # noqa: E402

REF = "/lustre/isaac24/scratch/jdosch1/DiT_remote_sensing/git10m/fid_ref_geoheldout_n5000"
ARROW = "/lustre/isaac24/scratch/jdosch1/DiT_remote_sensing/git10m/arrow"


def read_captions(rows: pd.DataFrame, arrow_dir: str) -> list[str]:
    """The caption of every (shard, row) of `rows`, in order. Refuses a row whose arrow img_name differs
    from the one in `rows`, and a missing or blank caption."""
    readers, caps = {}, []
    for k, (s, r, name) in enumerate(zip(rows["shard"], rows["row"], rows["img_name"])):
        s, r = int(s), int(r)
        rd = readers.get(s)
        if rd is None:
            rd = readers[s] = ipc.open_file(pa.memory_map(os.path.join(arrow_dir, shard_name(s))))
        b = rd.get_batch(r // BATCH_ROWS)
        j = r % BATCH_ROWS
        got = b.column("img_name")[j].as_py()
        if got != name:
            raise SystemExit(f"shard {s} row {r}: arrow img_name {got!r} != rows.csv {name!r}")
        cap = b.column("caption")[j].as_py()
        if not isinstance(cap, str) or not cap.strip():
            raise SystemExit(f"shard {s} row {r} (reference image {k}): no caption")
        caps.append(cap.strip())
    return caps


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", default=REF, help="geo_heldout_ref.py output directory (read only)")
    ap.add_argument("--arrow-dir", default=ARROW)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out) and os.listdir(a.out):
        raise SystemExit(f"{a.out} exists and is not empty: references are never overwritten")
    if os.path.realpath(a.out) == os.path.realpath(a.ref):
        raise SystemExit("--out is the source reference")
    src = json.load(open(os.path.join(a.ref, "manifest.json")))
    rows = pd.read_csv(os.path.join(a.ref, "rows.csv"))
    if len(rows) != src["n"]:
        raise SystemExit(f"{a.ref}: rows.csv has {len(rows)} rows, manifest n = {src['n']}")
    caps = read_captions(rows, a.arrow_dir)
    print(f"{len(caps)} captions read, {len(set(caps))} distinct", flush=True)

    os.makedirs(a.out, exist_ok=True)
    arrs = []
    for k in range(len(rows)):
        dst = os.path.join(a.out, f"{k:05d}.png")
        shutil.copyfile(os.path.join(a.ref, f"{k:05d}.png"), dst)
        arrs.append(np.asarray(Image.open(dst).convert("RGB")))
    ident = image_identity(np.stack(arrs))
    if ident != src["identity"]:
        raise SystemExit(
            f"GEO_HELDOUT_CAPTIONS_FAIL: copied images {ident} != source identity {src['identity']}"
        )
    print(f"identity check PASS: {ident}", flush=True)
    prompts = [
        {
            "idx": k,
            "shard": int(rows["shard"][k]),
            "row": int(rows["row"][k]),
            "img_name": rows["img_name"][k],
            "datasets": rows["datasets"][k],
            "caption": caps[k],
        }
        for k in range(len(rows))
    ]
    with open(os.path.join(a.out, "prompts.json"), "w") as f:
        json.dump(prompts, f, indent=1, ensure_ascii=False)
    words = np.array([len(c.split()) for c in caps])
    man = {
        "kind": "geo-heldout reference with each row's own Git-10M caption (same images, same order as source_ref)",
        "source_ref": os.path.abspath(a.ref),
        "source_kind": src.get("kind"),
        "arrow_dir": a.arrow_dir,
        "n": len(rows),
        "size": int(src["img_size"]),
        "identity": ident,
        # same definition as prompt_gen.captions_sha1 (the value a prompted run stamps for the full list)
        "captions_sha1": hashlib.sha1(json.dumps(caps, ensure_ascii=False).encode()).hexdigest(),
        "captions_distinct": len(set(caps)),
        "caption_words": {
            "min": int(words.min()),
            "median": float(np.median(words)),
            "mean": float(words.mean()),
            "max": int(words.max()),
        },
    }
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    print(json.dumps(man, indent=1))
    print(f"GEO_HELDOUT_CAPTIONS_OK n={man['n']} size={man['size']} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
