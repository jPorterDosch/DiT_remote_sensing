"""scale_ladder.py: the tile-chain logic, the schedule truncation, the statistics, and the guard that keeps
arms comparable, plus `run` and `report` end to end on a stub model (CPU, no FLUX weights). Each guard is fed
the mismatch it exists to catch (CLAUDE.md rule 6)."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments", "isaac", "git10m"))
import scale_ladder as SL  # noqa: E402


# ------------------------------------------------------------------------------------------ tiles
def test_parse_loc_accepts_a_tile_and_refuses_malformed_ones():
    assert SL.parse_loc("10_511_340") == (10, 511, 340)
    for bad in ("10_511", "10_511_340_1", "a_b_c", "10_1024_0", "10_0_1024", "3_-1_0"):
        with pytest.raises(ValueError):
            SL.parse_loc(bad)


def test_ancestors_follow_the_quadtree_and_match_a_real_chain():
    # the first held-out chain of job 6596059 (London): z18 130944_87232 up to z10 511_340
    ch = SL.ancestors((18, 130944, 87232), 10)
    assert ch[0] == (18, 130944, 87232) and ch[-1] == (10, 511, 340)
    assert ch[1] == (17, 65472, 43616) and ch[4] == (14, 8184, 5452)
    assert [z for z, _, _ in ch] == list(range(18, 9, -1))
    with pytest.raises(ValueError):
        SL.ancestors((9, 0, 0), 10)


def _chain(x18, y18, zmin=10, zmax=18):
    return SL.ancestors((zmax, x18, y18), zmin)


def test_full_chains_needs_every_level():
    full = set(_chain(130944, 87232))
    assert SL.full_chains(full) == [sorted(full)]
    for missing_zoom in (10, 14, 17):
        partial = {t for t in full if t[0] != missing_zoom}
        assert SL.full_chains(partial) == [], f"a chain without zoom {missing_zoom} must not count"
    # a neighbouring fine tile under the same parents is a second chain; coarse order, sorted
    two = full | {(18, 130945, 87232)}
    got = SL.full_chains(two)
    assert len(got) == 2 and all([z for z, _, _ in c] == list(range(10, 19)) for c in got)
    assert got == sorted(got) and got[0][:-1] == got[1][:-1]
    # works on a dict keyed by tile (how prepare() calls it)
    assert SL.full_chains({t: i for i, t in enumerate(sorted(two))}) == got


def test_stride_pick_is_deterministic_spread_and_refuses_short_lists():
    items = list(range(100))
    assert SL.stride_pick(items, 4) == [0, 25, 50, 75]
    assert SL.stride_pick(items, 100) == items
    assert SL.stride_pick(items, 3) == SL.stride_pick(items, 3)
    with pytest.raises(ValueError):
        SL.stride_pick(items, 101)
    with pytest.raises(ValueError):
        SL.stride_pick(items, 0)


# --------------------------------------------------------------------------------------- schedule
def test_truncated_schedule_starts_at_the_first_step_not_above_t():
    ts = [1.0, 0.9, 0.7, 0.5, 0.3, 0.1, 0.0]
    assert SL.truncated_schedule(ts, 0.5) == [0.5, 0.3, 0.1, 0.0]
    assert SL.truncated_schedule(ts, 0.6) == [0.5, 0.3, 0.1, 0.0]  # never noisier than asked
    assert SL.truncated_schedule(ts, 1.0) == ts
    assert SL.truncated_schedule(ts, 0.1) == [0.1, 0.0]


def test_truncated_schedule_refuses_bad_input():
    ts = [1.0, 0.5, 0.0]
    for bad_t in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            SL.truncated_schedule(ts, bad_t)
    with pytest.raises(ValueError):
        SL.truncated_schedule([0.0, 0.5, 1.0], 0.5)  # ascending
    with pytest.raises(ValueError):
        SL.truncated_schedule([1.0, 0.5, 0.2], 0.5)  # does not end at 0
    with pytest.raises(ValueError):
        SL.truncated_schedule(ts, 1e-6)  # only the final 0 is left: no step


def test_noise_seed_is_distinct_per_tile_and_per_seed():
    seeds = {SL.noise_seed(s, i) for s in range(3) for i in range(5000)}
    assert len(seeds) == 3 * 5000


# ------------------------------------------------------------------------------------- statistics
def test_per_image_mse_and_psnr():
    a = np.zeros((2, 3, 4), dtype=np.float32)
    b = a.copy()
    b[1] += 2.0
    assert SL.per_image_mse(a, b).tolist() == [0.0, 4.0]
    u = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    v = u.copy()
    v[1] = 255
    p = SL.psnr_uint8(u, v)
    assert np.isinf(p[0]) and p[1] == pytest.approx(0.0)
    # uint8 inputs must not wrap around when subtracted
    assert SL.per_image_mse(np.array([[0]], dtype=np.uint8), np.array([[255]], dtype=np.uint8))[0] == 255.0**2


def test_paired_bootstrap_covers_a_known_shift_and_straddles_zero_for_noise():
    rng = np.random.default_rng(0)
    shifted = SL.paired_bootstrap(rng.normal(0.5, 1.0, 400), n_boot=2000)
    assert shifted["n"] == 400 and shifted["lo"] > 0 and shifted["lo"] < shifted["mean"] < shifted["hi"]
    null = SL.paired_bootstrap(rng.normal(0.0, 1.0, 400), n_boot=2000)
    assert null["lo"] < 0 < null["hi"]
    for bad in (np.array([1.0]), np.array([1.0, np.nan]), np.zeros((2, 2))):
        with pytest.raises(ValueError):
            SL.paired_bootstrap(bad)


def test_spearman_trend_detects_a_planted_trend_and_not_noise():
    rng = np.random.default_rng(1)
    zoom = np.repeat(np.arange(10, 19), 60).astype(float)
    worse_coarse = (18 - zoom) * 0.05 + rng.normal(0, 0.2, zoom.size)  # difference grows toward coarse zoom
    tr = SL.spearman_trend(zoom, worse_coarse, n_boot=300)
    assert tr["rho"] < 0 and tr["hi"] < 0
    flat = SL.spearman_trend(zoom, rng.normal(0, 0.2, zoom.size), n_boot=300)
    assert flat["lo"] < 0 < flat["hi"]
    with pytest.raises(ValueError):
        SL.spearman_trend(np.full(10, 12.0), rng.normal(size=10))
    with pytest.raises(ValueError):
        SL.spearman_trend(zoom, worse_coarse[:-1])


def _rows(per_zoom=30, zooms=(10, 14, 18), ladder=3):
    recs = [{"kind": "zoom", "site": -1, "zoom": z} for z in zooms for _ in range(per_zoom)]
    recs += [{"kind": "ladder", "site": 0, "zoom": z} for z in zooms[:ladder]]
    return pd.DataFrame(recs)


def test_summarize_uses_only_the_zoom_sample_and_pairs_against_the_base():
    rows = _rows()
    n = len(rows)
    rng = np.random.default_rng(2)
    base = rng.uniform(0.5, 1.0, (n, len(SL.T_GRID)))
    arm = base - 0.1
    arm[(rows["kind"] == "ladder").to_numpy()] = 99.0  # ladder rows must not enter the per-zoom statistic
    s = SL.summarize(rows, {"pretrained": base, "naive-s42": arm}, n_boot=500)
    assert sorted(s) == [f"{t:.2f}" for t in SL.T_GRID]
    for t in s:
        assert sorted(s[t]) == ["10", "14", "18"]
        for z in s[t]:
            cell = s[t][z]["naive-s42"]
            assert cell["n"] == 30
            assert cell["diff_vs_base"]["mean"] == pytest.approx(-0.1)
            assert cell["diff_vs_base"]["hi"] < 0
            assert "diff_vs_base" not in s[t][z]["pretrained"]
    with pytest.raises(ValueError):
        SL.summarize(rows, {"naive-s42": arm})  # no base arm: the paired statistic is undefined


def test_trends_reads_a_planted_zoom_dependence():
    rows = _rows(per_zoom=60, zooms=(10, 12, 14, 16, 18))
    n = len(rows)
    rng = np.random.default_rng(3)
    base = rng.uniform(0.5, 1.0, (n, len(SL.T_GRID)))
    arm = base + ((18 - rows["zoom"].to_numpy()) * 0.02)[:, None] + rng.normal(0, 0.01, base.shape)
    tr = SL.trends(rows, {"pretrained": base, "fm-s42": arm}, n_boot=200)
    assert all(tr[t]["fm-s42"]["hi"] < 0 for t in tr) and "pretrained" not in tr["0.50"]


# ------------------------------------------------------------------------------------------ guards
def _man(**kw):
    m = {
        "tiles_sha1": "aa",
        "xt_sha1": "bb",
        "t_grid": [0.25, 0.5, 0.75],
        "ladder_t": [0.5, 0.75],
        "steps": 28,
        "guidance": 1.0,
        "img_size": 224,
        "n_tiles": 1845,
        "gates": {"loss_finite": True, "target_sign": True},
    }
    m.update(kw)
    return m


def test_check_same_inputs_passes_identical_arms():
    assert SL.check_same_inputs({"pretrained": _man(), "naive-s42": _man()}) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("tiles_sha1", "zz"),
        ("xt_sha1", "zz"),
        ("t_grid", [0.25, 0.5]),
        ("ladder_t", [0.5]),
        ("steps", 50),
        ("guidance", 3.5),
        ("img_size", 256),
        ("n_tiles", 9),
    ],
)
def test_check_same_inputs_fires_on_each_mismatch(field, value):
    problems = SL.check_same_inputs({"pretrained": _man(), "naive-s42": _man(**{field: value})})
    assert len(problems) == 1 and field in problems[0]


def test_check_same_inputs_fires_on_a_failed_or_missing_gate():
    bad = _man(gates={"loss_finite": True, "target_sign": False})
    assert any("target_sign" in p for p in SL.check_same_inputs({"pretrained": _man(), "fm-s42": bad}))
    assert any(
        "no gates" in p for p in SL.check_same_inputs({"pretrained": _man(), "fm-s42": _man(gates={})})
    )
    # a gate stored as a truthy non-bool (e.g. the string "PASS") is not a pass
    odd = _man(gates={"loss_finite": "PASS"})
    assert SL.check_same_inputs({"pretrained": _man(), "fm-s42": odd})


def test_load_tiles_refuses_a_modified_tile_set(tmp_path):
    from PIL import Image

    rng = np.random.default_rng(4)
    arr = rng.integers(0, 256, (3, 8, 8, 3), dtype=np.uint8)
    for k, im in enumerate(arr):
        Image.fromarray(im).save(tmp_path / f"{k:05d}.png")
    pd.DataFrame({"kind": ["zoom"] * 3, "zoom": [10, 11, 12]}).to_csv(tmp_path / "rows.csv", index=False)
    import json

    (tmp_path / "manifest.json").write_text(
        json.dumps({"n": 3, "tiles_sha1": SL.image_sha1(arr), "img_size": 8})
    )
    got, rows, man = SL.load_tiles(str(tmp_path))
    assert (got == arr).all() and len(rows) == 3 and man["n"] == 3
    changed = arr[1].copy()
    changed[0, 0, 0] ^= 1
    Image.fromarray(changed).save(tmp_path / "00001.png")
    with pytest.raises(SystemExit):
        SL.load_tiles(str(tmp_path))


def test_report_and_prepare_refuse_to_overwrite(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "something").write_text("x")
    with pytest.raises(SystemExit):
        SL.main(["report", "--tiles", str(tmp_path), "--runs", str(tmp_path), "--out", str(out)])
    with pytest.raises(SystemExit):
        SL.main(["prepare", "--out", str(out)])
    assert sorted(os.listdir(out)) == ["something"]


def test_cli_grid_is_fixed_and_arms_are_labelled():
    assert SL.T_GRID == (0.25, 0.5, 0.75) and SL.LADDER_T == (0.5, 0.75)
    assert SL.ARM_LABELS["naive-s42"] == "Joint" and SL.BASE_ARM in SL.ARM_LABELS


def test_read_google_accepts_a_manifest_without_locations_only_if_it_holds_no_google_tile(tmp_path):
    full = pd.DataFrame(
        {
            "shard": [0, 0, 3],
            "row": [5, 6, 7],
            "img_name": ["Google-10-10_0_218.jpg", "Google-11-11_1_437.jpg", "SSL4EO-x.jpg"],
            "google_location": ["10_0_218", "11_1_437", ""],
            "source": ["google_tile", "google_tile", "ssl4eo"],
        }
    )
    full.to_csv(tmp_path / "retained.csv", index=False)
    got = SL._read_google(str(tmp_path), "retained.csv")
    assert got[["zoom", "x", "y"]].to_numpy().tolist() == [[10, 0, 218], [11, 1, 437]]
    # the shape of the shipped unassessable.csv: no google_location column
    un = pd.DataFrame(
        {"shard": [9], "row": [1], "img_name": ["Million-AID-test-P0.jpg"], "source": ["million_aid"]}
    )
    un.to_csv(tmp_path / "unassessable.csv", index=False)
    empty = SL._read_google(str(tmp_path), "unassessable.csv")
    assert len(empty) == 0 and set(got.columns) == set(empty.columns)
    both = pd.concat([got, empty], ignore_index=True)
    assert both["zoom"].dtype == np.int64 and len(both) == 2
    for col, val in (("source", "google_tile"), ("img_name", "Google-18-18_1_1.jpg")):
        un.assign(**{col: [val]}).to_csv(tmp_path / "bad.csv", index=False)
        with pytest.raises(SystemExit, match="Google tiles but no google_location"):
            SL._read_google(str(tmp_path), "bad.csv")
    full.drop(columns="shard").to_csv(tmp_path / "short.csv", index=False)
    with pytest.raises(SystemExit, match="missing"):
        SL._read_google(str(tmp_path), "short.csv")


# ------------------------------------------------------------------ run + report on a stub model
IMG = 32  # latent 4 x 4, packed sequence of 4 tokens


def _stub_tiles(tmp_path, zooms=(10, 14, 18), per_zoom=4):
    """Blocky tiles (constant 8 x 8 blocks): the stub VAE below round-trips them exactly."""
    import json

    from PIL import Image

    recs = [
        {"kind": "zoom", "site": -1, "status": "held-out", "zoom": z} for z in zooms for _ in range(per_zoom)
    ]
    recs += [{"kind": "ladder", "site": 0, "status": "held-out", "zoom": z} for z in zooms]
    blocks = np.random.default_rng(7).integers(0, 256, (len(recs), IMG // 8, IMG // 8, 3), dtype=np.uint8)
    arr = blocks.repeat(8, axis=1).repeat(8, axis=2)
    d = tmp_path / "tiles"
    d.mkdir()
    for k, im in enumerate(arr):
        Image.fromarray(im).save(d / f"{k:05d}.png")
    pd.DataFrame(recs).to_csv(d / "rows.csv", index=False)
    (d / "manifest.json").write_text(
        json.dumps({"n": len(recs), "tiles_sha1": SL.image_sha1(arr), "img_size": IMG, "per_zoom": per_zoom})
    )
    return str(d), arr


def _stub_featurizer(scale=1.0, fail_after=None):
    """Stand-in for prompt_gen.build_model: the 'velocity' is scale * x_t, which correlates with the true
    target noise - x0 when the latents are small (they are: 0.3 * pixels), so scale > 0 passes the target
    gates and scale < 0 must fail them. The VAE is 8 x 8 average pooling and its exact inverse on blocks."""
    import types

    import torch

    class AE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.reg = types.SimpleNamespace(sample=True)
            self.sample_seen = []

        def encode(self, x):
            self.sample_seen.append(self.reg.sample)
            return 0.3 * torch.nn.functional.avg_pool2d(x, 8)

        def decode(self, z):
            return torch.nn.functional.interpolate(z / 0.3, scale_factor=8, mode="nearest")

    class Flux(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []

        def forward(self, img, img_ids, txt, txt_ids, y, timesteps, guidance):
            assert img.shape[0] == img_ids.shape[0] == txt.shape[0] == txt_ids.shape[0] == y.shape[0]
            self.calls.append((float(timesteps[0]), float(guidance[0])))
            if fail_after is not None and len(self.calls) > fail_after:
                raise RuntimeError("stub: this forward is broken")
            return scale * img

    return types.SimpleNamespace(
        model=Flux(),
        ae=AE(),
        null_prompt_embeds=torch.zeros(1, 4, 8),
        text_ids=torch.zeros(1, 4, 3),
        vec=torch.zeros(1, 8),
    )


def _run(monkeypatch, tiles, out, tag, feat, seed=0):
    import prompt_gen
    import torch

    monkeypatch.setattr(torch.backends.cudnn, "deterministic", torch.backends.cudnn.deterministic)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark)
    monkeypatch.setattr(prompt_gen, "build_model", lambda ckpt, guidance, img, s: feat)
    return SL.main(
        ["run", "--tag", tag, "--tiles", tiles, "--out", str(out), "--batch", "4", "--steps", "8",
         "--seed", str(seed), "--device", "cpu"]
    )  # fmt: skip


def test_run_and_report_end_to_end_on_a_stub_model(tmp_path, monkeypatch):
    import json

    import torch

    tiles, arr = _stub_tiles(tmp_path)
    n = len(arr)
    base, joint = _stub_featurizer(1.0), _stub_featurizer(0.5)
    assert _run(monkeypatch, tiles, tmp_path / "pretrained", "pretrained", base) == 0
    assert _run(monkeypatch, tiles, tmp_path / "naive-s42", "naive-s42", joint) == 0
    # the posterior mean is used while encoding, and the sampler's setting is put back afterwards
    assert base.ae.sample_seen and not any(base.ae.sample_seen) and base.ae.reg.sample is True
    assert {g for _, g in base.model.calls} == {1.0}
    m0 = json.load(open(tmp_path / "pretrained" / "manifest.json"))
    m1 = json.load(open(tmp_path / "naive-s42" / "manifest.json"))
    assert m0["xt_sha1"] == m1["xt_sha1"] and m0["device"] == "cpu" and m0["n_tiles"] == n
    assert all(v is True for v in m0["gates"].values()) and len(m0["gates"]) == 4
    assert set(m0["ladder_start"]) == {"0.50", "0.75"}
    assert all(
        m0["ladder_start"][k]["t"] <= float(k) and m0["ladder_start"][k]["steps"] >= 1
        for k in m0["ladder_start"]
    )
    assert len(os.listdir(tmp_path / "pretrained" / "ladder")) == 3 * len(SL.LADDER_T)
    # the stored loss is the flow-matching objective, recomputed here from the tiles and the noise rule alone
    got = np.load(tmp_path / "pretrained" / "loss.npz")["loss"]
    assert got.shape == (n, len(SL.T_GRID)) and np.isfinite(got).all()
    blocks = torch.from_numpy(arr[:, ::8, ::8, :].copy()).permute(0, 3, 1, 2).float()
    x0 = (0.3 * (blocks / 127.5 - 1.0)).to(torch.bfloat16)
    eps = torch.cat(
        [
            torch.randn((1, *x0.shape[1:]), generator=torch.Generator().manual_seed(SL.noise_seed(0, i)))
            for i in range(n)
        ]
    ).to(torch.bfloat16)
    for j, t in enumerate(SL.T_GRID):
        x_t = (t * eps.float() + (1.0 - t) * x0.float()).to(torch.bfloat16)
        want = ((x_t.float() - (eps - x0).float()) ** 2).flatten(1).mean(1).numpy()
        np.testing.assert_allclose(got[:, j], want, rtol=1e-3)
    # an existing run directory is never overwritten
    with pytest.raises(SystemExit):
        _run(monkeypatch, tiles, tmp_path / "pretrained", "pretrained", _stub_featurizer(1.0))
    out = tmp_path / "report"
    rc = SL.main(
        [
            "report",
            "--tiles",
            tiles,
            "--runs",
            str(tmp_path / "pretrained"),
            str(tmp_path / "naive-s42"),
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    names = set(os.listdir(out))
    assert {"summary.json", "summary.md", "loss_vs_zoom.png"} <= names
    assert sum(x.startswith("ladder_site0_") for x in names) == len(SL.LADDER_T)
    summ = json.load(open(out / "summary.json"))
    assert summ["arms"] == ["naive-s42", "pretrained"] and set(summ["summary"]["0.50"]) == {"10", "14", "18"}
    assert summ["summary"]["0.50"]["14"]["naive-s42"]["n"] == 4  # the ladder rows are not in the zoom sample


def test_run_fails_its_gate_on_a_sign_flipped_model_and_report_refuses_it(tmp_path, monkeypatch):
    import json

    tiles, _ = _stub_tiles(tmp_path)
    assert _run(monkeypatch, tiles, tmp_path / "pretrained", "pretrained", _stub_featurizer(1.0)) == 0
    assert _run(monkeypatch, tiles, tmp_path / "fm-s42", "fm-s42", _stub_featurizer(-1.0)) == 1
    gates = json.load(open(tmp_path / "fm-s42" / "manifest.json"))["gates"]
    assert gates["target_sign"] is False and gates["loss_finite"] is True
    out = tmp_path / "report"
    rc = SL.main(
        [
            "report",
            "--tiles",
            tiles,
            "--runs",
            str(tmp_path / "pretrained"),
            str(tmp_path / "fm-s42"),
            "--out",
            str(out),
        ]
    )
    assert rc == 1 and not out.exists()


def test_report_refuses_arms_scored_on_different_noise(tmp_path, monkeypatch, capsys):
    tiles, _ = _stub_tiles(tmp_path)
    assert _run(monkeypatch, tiles, tmp_path / "pretrained", "pretrained", _stub_featurizer(1.0)) == 0
    assert _run(monkeypatch, tiles, tmp_path / "naive-s42", "naive-s42", _stub_featurizer(0.5), seed=1) == 0
    out = tmp_path / "report"
    rc = SL.main(
        [
            "report",
            "--tiles",
            tiles,
            "--runs",
            str(tmp_path / "pretrained"),
            str(tmp_path / "naive-s42"),
            "--out",
            str(out),
        ]
    )
    assert rc == 1 and not out.exists() and "xt_sha1" in capsys.readouterr().out


def test_preflight_stops_a_broken_ladder_path_before_anything_is_written(tmp_path, monkeypatch):
    tiles, _ = _stub_tiles(tmp_path)
    # forward calls 1..3 are the preflight's loss at T_GRID; call 4 is its first ladder step
    feat = _stub_featurizer(1.0, fail_after=len(SL.T_GRID))
    with pytest.raises(RuntimeError, match="stub"):
        _run(monkeypatch, tiles, tmp_path / "pretrained", "pretrained", feat)
    assert len(feat.model.calls) == len(SL.T_GRID) + 1 and not (tmp_path / "pretrained").exists()
    # the leftovers of a failed run are not written over either
    (tmp_path / "pretrained" / "ladder").mkdir(parents=True)
    (tmp_path / "pretrained" / "ladder" / "t0.50_00000.png").write_bytes(b"partial")
    with pytest.raises(SystemExit, match="not empty"):
        _run(monkeypatch, tiles, tmp_path / "pretrained", "pretrained", _stub_featurizer(1.0))
    assert (tmp_path / "pretrained" / "ladder" / "t0.50_00000.png").read_bytes() == b"partial"
