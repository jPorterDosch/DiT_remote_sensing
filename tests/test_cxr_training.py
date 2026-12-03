"""Chest X-ray training path (design 8.1 / 8.2): the cxr14 run.py corpus, its identity, the training
wrapper on a synthetic ChestX-ray14 corpus, and the quality-curve scorer. Git-10M run names and resume
records must not change (rule 9). Synthetic data only."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "src"), os.path.dirname(os.path.abspath(__file__))):
    if p not in sys.path:
        sys.path.insert(0, p)

from config_types import AlignConfig, Cxr14Config, Git10MConfig  # noqa: E402
from test_cxr14 import N_TV_PATIENTS, PER_PATIENT, corpus, indexed  # noqa: E402,F401  (fixtures)
from utils import to_jsonable  # noqa: E402


@pytest.fixture(scope="module")
def run_mod():
    return importlib.import_module("run")


def _cfg(run_mod, **kw):
    base = dict(
        task="finetune-diffusion",
        dataset=run_mod.DatasetConfig(name="cxr14", path="/x/arrow"),
        t=[100, 180, 260, 340, 420, 500, 580, 740, 900],
        guidance_scale=1.0,
        mim_loss_weight=0.0,
        mask_ratio=0.0,
        k=28,
        align=AlignConfig(arm="proj", target="medsiglip:448@abc"),
        cxr14=Cxr14Config(index="/x/index_v2.npz"),
    )
    base.update(kw)
    return run_mod.RunConfig(**base)


def test_cxr14_config_is_validated(run_mod):
    c = _cfg(run_mod)
    assert c.make_run_name().startswith(f"cxr14_flux_{c.config_hash()}+42+proj-")
    with pytest.raises(ValueError, match="task must be 'finetune-diffusion'"):
        _cfg(run_mod, task="extract", align=AlignConfig())
    with pytest.raises(ValueError, match="set align.arm"):
        _cfg(run_mod, align=AlignConfig())
    with pytest.raises(ValueError, match="needs cxr14.index"):
        _cfg(run_mod, cxr14=Cxr14Config())
    with pytest.raises(ValueError, match="git10m.* settings are only honored"):  # the existing guard
        _cfg(run_mod, git10m=Git10MConfig(index="/x/git.npz"))
    with pytest.raises(ValueError, match="only honored by dataset.name='cxr14'"):
        _cfg(
            run_mod, dataset=run_mod.DatasetConfig(name="git10m", path="/x"), git10m=Git10MConfig(index="/g")
        )


def test_git10m_identity_is_unchanged_and_cxr14_identity_counts(run_mod):
    g = _cfg(
        run_mod,
        dataset=run_mod.DatasetConfig(name="git10m", path="/x/arrow"),
        align=AlignConfig(arm="fm"),
        git10m=Git10MConfig(index="/x/index_all_cities_unique.npz"),
        cxr14=Cxr14Config(),
    )
    # the Git-10M align hash is the pre-cxr14 formula: no cxr14 key in its payload
    payload = to_jsonable({"align": g.align.identity(), "git10m": g.git10m.identity()})
    old = hashlib.sha1(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:8]
    assert g.align_hash() == old
    # the cxr14 corpus block is part of a cxr14 run's identity, and not of its config hash
    a, b = _cfg(run_mod), _cfg(run_mod, cxr14=Cxr14Config(index="/x/other.npz"))
    assert a.config_hash() == b.config_hash() and a.align_hash() != b.align_hash()


def test_resume_record_gains_the_corpus_only_for_cxr14(run_mod):
    from tasks.align import resume_identity

    g = _cfg(
        run_mod,
        dataset=run_mod.DatasetConfig(name="git10m", path="/x/arrow"),
        align=AlignConfig(arm="fm"),
        git10m=Git10MConfig(index="/x/i.npz"),
        cxr14=Cxr14Config(),
    )
    assert "cxr14" not in resume_identity(g, None)  # existing Git-10M checkpoints still resume
    assert resume_identity(_cfg(run_mod), None)["cxr14"] == {"index": "/x/index_v2.npz", "manifest_dir": ""}


def _wcfg(npz, arrow, **kw):
    base = dict(
        task="finetune-diffusion",
        cxr14=Cxr14Config(index=npz),
        label_fraction=1.0,
        img_size=[32, 32],
        dataset=SimpleNamespace(path=arrow),
        max_samples=None,
        batch_size=4,
        seed=42,
        num_workers=0,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_training_wrapper_views_resume_and_refusals(indexed):  # noqa: F811  (pytest fixture)
    from datasets.cxr14_train import Cxr14Wrapper

    c, npz = indexed
    w = Cxr14Wrapper(_wcfg(npz, c["arrow"]))
    assert w.category_list == [] and w.meas_src is w.train_full
    assert len(w.train_full) + len(w.val_full) == N_TV_PATIENTS * PER_PATIENT
    tr = {w.train_full.raw(i)[0][:8] for i in range(len(w.train_full))}
    va = {w.val_full.raw(i)[0][:8] for i in range(len(w.val_full))}
    assert tr and va and not (tr & va)  # validation patients never train
    assert w.describe["which"] == "train" and w.describe["hflip"] is False
    # resume: the loader positioned at k consumed microbatches yields what a fresh one yields after k
    cfg = _wcfg(npz, c["arrow"])
    fresh = [b["index"].tolist() for b in w.train_loader(cfg, 0)]
    k = 3
    resumed = [b["index"].tolist() for b in w.train_loader(cfg, k)]
    assert resumed[: len(fresh) - k] == fresh[k:]
    small = Cxr14Wrapper(_wcfg(npz, c["arrow"], max_samples=8))
    assert len(small.train) == 8
    with pytest.raises(ValueError, match="training corpus"):
        Cxr14Wrapper(_wcfg(npz, c["arrow"], task="extract"))
    with pytest.raises(ValueError, match="label_fraction"):
        Cxr14Wrapper(_wcfg(npz, c["arrow"], label_fraction=0.5))
    with pytest.raises(ValueError, match="multiple of 32"):
        Cxr14Wrapper(_wcfg(npz, c["arrow"], img_size=[48, 48]))


def test_registry_serves_cxr14():
    import datasets  # noqa: F401
    from registry import DATASETS

    assert "cxr14" in DATASETS and "git10m" in DATASETS


# ----------------------------------------------------------------------------- quality curve
def _cache(path, X, y, paths, ts=(100, 180)):
    """A two-timestep cache: the same features at both timesteps, as run.py writes them (N, T, C)."""
    N, C = X.shape
    feats = np.repeat(X[:, None, :], len(ts), axis=1).astype(np.float32)
    np.savez(path, feats=feats, mods=np.zeros((len(ts), 3, C), np.float32), labels=y,
             paths=np.array(paths), timesteps=np.array(ts))  # fmt: skip


def _curve_data(rng, n_tr=300, n_va=400, d=1500, L=3, signal=3.0):
    y_tr = (rng.random((n_tr, L)) < 0.3).astype(np.int64)
    y_va = (rng.random((n_va, L)) < 0.3).astype(np.int64)
    noise_tr, noise_va = rng.normal(size=(n_tr, d)), rng.normal(size=(n_va, d))
    sig_tr, sig_va = noise_tr.copy(), noise_va.copy()
    for j in range(
        L
    ):  # 20 channels per label (ditf rescales each row over 1,500; > 1446 for its zeroed channels)
        sig_tr[:, 20 * j : 20 * (j + 1)] += signal * y_tr[:, j : j + 1]
        sig_va[:, 20 * j : 20 * (j + 1)] += signal * y_va[:, j : j + 1]
    return (noise_tr, sig_tr, y_tr), (noise_va, sig_va, y_va)


def test_curve_fits_on_train_selects_on_one_val_half_reads_the_other(tmp_path, monkeypatch, capsys):
    from eval import cxr_curve as CC

    monkeypatch.setenv("OVR_N_JOBS", "1")
    monkeypatch.setattr(CC, "C_GRID", (0.01, 1.0))  # speed; the real grid is checked below
    rng = np.random.default_rng(0)
    (ntr, str_, ytr), (nva, sva, yva) = _curve_data(rng)
    ptr = [f"/t/train/{i:04d}.png" for i in range(len(ytr))]
    pva = [f"/t/val/{i:04d}.png" for i in range(len(yva))]
    monkeypatch.setattr(CC, "patients_for", lambda ds, p: np.arange(len(p)) // 2)
    for name, (Xt, Xv) in {"s0": (ntr, nva), "s1": (str_, sva)}.items():
        _cache(tmp_path / f"{name}_tr.npz", Xt, ytr, ptr)
        _cache(tmp_path / f"{name}_va.npz", Xv, yva, pva)
    arg = lambda s, n: f"{s}={tmp_path / f'{n}_tr.npz'},{tmp_path / f'{n}_va.npz'}"  # noqa: E731
    out = tmp_path / "curve.json"
    assert CC.main(["--out", str(out), arg(0, "s0"), arg(2000, "s1")]) == 0
    r = json.loads(out.read_text())
    sel, read = CC.val_halves(np.arange(len(yva)) // 2)
    assert not set(sel) & set(read) and len(sel) + len(read) == len(yva)  # disjoint halves of val
    assert not set(np.arange(len(yva))[sel] // 2) & set(np.arange(len(yva))[read] // 2)  # whole patients
    assert r["n_val_select"] == len(sel) and r["n_val_read"] == len(read) and r["n_train"] == len(ytr)
    assert r["gates"] == {"pairing": True, "null": True} and sorted(r["curve"]) == [
        "concat2t",
        "t100",
        "t180",
    ]
    for v in r["curve"].values():
        assert [c["step"] for c in v] == [0, 2000] and v[1]["auroc_mean"] > 0.8 > v[0]["auroc_mean"]
        assert all(c["C"] in (0.01, 1.0) for c in v)
    assert "CXR_CURVE_OK" in capsys.readouterr().out
    # pairing gate: a snapshot over other val images (reordered) is refused
    _cache(tmp_path / "s2_va.npz", sva[::-1], yva[::-1], pva[::-1])
    _cache(tmp_path / "s2_tr.npz", str_, ytr, ptr)
    assert CC.main(["--out", str(tmp_path / "c2.json"), arg(0, "s0"), arg(4000, "s2")]) == 1
    assert "GATE pairing" in capsys.readouterr().out and not (tmp_path / "c2.json").exists()
    # null gate: if the "permuted" train labels kept their order, the signal survives and the gate fails
    monkeypatch.setattr(
        np.random, "default_rng", lambda seed: SimpleNamespace(permutation=lambda m: np.arange(m))
    )
    assert CC.main(["--out", str(tmp_path / "c3.json"), arg(0, "s1")]) == 1
    assert "GATE null" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="exists"):
        CC.main(["--out", str(out), arg(0, "s0")])


def test_curve_c_grid_is_the_matrix_grid():
    from eval import cxr_curve as CC

    spec = json.load(open(os.path.join(ROOT, "eval", "matrix_specs", "phase13_cxr.json")))
    assert list(CC.C_GRID) == spec["c_grid"]


def test_curve_scores_one_label_set_present_in_both_val_halves():
    from eval import cxr_curve as CC

    y = np.zeros((8, 3), dtype=np.int64)
    y[[0, 4], 0] = 1  # label 0: one positive in each half
    y[[0, 2], 1] = 1  # label 1: both positives in the select half only
    y[:, 2] = 1  # label 2: no negative anywhere
    sel, read = np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7])
    assert list(CC.scored_labels(y, sel, read)) == [0]
