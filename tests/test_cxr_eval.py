"""Chest X-ray evaluation (design 8.4 / 9.4 / 9.5): AUROC selection and scoring in the probe and the
matrix, the patient-level bootstrap, the split-label rule, the probe-instrument gates, and the store
guard on matrix cells. GEO-Bench cells must be unchanged. Synthetic data only."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval import cxr_gates as G  # noqa: E402
from eval import cxr_stats as S  # noqa: E402
from eval import matrix as M  # noqa: E402
from eval import protocols as P  # noqa: E402


def _ml(rng, sizes=(300, 150, 150), d=10, L=3, strength=1.5):
    """Multi-hot splits sharing one label rule; every label has both classes in val and test."""
    w = rng.normal(size=(d, L))
    out = []
    for n in sizes:
        X = rng.normal(size=(n, d))
        y = ((X @ w * strength + rng.normal(size=(n, L))) > 0).astype(np.int64)
        out.append((X, y))
    return out


@pytest.fixture
def store(tmp_path, monkeypatch):
    s = tmp_path / "cxr"
    s.mkdir()
    os.chmod(s, 0o700)
    monkeypatch.setenv("CXR_STORE", str(s))
    monkeypatch.setenv("OVR_N_JOBS", "1")
    return s


# ----------------------------------------------------------------------------- AUROC (gate 9.5)
def test_auroc_matches_sklearn_with_ties_and_counts_degenerate_labels():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (500, 4))
    proba = np.round(rng.random((500, 4)), 1)  # heavy ties
    r = P.auroc_per_label(y, proba, ytr=np.c_[np.zeros((50, 1)), rng.integers(0, 2, (50, 3))])
    for j in range(4):
        assert abs(r["auroc_per_label"][j] - roc_auc_score(y[:, j], proba[:, j])) < 1e-12
    assert r["auroc_n_degenerate"] == 1  # label 0 has no positive in the training draw


def test_run_official_selects_by_auroc_only_when_asked():
    rng = np.random.default_rng(1)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = _ml(rng)
    cands = {"junk": tuple(rng.normal(size=X.shape) for X in (Xtr, Xva, Xte)), "good": (Xtr, Xva, Xte)}
    _, _, sel, table, proba = P.run_official(
        cands, ytr, yva, yte, c_grid=(0.01, 1.0), select="auroc", return_proba=True
    )
    best = max(table, key=lambda r: r["val_acc"])
    assert sel["candidate"] == best["candidate"] == "good" and sel["select_metric"] == "auroc"
    assert all("val_micro_f1" in r for r in table) and proba.shape == yte.shape
    assert sel["auroc_mean"] == P.auroc_per_label(yte, proba)["auroc_mean"]
    _, _, sel_m, table_m = P.run_official(cands, ytr, yva, yte, c_grid=(0.01, 1.0))
    assert sel_m["select_metric"] == "metric" and "val_micro_f1" not in table_m[0]  # GEO-Bench path unchanged
    with pytest.raises(ValueError, match="auroc needs multi-hot"):
        P.run_official(cands, ytr[:, 0], yva[:, 0], yte[:, 0], select="auroc")


# ----------------------------------------------------------------------------- statistics
def test_units_split_rule_and_bootstrap(tmp_path, monkeypatch):
    root = tmp_path / "tree"
    root.mkdir()
    rows = ["name,split,patient,draw_rank,src_w,src_h,padded,side,source_ref"]
    rows += [f"img{i},test,{i // 3},0,1024,1024,0,448," for i in range(30)]
    (root / "export_table.csv").write_text("\n".join(rows) + "\n")
    monkeypatch.setattr(S.F, "official_spec", lambda ds: {"root": str(root)})
    paths = [f"/t/test/img{i}.png" for i in range(30)]
    g = S.units("chestxray14", paths)
    assert len(np.unique(g)) == 10 and all(len(set(g[i : i + 3])) == 1 for i in range(0, 30, 3))
    assert list(S.units("vindr_cxr_kaggle", paths)) == list(range(30))  # image unit, no lookup
    with pytest.raises(SystemExit, match="without a patient id"):
        S.units("chexpert", paths + ["/t/test/unknown.png"])
    with pytest.raises(SystemExit, match="single class"):
        S.check_split_labels("chexpert", "test", np.c_[np.ones(10), np.r_[np.zeros(5), np.ones(5)]])
    # bootstrap: the interval holds the point; identical arms give a zero difference; a better arm a positive one
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (300, 2))
    weak, strong = y + rng.normal(0, 2.0, y.shape), y + rng.normal(0, 0.3, y.shape)
    groups = np.arange(300) // 3
    pt, lo, hi = S.auroc_ci(y, strong, groups, n=500)
    assert lo <= pt <= hi
    assert S.paired_auroc_delta(y, weak, weak, groups, n=200) == (0.0, 0.0, 0.0)
    d, dlo, _ = S.paired_auroc_delta(y, weak, strong, groups, n=500)
    assert d > 0 and dlo > 0


# ----------------------------------------------------------------------------- gates (9.4)
def test_probe_gates_pass_on_a_sound_instrument_and_can_fail(monkeypatch):
    monkeypatch.setenv("OVR_N_JOBS", "1")
    monkeypatch.setattr(G.S, "units", lambda ds, paths: np.arange(len(paths)) // 2)
    monkeypatch.setattr(G, "GATE_C_GRID", (0.01, 1.0))
    rng = np.random.default_rng(3)
    data = {s: (X, y, [f"/t/{s}/{i}.png" for i in range(len(y))])
            for s, (X, y) in zip(("train", "val", "test"), _ml(rng, sizes=(400, 200, 300)))}  # fmt: skip
    assert G.run_gates("chestxray14", data)
    # features without signal: the real probe cannot beat the shuffled-label null, the positive gate fails
    flat = {s: (rng.normal(size=X.shape), y, p) for s, (X, y, p) in data.items()}
    assert not G.run_gates("chestxray14", flat)
    # a "shuffle" that leaves the labels in place = leakage: the null reads far above 0.55 and fails
    real_rng = np.random.default_rng

    class NoShuffle:  # permutation() is the identity; everything else (the bootstrap's draws) is real
        def __init__(self, seed):
            self._g = real_rng(seed)

        def permutation(self, m):
            return np.arange(m)

        def __getattr__(self, name):
            return getattr(self._g, name)

    monkeypatch.setattr(G.np.random, "default_rng", NoShuffle)
    assert not G.run_gates("chestxray14", data)


# ----------------------------------------------------------------------------- matrix
def _cxr_spec():
    return {
        "fractions": [0.1, 1.0],
        "seeds": [0],
        "c_grid": [0.01, 1.0],
        "datasets": ["chestxray14"],
        "models": [
            {"name": "T", "kind": "dino", "features": "x_{split}.npz", "teacher": None},
            {"name": "A", "kind": "dino", "features": "y_{split}.npz", "teacher": "T"},
        ],
    }


def test_matrix_scores_cxr_cells_by_auroc_in_the_store_and_leaves_geobench_alone(
    store, tmp_path, monkeypatch
):
    rng = np.random.default_rng(4)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = _ml(rng, sizes=(400, 200, 300))
    paths = [f"/t/test/{i}.png" for i in range(len(yte))]
    noisy = {"v": tuple(X + rng.normal(0, 3.0, X.shape) for X in (Xtr, Xva, Xte))}
    clean = {"v": (Xtr, Xva, Xte)}
    monkeypatch.setattr(
        M, "load_cands", lambda m, d: ((noisy if m["name"] == "T" else clean), ytr, yva, yte, paths, ["x"])
    )
    monkeypatch.setattr(M, "inputs_sha", lambda files: {"x": "aaa"})
    monkeypatch.setattr(M, "input_files", lambda m, d: ["x"])
    monkeypatch.setattr(M, "features_present", lambda m, d: (True, ""))
    monkeypatch.setattr(S, "units", lambda ds, p: np.arange(len(p)) // 2)
    spec = _cxr_spec()
    with pytest.raises(SystemExit, match="outside the CXR store"):
        M.run(spec, spec["models"], spec["datasets"], str(tmp_path / "res"), redo=False)
    out = str(store / "results" / "matrix")
    M.run(spec, spec["models"], spec["datasets"], out, redo=False)
    d = np.load(M.cell_path(out, "A", "chestxray14", 1.0, 0), allow_pickle=True)
    sel, cfg = json.loads(str(d["selected"])), json.loads(str(d["config"]))
    assert (
        float(d["score"]) == float(d["auroc_mean"]) == sel["auroc_mean"] and sel["select_metric"] == "auroc"
    )
    assert cfg["select_metric"] == "auroc" and "micro_f1" in d.files and d["scores"].shape == yte.shape
    cells, missing = M.collect(spec, out)
    summ = M.summarize(spec, cells)
    row = summ["A"]["chestxray14"]
    assert row["auroc_ci_100"]["ci_lo"] <= row["auroc_ci_100"]["auroc"] <= row["auroc_ci_100"]["ci_hi"]
    dv = row["delta_vs_teacher"][1.0]
    assert (
        dv["unit"] == S.UNIT_NOTE["chestxray14"] and dv["delta"] > 0 and dv["ci_lo"] > 0
    )  # clean beats noisy
    md = M.tables_markdown(spec, summ, missing)
    assert "mean per-label AUROC" in md and "patient-level bootstrap" in md
    pairs = M.summarize_pairs({**spec, "pairs": [["T", "A"]]}, cells)  # A - T, same images, patient unit
    assert (
        len(pairs) == 1
        and pairs[0]["delta"] > 0
        and pairs[0]["ci_lo"] > 0
        and pairs[0]["dataset"] == "chestxray14"
    )
    # GEO-Bench: no new key in the cell identity (finished cells stay current)
    geo = M.cell_config(
        {"name": "x", "kind": "dino", "features": "f_{split}"}, "m_bigearthnet", 1.0, 0, (1.0,)
    )
    assert "select_metric" not in geo


# ----------------------------------------------------------------------------- block sweep (own-best block)
def _auroc_block(path, k, val, test_good, y, min_pos=P.AUROC_SELECT_MIN_POS):
    """A chest X-ray block: val AUROCs in the clear, sealed test PROBABILITIES per cell. test_good(c, C)
    -> True gives that cell informative probabilities (test AUROC 1.0), else reversed ones (0.0)."""
    from eval import sweep

    cands, grid = ["t100", "concat2t"], (0.01, 1.0)
    rows, sealed = [], {}
    for i, c in enumerate(cands):
        for j, Cv in enumerate(grid):
            rows.append({"candidate": c, "C": Cv, "val_acc": val[i][j], "conv_warnings": 0})
            p = y.astype(np.float32) if test_good(c, Cv) else 1.0 - y.astype(np.float32)
            sealed[sweep._sealed_key(c, Cv)] = p
    np.savez(
        path, k=np.array(k), dataset=np.array("chestxray14"), arm=np.array("flux-x"), candidates=np.array(cands),
        C_grid=np.array(grid), val_table=np.array(json.dumps(rows)), timesteps=np.array([100]),
        test_paths=np.array([f"/t/test/{i}.png" for i in range(len(y))]), test_labels=y,
        pins=np.array(json.dumps({"k": k})), run_name=np.array(f"b{k}"), smoke=np.array(True),
        select_metric=np.array("auroc"), auroc_scores=np.array("decision_function"),
        auroc_select_min_pos=np.array(min_pos), auroc_select_labels=np.arange(y.shape[1]), **sealed,
    )  # fmt: skip
    return str(path)


def test_block_sweep_selects_on_val_auroc_and_opens_one_cell(store, tmp_path, monkeypatch):
    from eval import sweep

    monkeypatch.setenv("WANDB_MODE", "disabled")
    rng = np.random.default_rng(5)
    y = (rng.random((40, 3)) < 0.4).astype(np.int64)
    y[0], y[1] = 1, 0  # both classes in every label
    # val-best = k28 concat2t C=1.0 (0.9); its sealed test cell is the informative one, every other is reversed
    p = _auroc_block(tmp_path / "b28.npz", 28, [[0.6, 0.6], [0.6, 0.9]],
                     lambda c, Cv: (c, Cv) == ("concat2t", 1.0), y)  # fmt: skip
    with pytest.raises(SystemExit, match="outside the CXR store"):
        sweep.main(["select", "--dataset", "chestxray14", "--arm", "flux-x", "--blocks", p,
                    "--out-dir", str(tmp_path / "out"), "--skip-control"])  # fmt: skip
    out_dir = str(store / "results" / "eval" / "sweep_mb")
    out = sweep.main(["select", "--dataset", "chestxray14", "--arm", "flux-x", "--blocks", p,
                      "--out-dir", out_dir, "--skip-control"])  # fmt: skip
    d = np.load(out, allow_pickle=True)
    info = json.loads(str(d["info"]))
    assert info["selected"]["candidate"] == "concat2t" and info["selected"]["C"] == 1.0
    assert (
        info["auroc_mean"] == 1.0
        and str(d["select_metric"]) == "auroc"
        and d["scores__test"].shape == y.shape
    )
    # the control's chance level for AUROC is 0.5, not the best constant predictor's micro-F1
    assert sweep.chance_of(y, "auroc") == 0.5
    # an AUROC block and a metric block never form one sweep
    q = _auroc_block(tmp_path / "b33.npz", 33, [[0.5, 0.5], [0.5, 0.5]], lambda c, Cv: True, y)
    dq = dict(np.load(q, allow_pickle=True))
    dq["select_metric"] = np.array("metric")
    np.savez(tmp_path / "b33m.npz", **dq)
    with pytest.raises(SystemExit, match="not one sweep"):
        sweep.load_blocks([p, str(tmp_path / "b33m.npz")], "chestxray14")
    # a block that sealed probabilities (no auroc_scores stamp) is refused by select and never mixes with logits
    dq = dict(np.load(p, allow_pickle=True))
    dq.pop("auroc_scores")
    dq["k"] = np.array(33)  # another block, so load_blocks reaches the identity check
    np.savez(tmp_path / "b28p.npz", **dq)
    with pytest.raises(SystemExit, match="not logits"):
        sweep.main(["select", "--dataset", "chestxray14", "--arm", "flux-x", "--blocks", str(tmp_path / "b28p.npz"),
                    "--out-dir", out_dir, "--skip-control"])  # fmt: skip
    with pytest.raises(SystemExit, match="not one sweep"):
        sweep.load_blocks([p, str(tmp_path / "b28p.npz")], "chestxray14")


def test_gates_and_curve_use_the_matrix_c_grid():
    from eval import cxr_curve as CC

    spec = json.load(open(os.path.join(ROOT, "eval", "matrix_specs", "phase13_cxr.json")))
    assert list(S.C_GRID) == spec["c_grid"] and G.GATE_C_GRID == S.C_GRID and CC.C_GRID == S.C_GRID


def test_cxr_report_refuses_out_dir_outside_the_store_and_cells_record_the_auroc_scores(store, tmp_path):
    spec = _cxr_spec()
    with pytest.raises(SystemExit, match="outside the CXR store"):
        M.report(spec, str(tmp_path / "results" / "matrix"))  # would overwrite the GEO-Bench summary
    cfg = M.cell_config(spec["models"][0], "chestxray14", 1.0, 0, (1.0,))
    assert cfg["auroc_scores"] == "decision_function" and cfg["select_metric"] == "auroc"


def test_auroc_ranks_by_the_logit_which_does_not_saturate():
    """Regression (review 2026-12-02): expit rounds to 1.0 above a logit of ~37, so confident positives tie
    under predict_proba and AUROC drops; the ranking scores are decision_function (the logit)."""
    rng = np.random.default_rng(8)
    y = (rng.random((300, 2)) < 0.3).astype(np.int64)
    X = np.c_[y * 60.0 + rng.normal(size=(300, 2)), rng.normal(size=(300, 5))]  # far-separated positives
    pred, _, scores = P.official_fit_eval(X, y, X, 100.0, with_proba=True)
    clf = P.official_lr(100.0, y).fit(X, y)
    proba = clf.predict_proba(X)
    assert (proba[y == 1] == 1.0).sum() > 1  # the probabilities do saturate here ...
    assert np.array_equal(scores, clf.decision_function(X))  # ... the ranking scores are the logits
    assert np.array_equal(pred, (scores > 0).astype(np.int64))  # logit > 0 <=> proba > 0.5: same predictions
    assert np.unique(scores[:, 0][y[:, 0] == 1]).size == int(y[:, 0].sum())  # no ties among the positives


def test_bootstrap_keeps_one_label_set():
    """A resample in which a label lacks a class is dropped, never averaged over fewer labels; too many of
    them refuse the interval."""
    rng = np.random.default_rng(9)
    y = np.zeros((200, 2), dtype=np.int64)
    y[:, 0] = rng.random(200) < 0.4
    y[[3], 1] = 1  # one positive: it vanishes from ~37% of resamples
    s = y + rng.normal(0, 0.5, y.shape)
    assert np.isnan(S._auroc_mean(y[y[:, 1] == 0], s[y[:, 1] == 0]))
    with pytest.raises(SystemExit, match="lack a class"):
        S.auroc_ci(y, s, np.arange(200), n=200)


def test_done_status_refuses_cxr_blocks_that_are_not_logit_auroc_blocks(tmp_path):
    """Rule 6: the sweep's resume check must fire on a chest X-ray block that sealed probabilities (no
    auroc_scores stamp) or selected by micro-F1, so probe_multiblock re-probes it instead of reusing it."""
    from eval import sweep

    y = np.zeros((10, 2), dtype=np.int64)
    y[:5, 0] = y[::2, 1] = 1
    p = _auroc_block(tmp_path / "b28.npz", 28, [[0.5, 0.5], [0.5, 0.5]], lambda c, Cv: True, y)
    d = dict(np.load(p, allow_pickle=True))
    d["config"] = np.array(json.dumps({"features": {}}))
    variants = {
        "unstamped": {k: v for k, v in d.items() if k != "auroc_scores"},
        "metric": {**d, "select_metric": np.array("metric")},
        "all-label selection": {k: v for k, v in d.items() if k != "auroc_select_min_pos"},
    }
    for name, v in variants.items():
        f = tmp_path / f"{name}.npz"
        np.savez(f, **v)
        code, why = sweep.done_status(str(f), "x_{split}.npz", "chestxray14", (0.01, 1.0), str(tmp_path))
        assert code == 5 and ("not logits" in why or "not 'auroc'" in why or "min val positives" in why), (
            name, code, why
        )  # fmt: skip
    # the stamped logit block gets past both CXR checks: it reaches the input-file check that follows, which
    # this synthetic block (no recorded inputs) fails
    f = tmp_path / "stamped.npz"
    np.savez(f, **d)
    with pytest.raises(SystemExit, match="records no input files"):
        sweep.done_status(str(f), "x_{split}.npz", "chestxray14", (0.01, 1.0), str(tmp_path))


def test_auroc_selection_ignores_labels_with_fewer_than_ten_val_positives():
    """2026-12-12: val selection averages only labels with >= AUROC_SELECT_MIN_POS val positives. Rule 6: a
    rare label whose AUROC disagrees with the common ones must not move the selection score, and the
    all-label mean (the old rule) must differ, so the test fails on the old code."""
    rng = np.random.default_rng(0)
    n = 400
    y = np.zeros((n, 3), dtype=np.int64)
    y[:100, 0] = 1
    y[50:150, 1] = 1
    y[[7, 300], 2] = 1  # 2 positives, as Hernia in ChestX-ray14 val
    s = y + 0.3 * rng.standard_normal((n, 3))
    s[:, 2] = -y[:, 2]  # the rare label is ranked perfectly WRONG
    assert list(P.auroc_select_labels(y)) == [0, 1]
    want = P.auroc_per_label(y[:, :2], s[:, :2])["auroc_mean"]
    assert P.auroc_select_score(y, s) == pytest.approx(want)
    assert P.auroc_per_label(y, s)["auroc_mean"] < want - 0.2  # the old all-label score, dragged by 1 label
    rep = P.auroc_select_report(y, y, s)
    assert rep["auroc_select_labels"] == [0, 1] and rep["auroc_mean_select_labels"] == pytest.approx(want)
    with pytest.raises(ValueError, match="cannot select"):
        P.auroc_select_labels(y[:, 2:])


def test_val_selection_picks_the_common_label_winner_not_the_rare_label_winner():
    """End to end through run_official: candidate 'common' separates the two common labels, candidate 'rare'
    only the 2-positive label. The old all-label rule could prefer 'rare'; the new rule must pick 'common'."""
    rng = np.random.default_rng(1)
    n = 300

    def labels(m):
        y = np.zeros((m, 3), dtype=np.int64)
        y[: m // 3, 0] = 1
        y[m // 3 : 2 * m // 3, 1] = 1
        return y

    ytr, yva, yte = labels(n), labels(n), labels(n)
    for y in (ytr, yva, yte):
        y[[0, 1], 2] = 1  # 2 positives in each split

    def feats(y, informative_cols):
        x = rng.standard_normal((len(y), 6))
        for j in informative_cols:
            x[:, j] += 3.0 * y[:, j]
        return x

    cands = {
        "rare": (feats(ytr, [2]), feats(yva, [2]), feats(yte, [2])),
        "common": (feats(ytr, [0, 1]), feats(yva, [0, 1]), feats(yte, [0, 1])),
    }
    _, _, sel, table = P.run_official(cands, ytr, yva, yte, c_grid=(1.0,), select="auroc")
    assert sel["candidate"] == "common", table
    assert sel["auroc_select_labels"] == [0, 1] and sel["auroc_n_labels"] == 3  # test still scores all 3


def test_cxr_cells_and_curve_carry_the_selection_label_rule():
    from eval import cxr_curve as CC
    from eval import matrix as M

    model = {"name": "dinov3-web", "kind": "dino", "features": "x_{dataset}_{split}.npz", "view": None}
    cfg = M.cell_config(model, "chestxray14", 1.0, 0, (1.0,))
    assert cfg["auroc_select_min_pos"] == P.AUROC_SELECT_MIN_POS
    assert "auroc_select_min_pos" not in M.cell_config(
        model, "m_eurosat", 1.0, 0, (1.0,)
    )  # GEO-Bench untouched
    y = np.zeros((60, 2), dtype=np.int64)
    y[:20, 0] = 1
    y[[3, 40], 1] = 1  # one positive per half, as Hernia
    sel_rows, read_rows = np.arange(0, 60, 2), np.arange(1, 60, 2)
    y[[3, 40], 1] = 0
    y[[2, 41], 1] = 1  # 2 -> select half, 41 -> read half
    assert list(CC.scored_labels(y, sel_rows, read_rows)) == [0]


def test_smoke_runs_can_lower_the_selection_minimum_and_never_mix_with_protocol_blocks(
    store, tmp_path, monkeypatch
):
    """Smokes on tiny caches pass --auroc-select-min-pos 1 (no label reaches 10 val positives there). The value
    is stamped per block: done-status and select refuse a block whose value differs from the requested one,
    in both directions (rule 6), and accept a matching one."""
    from eval import cxr_curve as CC
    from eval import sweep

    y = np.zeros((12, 2), dtype=np.int64)
    y[:3, 0] = y[5:7, 1] = 1  # 3 and 2 positives: nothing reaches 10
    with pytest.raises(ValueError, match="cannot select"):
        P.auroc_select_labels(y)
    assert list(P.auroc_select_labels(y, 1)) == [0, 1]
    s = y + 0.1 * np.random.default_rng(0).standard_normal(y.shape)
    assert P.auroc_select_score(y, s, 1) == pytest.approx(P.auroc_per_label(y, s)["auroc_mean"])
    with pytest.raises(ValueError, match=">= 1"):
        P.auroc_select_labels(y, 0)
    halves = np.arange(0, 12, 2), np.arange(1, 12, 2)
    assert list(CC.scored_labels(y, *halves, min_pos=1)) == [0, 1]

    # done-status: a smoke block (1) is stale for a protocol run (10) and vice versa; a match passes on
    d = dict(np.load(_auroc_block(tmp_path / "b28.npz", 28, [[0.5, 0.5], [0.5, 0.5]], lambda c, Cv: True, y, 1),
                     allow_pickle=True))  # fmt: skip
    d["config"] = np.array(json.dumps({"features": {}}))
    f = tmp_path / "smoke.npz"
    np.savez(f, **d)
    code, why = sweep.done_status(str(f), "x_{split}.npz", "chestxray14", (0.01, 1.0), str(tmp_path))
    assert code == 5 and "min val positives 1, not 10" in why, why
    with pytest.raises(SystemExit, match="records no input files"):  # past the rule check: the next one fires
        sweep.done_status(str(f), "x_{split}.npz", "chestxray14", (0.01, 1.0), str(tmp_path),
                          auroc_select_min_pos=1)  # fmt: skip
    # select: blocks made at 1 are refused at the protocol value, accepted when the smoke asks for 1
    monkeypatch.setenv("WANDB_MODE", "disabled")
    out = os.path.join(store, "results", "sweep_smoke")
    p = _auroc_block(
        tmp_path / "s28.npz", 28, [[0.6, 0.6], [0.6, 0.9]], lambda c, Cv: (c, Cv) == ("concat2t", 1.0), y, 1
    )
    with pytest.raises(SystemExit, match="min val positives 1, not 10"):
        sweep.main(["select", "--dataset", "chestxray14", "--arm", "flux-x", "--blocks", p,
                    "--out-dir", out, "--skip-control"])  # fmt: skip
