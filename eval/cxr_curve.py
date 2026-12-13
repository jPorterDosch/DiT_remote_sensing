"""Checkpoint quality curve of one chest X-ray training run (design 8.2): a MONITOR, never a result row.

    python -m eval.cxr_curve --dataset chestxray14 --out <json> STEP=<train cache>,<val cache> [...]

At each snapshot the same two pinned image sets are extracted (experiments/isaac/cxr/quality_curve.sbatch:
nine training timesteps, ensemble 1, block 28): a fixed seeded subset of the probe tree's TRAIN split
and the whole VAL split (2,000 images of validation-bucket patients). The probe follows the matrix
protocol without the test split, which the curve never reads (choosing a checkpoint by test would be
selection on test, design 8.2):

  fit     on the train subset: standardise, one-vs-rest logistic regression per C of the matrix grid;
  select  C on one half of val (patients split in two by a fixed hash), by mean per-label AUROC;
  read    the curve on the OTHER half of val at that C (rule 1: the number is never scored on the
          images that chose it).

Every view -- each single timestep and the all-timestep concatenation -- gets its own curve; no view is
picked here. Gates (printed PASS / FAIL; FAIL exits 1):
  pairing  every snapshot holds the same train and val images, in the same order, with the same labels
           and timesteps (rule 11);
  null     the first snapshot's concatenated view with the TRAIN labels permuted reads <= 0.55 on the read
           half: one-sided, as the probe-instrument gate (eval/cxr_gates.py: on real features with rare
           labels a shuffled-label null sits BELOW 0.5 without any fault; only a null above chance
           signals leakage).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval import features as F  # noqa: E402
from eval import protocols as P  # noqa: E402

from eval.cxr_stats import C_GRID  # noqa: E402  (the matrix's grid, one definition)

NULL_TOL = 0.05


def load_cache(path: str) -> tuple[dict, np.ndarray, list[str], list[int]]:
    """{view: (N, D) features} -- t<timestep> for each timestep and concat<T>t when T > 1 -- plus the
    labels, the image paths and the timesteps. RAW pooled features, the matrix's FLUX view
    (features.py: official-protocol FLUX candidates are raw single-t slices + the raw concat; the
    phase13 rows set no transform), so the curve monitors the same view the reported numbers use."""
    d = np.load(path, allow_pickle=False)
    fi = np.asarray(d["feats"], dtype=np.float32)  # (N, T, C)
    if fi.ndim != 3:
        raise SystemExit(f"{path}: expected (N, T, C) single-block features, got {fi.shape}")
    ts = (
        [int(t) for t in np.atleast_1d(d["timesteps"])]
        if "timesteps" in d.files
        else list(range(fi.shape[1]))
    )
    if len(ts) != fi.shape[1]:
        raise SystemExit(f"{path}: {len(ts)} timesteps recorded, {fi.shape[1]} in the features")
    views = {f"t{t}": fi[:, i, :].astype(np.float32) for i, t in enumerate(ts)}
    if len(ts) > 1:
        views[f"concat{len(ts)}t"] = np.ascontiguousarray(fi.reshape(len(fi), -1)).astype(np.float32)
    return views, np.asarray(d["labels"]), [str(p) for p in d["paths"]], ts


def patients_for(dataset: str, paths: list[str]) -> np.ndarray:
    """Bootstrap / split unit of eval.cxr_stats (patients from the tree's export_table.csv)."""
    from eval.cxr_stats import units

    return units(dataset, paths)


def val_halves(units: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the select half and the read half: whole patients, by a fixed hash of the unit code."""
    h = np.array([int(hashlib.sha1(str(int(u)).encode()).hexdigest(), 16) % 2 for u in units])
    return np.flatnonzero(h == 0), np.flatnonzero(h == 1)


def scored_labels(
    yva: np.ndarray, sel_rows: np.ndarray, read_rows: np.ndarray, min_pos: int = P.AUROC_SELECT_MIN_POS
) -> np.ndarray:
    """The labels with both classes in BOTH val halves AND at least protocols.AUROC_SELECT_MIN_POS positives
    (and negatives) over the whole val split -- the matrix's and sweep's selection label rule (2026-12-12): C,
    the peak step and the curve are all read over this one fixed set. ChestX-ray14 val holds 2 Hernia
    positives (1 per half); its single-image AUROC moved the 14-label curve by up to about +-0.07."""

    def both(r):
        p = yva[r].sum(0)
        return (p > 0) & (p < len(r))

    keep = np.zeros(yva.shape[1], dtype=bool)
    keep[P.auroc_select_labels(yva, min_pos)] = True
    return np.flatnonzero(both(sel_rows) & both(read_rows) & keep)


def fit_select_read(Xtr, ytr, Xva, yva, sel_rows, read_rows, labels=None) -> dict:
    """Fit on train per C, choose C on the select half (first max in grid order), read on the read half,
    both over `labels` (default: scored_labels)."""
    if labels is None:
        labels = scored_labels(yva, sel_rows, read_rows)
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(Xtr)
    A, V = sc.transform(Xtr), sc.transform(Xva)
    best = None
    for Cv in C_GRID:
        _, _, proba = P.official_fit_eval(A, ytr, V, Cv, with_proba=True)
        s = P.auroc_per_label(yva[np.ix_(sel_rows, labels)], proba[np.ix_(sel_rows, labels)])["auroc_mean"]
        if best is None or s > best[0]:
            best = (s, Cv, proba)
    s_sel, Cv, proba = best
    r = P.auroc_per_label(yva[np.ix_(read_rows, labels)], proba[np.ix_(read_rows, labels)], ytr[:, labels])
    return {
        "auroc_mean": r["auroc_mean"],
        "auroc_n_labels": r["auroc_n_labels"],
        "C": Cv,
        "select_auroc": s_sel,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="chestxray14", choices=sorted(F.OFFICIAL_CXR))
    p.add_argument("--out", required=True, help="curve JSON (refuses to overwrite)")
    p.add_argument("--auroc-select-min-pos", type=int, default=P.AUROC_SELECT_MIN_POS,
                   help="labels need >= this many val positives (protocol 10; smokes may pass less)")  # fmt: skip
    p.add_argument("caches", nargs="+", help="STEP=<train cache>,<val cache>, one per snapshot")
    a = p.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; move it aside")
    steps = []
    for item in a.caches:
        s, _, pair = item.partition("=")
        tr, _, va = pair.partition(",")
        if not s.isdigit() or not tr or not va:
            raise SystemExit(f"expected STEP=<train cache>,<val cache>, got {item!r}")
        steps.append((int(s), tr, va))
    steps.sort()
    if len({s for s, _, _ in steps}) != len(steps):
        raise SystemExit("a step is listed twice")

    ref = sel_rows = read_rows = labels = None
    curve: dict[str, list] = {}
    for step, ptr, pva in steps:
        vtr, ytr, paths_tr, ts = load_cache(ptr)
        vva, yva, paths_va, ts_va = load_cache(pva)
        if ts_va != ts:
            raise SystemExit(f"step {step}: train and val caches hold different timesteps")
        if ref is None:
            ref = (paths_tr, ytr, paths_va, yva, ts)
            sel_rows, read_rows = val_halves(patients_for(a.dataset, paths_va))
            labels = scored_labels(yva, sel_rows, read_rows, a.auroc_select_min_pos)
            print(f"val halves: {len(sel_rows)} select / {len(read_rows)} read images; scored labels "
                  f"{len(labels)} of {yva.shape[1]} (both classes in both halves)", flush=True)  # fmt: skip
        elif (paths_tr, paths_va, ts) != (ref[0], ref[2], ref[4]) or not (
            np.array_equal(ytr, ref[1]) and np.array_equal(yva, ref[3])
        ):
            print(
                f"GATE pairing: step {step} holds other images, labels or timesteps than step {steps[0][0]} FAIL"
            )
            return 1
        row = []
        for v in vtr:
            r = fit_select_read(vtr[v], ytr, vva[v], yva, sel_rows, read_rows, labels)
            curve.setdefault(v, []).append({"step": step, **r})
            row.append(f"{v} {r['auroc_mean']:.4f}(C={r['C']:g})")
        print(f"step {step:>6}: " + "  ".join(row), flush=True)
    print(
        f"GATE pairing: {len(steps)} snapshots, identical train / val images, order, labels, timesteps PASS"
    )

    vtr0, ytr0, _, _ = load_cache(steps[0][1])
    vva0, yva0, _, _ = load_cache(steps[0][2])
    widest = list(vtr0)[-1]  # the concatenation when there are several timesteps
    perm = np.random.default_rng(0).permutation(len(ytr0))
    null = fit_select_read(vtr0[widest], ytr0[perm], vva0[widest], yva0, sel_rows, read_rows, labels)[
        "auroc_mean"
    ]
    null_ok = null <= 0.5 + NULL_TOL
    print(
        f"GATE null (permuted train labels, {widest}, step {steps[0][0]}): AUROC {null:.4f}, "
        f"<= {0.5 + NULL_TOL:.2f} {'PASS' if null_ok else 'FAIL'}"
    )
    for v, cv in curve.items():
        # the peak STEP is chosen on the select half and its AUROC read on the read half (rule 1)
        peak = max(cv, key=lambda c: c["select_auroc"])
        print(
            f"{v}: peak step {peak['step']} (chosen on the select half; read half {peak['auroc_mean']:.4f}); "
            f"last step {cv[-1]['step']} ({cv[-1]['auroc_mean']:.4f})"
        )
    print("a monitor, not a result row (design 8.2)")
    out = {
        "dataset": a.dataset,
        "c_grid": list(C_GRID),
        "n_train": len(ref[0]),
        "n_val_select": len(sel_rows),
        "n_val_read": len(read_rows),
        "scored_labels": [int(j) for j in labels],
        "auroc_select_min_pos": a.auroc_select_min_pos,
        "timesteps": ref[4],
        "curve": curve,
        "null_view": widest,
        "null_auroc": null,
        "gates": {"pairing": True, "null": bool(null_ok)},
        "caches": {str(s): [os.path.abspath(t), os.path.abspath(v)] for s, t, v in steps},
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(("CXR_CURVE_OK " if null_ok else "CXR_CURVE_FAIL ") + a.out)
    return 0 if null_ok else 1


if __name__ == "__main__":
    sys.exit(main())
