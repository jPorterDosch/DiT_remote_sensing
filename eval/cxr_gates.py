"""Probe-instrument gates for one chest X-ray dataset (design 9.4), run before any arm is quoted.

    python -m eval.cxr_gates --dataset chestxray14 --features '<store>/eval_feats/medsiglip448-..._224up_chestxray14_{split}.npz' [--view mp]

The remote-sensing control gate (tests/test_eval_gates.py::test_dino_control_geobench) carried to
AUROC, through the SAME instrument as the matrix (protocols.run_official, AUROC selection on val, one
test evaluation; cxr_stats bootstrap unit), on real features:
  positive  the probe on the real features must beat the same probe on SHUFFLED TRAIN labels by
            >= MARGIN (0.10, the remote-sensing margin);
  null      that shuffled-label probe's test AUROC must not exceed 0.5 + NULL_TOL (0.05): the
            remote-sensing rule "null <= chance + 0.05", one-sided like it -- a null ABOVE chance means
            leakage. A null BELOW 0.5 is expected here and is not a fault: with few positives per label,
            the shuffled probe's direction is the mean of a few dozen real (skewed) feature vectors,
            whose median sits off zero (diagnosis 2026-12-01, VinDr-CXR, 10 shuffles each: real
            features 0.435 without selection, 0.465 with; Gaussian features through the same
            pipeline 0.500 +- 0.004, so the instrument itself is unbiased). The interval is printed.
Both print PASS / FAIL; any FAIL exits 1, and the only next step is diagnosing the instrument
(project rule 2). Messages hold aggregates only (restricted datasets).
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval import cxr_stats as S  # noqa: E402
from eval import features as F  # noqa: E402
from eval import protocols as P  # noqa: E402

MARGIN = 0.10  # = test_dino_control_geobench
NULL_TOL = 0.05  # = test_dino_control_geobench (null <= chance + 0.05)
# The matrix's 9-value grid (the user, 2026-12-01): the controls run at the numbers' operating point
# (rule 3a), not the 3-value default the remote-sensing control used.
GATE_C_GRID = S.C_GRID


def _load(dataset: str, pattern: str, view: str):
    """(X, y, paths) per split from kind-"dino" caches, labels and images checked against the tree."""
    out = {}
    for split in ("train", "val", "test"):
        files, y = F.list_official_split(dataset, split)
        d = np.load(pattern.format(split=split), allow_pickle=False)
        if [F.path_key(p) for p in d["paths"]] != [F.path_key(p) for p in files]:
            raise SystemExit(f"{dataset} {split}: the cache's images differ from the tree's")
        out[split] = ({v: F.view("dino", d, v)[1] for v in view.split(",")}, y, files)
    return out


def run_gates(dataset: str, data: dict, seed: int = 0) -> bool:
    (Vtr, ytr, _), (Vva, yva, _), (Vte, yte, pte) = data["train"], data["val"], data["test"]
    if not isinstance(Vtr, dict):  # one array = one view
        Vtr, Vva, Vte = {"x": Vtr}, {"x": Vva}, {"x": Vte}
    cands = {v: (Vtr[v], Vva[v], Vte[v]) for v in Vtr}  # the matrix's candidates, selected on val
    S.check_split_labels(dataset, "val", yva)
    S.check_split_labels(dataset, "test", yte)
    groups = S.units(dataset, pte)
    ytr_shuf = ytr[np.random.default_rng(seed).permutation(len(ytr))]  # train only, as remote sensing

    _, _, real, _ = P.run_official(cands, ytr, yva, yte, c_grid=GATE_C_GRID, select="auroc")
    _, _, null_sel, _, proba = P.run_official(
        cands, ytr_shuf, yva, yte, c_grid=GATE_C_GRID, select="auroc", return_proba=True
    )
    pt, lo, hi = S.auroc_ci(yte, proba, groups)
    pos_ok = real["auroc_mean"] - null_sel["auroc_mean"] >= MARGIN
    null_ok = pt <= 0.5 + NULL_TOL
    print(f"GATE positive: real-feature AUROC {real['auroc_mean']:.4f} - shuffled-label null "
          f"{null_sel['auroc_mean']:.4f} >= {MARGIN} {'PASS' if pos_ok else 'FAIL'}", flush=True)  # fmt: skip
    print(f"GATE null (shuffled train labels): AUROC {pt:.4f} [{lo:.4f}, {hi:.4f}] <= {0.5 + NULL_TOL:.2f} "
          f"{'PASS' if null_ok else 'FAIL'}  ({S.UNIT_NOTE[dataset]})", flush=True)  # fmt: skip
    return null_ok and pos_ok


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=sorted(F.OFFICIAL_CXR))
    p.add_argument("--features", required=True, help="kind-dino cache pattern with {split}")
    # the MedSigLIP rows' candidates (features.MEDSIGLIP_OFFICIAL_VIEWS): the matrix selects among them on val
    p.add_argument("--view", default=F.MEDSIGLIP_OFFICIAL_VIEWS)
    a = p.parse_args(argv)
    ok = run_gates(a.dataset, _load(a.dataset, a.features, a.view))
    print(("CXR_GATES_OK " if ok else "CXR_GATES_FAIL ") + a.dataset)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
