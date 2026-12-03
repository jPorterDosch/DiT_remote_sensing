"""Chest X-ray metric statistics (design 8.4): the bootstrap unit, AUROC intervals and paired arm
differences, and the split checks the metric needs.

- Unit (rule 4, design 8.4): the PATIENT for ChestX-ray14 and CheXpert (the ChestX-ray14 test list holds
  many images per patient, so an image-level interval would be anti-conservative); the IMAGE for
  VinDr-CXR, which ships no patient identifier -- stated beside its numbers (UNIT_NOTE).
- Patient ids come from the probe tree's export_table.csv (the export's own record, inside the tree).
- Intervals: percentile bootstrap, 10,000 resamples of the unit (whole patients with all their images),
  mean per-label AUROC recomputed on each resample over the labels that have both classes in it.
- A label with no positive (or no negative) in a val or test split is an error (design 8.4): the
  macro average would silently run over fewer labels.
"""

from __future__ import annotations

import csv
import os

import numpy as np

from eval import features as F

N_BOOT = 10_000
# The C grid of the chest X-ray matrix (eval/matrix_specs/phase13_cxr.json "c_grid", = phase2.json); the
# quality curve and the probe-instrument gates fit on it too, so the controls run at the operating point
# of the numbers they vouch for (rule 3a). tests check it equals the spec.
C_GRID = (1e-06, 1e-05, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
IMAGE_UNIT = {"vindr_cxr_kaggle"}  # no patient identifier shipped (design 8.4)
UNIT_NOTE = {
    "chestxray14": "patient-level bootstrap",
    "chexpert": "patient-level bootstrap",
    "vindr_cxr_kaggle": "image-level bootstrap (VinDr-CXR ships no patient identifier)",
}


def is_cxr(dataset: str) -> bool:
    return dataset in F.OFFICIAL_CXR


def units(dataset: str, paths: list[str]) -> np.ndarray:
    """Bootstrap unit per image: patient codes from export_table.csv, or one unit per image for the
    image-unit datasets. Refuses an image without a patient id (never falls back to images)."""
    if dataset in IMAGE_UNIT:
        return np.arange(len(paths))
    root = F.official_spec(dataset)["root"]
    with open(os.path.join(root, "export_table.csv")) as f:
        pid = {r["name"]: r["patient"] for r in csv.DictReader(f)}
    names = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    missing = sum(1 for n in names if not pid.get(n))
    if missing:
        raise SystemExit(f"{dataset}: {missing} images without a patient id in export_table.csv")
    _, codes = np.unique([pid[n] for n in names], return_inverse=True)
    return codes


def check_split_labels(dataset: str, split: str, y: np.ndarray) -> None:
    """Design 8.4: every label needs both classes in a val / test split (counts only in the message)."""
    y = np.asarray(y)
    pos = y.sum(0)
    bad = [j for j in range(y.shape[1]) if pos[j] == 0 or pos[j] == len(y)]
    if bad:
        raise SystemExit(f"{dataset} {split}: {len(bad)} label(s) with a single class (label indices {bad})")


def _auroc_mean(y: np.ndarray, s: np.ndarray) -> float:
    """Mean per-label AUROC over ALL labels; NaN if a label lacks a class (one estimand in every resample)."""
    from sklearn.metrics import roc_auc_score

    pos = y.sum(0)
    if np.any(pos == 0) or np.any(pos == len(y)):
        return float("nan")
    return float(np.mean([roc_auc_score(y[:, j], s[:, j]) for j in range(y.shape[1])]))


MAX_DROPPED = 0.01  # share of resamples a label may vanish from before the interval is refused


def _finite(vals: np.ndarray, what: str) -> np.ndarray:
    """Resamples in which a label lacks a class are dropped, not averaged over fewer labels (which would
    mix estimands); more than MAX_DROPPED of them means the split is too thin for this interval."""
    ok = np.isfinite(vals)
    if (~ok).mean() > MAX_DROPPED:
        raise SystemExit(f"{what}: {int((~ok).sum())} of {len(vals)} resamples lack a class of some label")
    return vals[ok]


def _resamples(groups: np.ndarray, n: int, seed: int):
    """Index arrays of n cluster-bootstrap resamples: draw units with replacement, take all their rows."""
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == u) for u in range(len(uniq))]
    rng = np.random.default_rng(seed)
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        yield np.concatenate([members[u] for u in pick])


def auroc_ci(y, proba, groups, n: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    """Mean per-label AUROC and its cluster-bootstrap 95 % interval over `groups`."""
    y, proba = np.asarray(y), np.asarray(proba)
    point = _auroc_mean(y, proba)
    boots = _finite(np.array([_auroc_mean(y[i], proba[i]) for i in _resamples(groups, n, seed)]), "auroc_ci")
    return point, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def paired_auroc_delta(y, pa, pb, groups, n: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    """AUROC(B) - AUROC(A) on the same images, with the cluster-bootstrap 95 % interval of the paired
    difference (the same resampled units for both arms)."""
    y, pa, pb = np.asarray(y), np.asarray(pa), np.asarray(pb)
    point = _auroc_mean(y, pb) - _auroc_mean(y, pa)
    d = _finite(
        np.array([_auroc_mean(y[i], pb[i]) - _auroc_mean(y[i], pa[i]) for i in _resamples(groups, n, seed)]),
        "paired_auroc_delta",
    )
    return float(point), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))
