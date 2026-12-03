"""Probe one feature arm under one protocol; cache per-image vectors; log to W&B.

    python -m eval.probe --protocol cv --dataset resisc45 --arm dinov2-clsmp \\
        --kind dino --features results/eval_feats/dinov2_vitl14_resisc45_n5000.npz --view clsmp
    python -m eval.probe --protocol cv --dataset resisc45 --arm flux-inv-sec13 --kind flux \\
        --features models/n5000_resisc45_inversion/resisc45_flux_f7718ddb+42/multistep_train_feats_inversion_g1.0_n50.npz \\
        --view sec13:1
    python -m eval.probe --protocol official --dataset m_eurosat --arm flux-oneshot-ens8 --kind flux \\
        --features 'models/m_eurosat_oneshot_ens8/*/multistep_{split}_feats_oneshot_g1.0.npz'

Protocols (eval/protocols.py): cv | budget | mlp (paired on the dataset's CV identity
list) and official (val-selected, one test eval). Output: results/eval/<run name>.npz with
one or more CELLS (cv: "cv"; budget: "b{k}_s{seed}"; mlp: "s{seed}"; official: "test"),
each a per-image correctness vector `correct__<cell>` over indices `ev__<cell>` into
`paths`. eval.compare pairs two such files cell by cell.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import wandb  # noqa: E402

from eval import features as F  # noqa: E402
from eval import fusion as FU  # noqa: E402
from eval import protocols as P  # noqa: E402
from eval import wb  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--protocol", required=True, choices=["cv", "budget", "mlp", "official"])
    p.add_argument("--dataset", required=True)
    p.add_argument("--arm", required=True, help="short arm label, part of the run name (e.g. dinov2-clsmp)")
    p.add_argument("--kind", required=True, choices=["flux", "dino", "vae"])
    p.add_argument("--features", required=True, help="feature .npz (official: pattern with {split})")
    p.add_argument("--view", default=None, help="see eval/features.py; official: comma-separated candidates")
    p.add_argument(
        "--identity", default=None, help="CV identity cache (default: features.CV_IDENTITY[dataset])"
    )
    p.add_argument(
        "--expect",
        nargs="*",
        default=None,
        metavar="KEY=VALUE",
        help="FLUX cache meta pins (required for --kind flux): extraction_mode=ONESHOT ensemble_size=8, "
        "or extraction_mode=INVERSION num_inversion_steps=50",
    )
    p.add_argument("--pca", type=int, default=None, help="cv only: in-fold PCA width (diagnostic arms)")
    p.add_argument("--nested-c", type=float, nargs="+", default=None, help="cv only: in-fold nested C grid")
    p.add_argument("--budgets", type=int, nargs="+", default=list(P.BUDGETS))
    p.add_argument("--mlp-epochs", type=int, default=P.MLP_EPOCHS, help="smoke only; changes the run hash")
    p.add_argument("--max-images", type=int, default=None, help="SMOKE: strided cap; results not quotable")
    p.add_argument(
        "--smoke-sizes",
        default=None,
        metavar="TRAIN,VAL,TEST",
        help="SMOKE ONLY (official): expected split sizes of a --subset-size smoke extraction; not quotable",
    )
    p.add_argument(
        "--c-grid",
        default=None,
        metavar="C1,C2,...",
        help="official only: LR C values (default protocols.C_GRID); recorded in the run config",
    )
    p.add_argument(
        "--head",
        choices=["lr", "tsweight"],
        default="lr",
        help="official only: lr = per-candidate logistic regression x C (default); tsweight = learned "
        "softmax weights over slots (FLUX timesteps / DINO last-4 CLS + mp) + linear head (eval/fusion.py)",
    )
    p.add_argument(
        "--fusion-grid",
        choices=["satdifuser", "reg"],
        default="satdifuser",
        help="--head tsweight only: hyperparameter grid (eval/fusion.py FUSION_GRIDS); recorded in the config",
    )
    p.add_argument("--n-jobs", type=int, default=7)
    p.add_argument("--out-dir", default="results/eval")
    return p


# ----------------------------------------------------------------- paired protocols
def _paired_inputs(args):
    ident = args.identity or F.CV_IDENTITY.get(args.dataset)
    if ident is None:
        raise SystemExit(f"no CV identity registered for {args.dataset}; pass --identity")
    id_paths, y = F.load_identity(ident)
    d = F.load(args.features)
    F.check_identity(d, id_paths, args.features)
    mode, X = F.view(args.kind, d, args.view)
    keep = None
    if args.max_images:
        keep = np.linspace(0, len(y) - 1, args.max_images).astype(int)
        y = y[keep]
        id_paths = [id_paths[i] for i in keep]
        X = tuple(a[keep] for a in X) if mode == "sec13" else X[keep]
    return ident, id_paths, y, mode, X


def run_cv(args, y, mode, X):
    if mode == "sec13":
        if args.pca or args.nested_c:
            raise SystemExit("--pca/--nested-c apply to plain views only (sec13 has its own PCA-512 base)")
        cv, n_warn, picks = P.run_cv(y, P.fold_sec13, (*X, y), args.n_jobs)
    else:
        cv, n_warn, picks = P.run_cv(y, P.fold_plain, (X, y, P.C, args.pca, args.nested_c), args.n_jobs)
    extra = "" if len(set(picks)) == 1 else f"  C picked: {sorted(set(picks))}"
    flag = "CONVERGED" if n_warn == 0 else f"NOT-CONVERGED x{n_warn}/15"
    print(f"  {args.arm:<28s} acc {cv.mean():.4f}   [{flag}]{extra}", flush=True)
    return {"cv": (cv, np.arange(len(y)))}, {"conv_warnings": n_warn, "C_picks": sorted(set(picks))}


def _budget_cell(mode, X, y, b, s):
    tr, ev = P.budget_draw(y, b, s)
    c, nw = P.budget_fit_sec13(*X, y, tr, ev) if mode == "sec13" else P.budget_fit_plain(X, y, tr, ev)
    return b, s, c, ev, nw


def run_budget(args, y, mode, X):
    from joblib import Parallel, delayed

    # Cells run in joblib workers exactly as label_budget_curves did: loky caps BLAS threads
    # per worker, and a main-process fit (all BLAS threads) flips ~1/500 borderline
    # predictions at 100 labels/class -- measured by the budget gate, 2026-09-24.
    jobs = [(b, s) for b in args.budgets for s in P.SEEDS]
    out = Parallel(n_jobs=args.n_jobs)(delayed(_budget_cell)(mode, X, y, b, s) for b, s in jobs)
    cells, warn, rows = {}, 0, []
    for b, s, c, ev, nw in out:
        cells[f"b{b}_s{s}"] = (c, ev)
        warn += nw
        rows.append({"labels_per_class": b, "seed": s, "acc": float(c.mean()), "conv_warnings": nw})
        print(
            f"  budget {b:>3}/class seed {s}: acc {c.mean():.4f}"
            + ("" if nw == 0 else f" [NOT-CONVERGED x{nw}]")
        )
    wb.log_table("budget", rows)
    return cells, {"conv_warnings": warn}


def run_mlp(args, y, mode, X):
    import torch

    if mode != "plain":
        raise SystemExit("mlp protocol takes a plain view (e.g. flux concat, dino clsmp)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_eval = P.MLP_N_EVAL if not args.max_images else max(len(np.unique(y)) * 5, len(y) // 4)
    cells, lrs = {}, {}
    for s in P.SEEDS:
        c, ev, lr = P.run_mlp_seed(X, y, s, device, epochs=args.mlp_epochs, n_eval=n_eval)
        cells[f"s{s}"] = (c, ev)
        lrs[f"s{s}"] = lr
        print(f"  seed {s} lr*={lr} acc {c.mean():.4f}", flush=True)
    return cells, {"lr_star": lrs}


# ---------------------------------------------------------------- official protocol
def official_flux(args):
    spec = F.official_spec(args.dataset)
    sizes = getattr(args, "sizes", None) or spec["sizes"]
    smoke = sizes != spec["sizes"]
    transform = getattr(args, "transform", None) or None
    if transform not in (None, "ditf"):
        raise SystemExit(f"official_flux: transform must be null or 'ditf', got {transform!r}")
    loaded = {
        s: F.load_flux_split(args.features, args.pins, s, n, smoke=smoke, with_mods=transform == "ditf")
        for s, n in sizes.items()
    }
    (Xtr, ytr, ts, m_tr, _, h_tr), (Xva, yva, ts_v, m_va, _, h_va), (Xte, yte, ts_t, m_te, p_te, h_te) = (
        loaded["train"],
        loaded["val"],
        loaded["test"],
    )
    if transform == "ditf":
        # The DiTF view (features.ditf, verbatim from the absorption harness): massive channels
        # zeroed, per-image LayerNorm over channels, the block's adaLN (1 + scale) x + shift, L2.
        # Applied per split with that split's own cached mods, BEFORE the candidate slices, so
        # every candidate (single t, concat) and the tsweight slots see the same view.
        discard = F.meta_discard_channels(
            m_tr, args.features
        )  # FLUX constant, or the cache's own stamped list
        Xtr, Xva, Xte = (
            F.ditf(X, m.pop("mods"), discard) for X, m in ((Xtr, m_tr), (Xva, m_va), (Xte, m_te))
        )
        print(
            f"official_flux: transform=ditf (discard {discard}) applied to train {Xtr.shape} val {Xva.shape} test {Xte.shape}"
        )
    if not (ts == ts_v == ts_t):
        raise SystemExit(f"timestep mismatch across splits: {ts} {ts_v} {ts_t}")
    for key in (
        "ensemble_size",
        "extraction_mode",
        "img_size",
        "num_inversion_steps",
        "pooling",
        "degrade_to",
        # adapted caches: all three splits must come from ONE checkpoint (review 2026-10-15)
        "weights",
        "lora_checkpoint",
    ):
        if len({json.dumps(m.get(key)) for m in (m_tr, m_va, m_te)}) != 1:
            raise SystemExit(f"meta mismatch across splits on {key}")
    # Cross-split noise decoupling (6t audit F1), over EVERY shard of every split -- not just
    # shard 0's meta: a train shard seeded 42+IDX collides with test=43 at shard 1. ONESHOT
    # draws eps from eps_seed; INVERSION draws no eps, its VAE-posterior stream comes from
    # seed. Within-split sharing (banked inversion shards) stays a load-time WARNING.
    which = 1 if m_tr.get("extraction_mode") == "ONESHOT" else 0
    per_split = {s: {sd[which] for sd in loaded[s][3]["shard_seeds"]} for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = per_split[a] & per_split[b]
        if shared:
            key = "eps_seed" if which else "seed"
            raise SystemExit(
                f"{key} shared between {a} and {b} splits: {sorted(shared, key=str)} "
                f"(per split: {per_split}; 6t audit F1 -- position-paired noise across splits)"
            )

    def make(X, ti):
        return X.reshape(X.shape[0], -1) if ti is None else X[:, ti, :]

    names = [(f"t{t}", i) for i, t in enumerate(ts)] + [(f"concat{len(ts)}t", None)]
    if args.view and args.view != "all":
        want = args.view.split(",")
        names = [n for n in names if n[0] in want]
    cands = {n: (make(Xtr, i), make(Xva, i), make(Xte, i)) for n, i in names}
    inputs = h_tr + h_va + h_te
    # (N, T, C) per split for --head tsweight (slots = timesteps); views, no copy
    slots = {"X3": (Xtr, Xva, Xte), "slots": FU.flux_slots(Xtr, ts)[1]}
    return cands, ytr, yva, yte, p_te, inputs, {"timesteps": ts, "meta_train": m_tr, **slots}


def official_dino(args):
    data = {}
    for s in F.official_spec(args.dataset)["sizes"]:
        path = args.features.format(split=s)
        d = F.load(path)
        files, y = F.list_official_split(args.dataset, s)
        n = (args.sizes or {}).get(s, len(files))
        if n != len(files):
            # SMOKE (--smoke-sizes): the exact strided subset extract_dino --max-images keeps,
            # so identity is still verified image-by-image, just on the subset. Not quotable.
            keep = np.linspace(0, len(files) - 1, n).astype(int)
            files, y = [files[i] for i in keep], y[keep]
        F.check_identity(d, files, path)
        data[s] = (d, y, files, path)
    if getattr(args, "head", "lr") == "tsweight":
        if F.dino_default_views(data["train"][0]) != F.DINO_OFFICIAL_VIEWS:
            raise SystemExit("--head tsweight needs last-4-block CLS slots; MedSigLIP caches have none")
        # slots = last-4-block CLS + last-block patch mean, (N, 5, D); the LR views are not built
        sl = [FU.dino_slots(data[s][0]) for s in ("train", "val", "test")]
        cands, extra = {}, {"X3": tuple(x for x, _ in sl), "slots": sl[0][1]}
    else:
        names = (args.view or F.dino_default_views(data["train"][0])).split(",")
        cands = {n: tuple(F.view("dino", data[s][0], n)[1] for s in ("train", "val", "test")) for n in names}
        extra = {}
    return (
        cands,
        data["train"][1],
        data["val"][1],
        data["test"][1],
        data["test"][2],
        [data[s][3] for s in data],
        extra,
    )


def official_satdifuser(args):
    """SatDiFuser (DiffusionSat) pooled caches (eval.satdifuser dump): one file per split, images
    in list_official_split order. The arm's "block" is the pyramid scale, pinned per dataset
    through args.expect["scale"] (eval.satdifuser select, val at 100 %), its candidates the
    per-timestep slices + their concat, exactly the FLUX arms' candidate set."""
    from eval import satdifuser as SD

    expect = dict(getattr(args, "expect", None) or {})
    scale = expect.pop("scale", None)
    if not scale:
        raise SystemExit(
            "satdifuser arms need expect.scale (s32 | s16 | s8 | s4 | all: eval.satdifuser select)"
        )
    pins = {"dataset": args.dataset, "weights": SD.WEIGHTS, "pooling": SD.POOLING, **expect}
    data = {}
    for s in F.official_spec(args.dataset)["sizes"]:
        path = args.features.format(split=s)
        d, meta = SD.load_split(path)
        F.check_pins(meta, pins, path)
        if meta.get("split") != s:
            raise SystemExit(f"{path}: meta split={meta.get('split')!r} != {s!r}")
        if meta.get("max_images"):
            raise SystemExit(f"{path}: a --max-images smoke cache, never quotable")
        files, y = F.list_official_split(args.dataset, s)
        F.check_identity(d, files, path)
        if not np.array_equal(d["labels"], y):
            raise SystemExit(f"{path}: labels differ from the official split's")
        data[s] = (d, meta, y, files, path)
    metas = [m for _, m, _, _, _ in data.values()]
    for key in SD.PIN_KEYS + (
        "model_root",
        "unet_config_sha1",
        "repo_commit",
        "extractor_yaml_sha1",
        "source",
    ):
        if len({json.dumps(m.get(key)) for m in metas}) != 1:
            raise SystemExit(f"meta mismatch across splits on {key}: {[m.get(key) for m in metas]}")
    seeds = [m.get("vae_seed") for m in metas]
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"vae_seed shared between splits: {seeds} (position-paired VAE noise, audit F1)")
    ts = [int(t) for t in data["train"][0]["timesteps"]]
    for s in ("val", "test"):
        if [int(t) for t in data[s][0]["timesteps"]] != ts:
            raise SystemExit(
                f"timestep mismatch across splits: {ts} vs {data[s][0]['timesteps'].tolist()} ({s})"
            )
    per_split = {s: SD.candidates(data[s][0], scale, ts) for s in ("train", "val", "test")}
    names = list(per_split["train"])
    if args.view and args.view != "all":
        want = args.view.split(",")
        names = [n for n in names if n in want]
    cands = {n: tuple(per_split[s][n] for s in ("train", "val", "test")) for n in names}
    return (
        cands,
        data["train"][2],
        data["val"][2],
        data["test"][2],
        data["test"][3],
        [data[s][4] for s in data],
        {"timesteps": ts, "scale": scale, "meta_train": data["train"][1]},
    )


def report_test(dataset: str, yte, pred, v) -> tuple[float, str, dict]:
    """The reported test number: top-1 (+ macro-F1), or micro-F1 for multi-label tasks."""
    from sklearn.metrics import f1_score

    score = P.metric(v)
    if yte.ndim == 2:
        return score, f"micro_f1={score:.4f}", {"micro_f1": score}
    n_cls = len(F.official_classes(dataset))
    f1 = float(f1_score(yte, pred, average="macro", labels=np.arange(n_cls)))
    se = (score * (1 - score) / len(yte)) ** 0.5
    return score, f"top1={score:.4f} ±{1.96 * se:.4f}  macro_f1={f1:.4f}", {"macro_f1": f1}


def run_official(args):
    F.official_spec(args.dataset)  # GEO-Bench (OFFICIAL) or chest X-ray (OFFICIAL_CXR); unknown -> SystemExit
    loader = {"flux": official_flux, "dino": official_dino}.get(args.kind)
    if loader is None:
        raise SystemExit(f"official protocol supports kinds flux, dino (got {args.kind})")
    cands, ytr, yva, yte, test_paths, inputs, extra = loader(args)
    for p in inputs:
        wb.use_features(p)
    X3, slots = extra.pop("X3", None), extra.pop("slots", None)
    if args.head == "tsweight":
        if args.dataset in F.OFFICIAL_CXR:
            raise SystemExit(
                "--head tsweight selects on micro-F1 / top-1; chest X-ray selects on AUROC (lr head)"
            )
        Xtr3, Xva3, Xte3 = X3
        correct, pred, sel, table = FU.run_tsweight(
            Xtr3, ytr, Xva3, yva, Xte3, yte, FU.n_outputs(args.dataset, ytr), slots, grid=args.fusion_grid
        )
        for r in table:
            print(
                f"  val tsweight lr={r['lr']:<6g} wd={r['wd']:<6g} best epoch {r['epoch']:>2} score={r['val_acc']:.4f}"
            )
        _, sel_line, extra_metrics = report_test(args.dataset, yte, pred, correct)
        w = ", ".join(f"{s}={a:.3f}" for s, a in zip(sel["slots"], sel["slot_weights"]))
        print(
            f"  SELECTED on val: tsweight lr={sel['lr']} wd={sel['wd']} epoch={sel['epoch']} (val {sel['val_acc']:.4f})"
        )
        print(f"  slot weights: {w}")
        print(f"  TEST: {sel_line}")
        wb.log_table("val_selection", [{k: v for k, v in r.items() if k != "curve"} for r in table])
        info = {"selected": sel, **extra_metrics, "conv_warnings": 0, "val_table": table, **extra}
        return {"test": (correct, np.arange(len(yte)))}, info, test_paths, yte
    cxr = args.dataset in F.OFFICIAL_CXR
    if cxr:  # design 8.4: selected and scored by mean per-label AUROC; a single-class split is an error
        from eval import cxr_stats as S

        S.check_split_labels(args.dataset, "val", yva)
        S.check_split_labels(args.dataset, "test", yte)
    correct, pred, sel, table = P.run_official(
        cands, ytr, yva, yte, c_grid=args.c_grid_t, select="auroc" if cxr else "metric"
    )
    for r in table:
        print(
            f"  val {r['candidate']:>9} C={r['C']:<5} score={r['val_acc']:.4f}"
            + ("" if r["conv_warnings"] == 0 else f"  [NOT CONVERGED x{r['conv_warnings']}]")
        )
    _, sel_line, extra_metrics = report_test(args.dataset, yte, pred, correct)
    if "auroc_mean" in sel:  # multi-label: added next to micro-F1, which stays the score and selection metric
        extra_metrics["auroc_mean"] = sel["auroc_mean"]
        sel_line += f"  auroc_mean={sel['auroc_mean']:.4f} ({sel['auroc_n_labels']} labels)"
        if sel.get("select_metric") == "auroc":
            sel_line = f"AUROC (selection + score) {sel['auroc_mean']:.4f};  " + sel_line
    print(f"  SELECTED on val: {sel['candidate']}, C={sel['C']} (val {sel['val_acc']:.4f})")
    print(f"  TEST: {sel_line}" + ("" if sel["test_warn"] == 0 else f"  [NOT CONVERGED x{sel['test_warn']}]"))
    wb.log_table("val_selection", table)
    info = {"selected": sel, **extra_metrics, "conv_warnings": sel["test_warn"], **extra}
    return {"test": (correct, np.arange(len(yte)))}, info, test_paths, yte


def parse_c_grid(spec: str | None) -> tuple:
    """--c-grid "0.0001,0.001,..." -> ascending tuple (selection is first max in C order, so
    the order is part of the protocol); None -> protocols.C_GRID."""
    if spec is None:
        return P.C_GRID
    if spec.strip() == "wide":  # alias: the scripts never hand-copy the grid (rule 8)
        return P.C_GRID_WIDE
    grid = tuple(sorted({float(x) for x in spec.split(",") if x.strip()}))
    if not grid or any(c <= 0 for c in grid):
        raise SystemExit(f"--c-grid must be positive values, got {spec!r}")
    return grid


def parse_smoke_sizes(spec: str | None) -> dict | None:
    if not spec:
        return None
    tr, va, te = (int(x) for x in spec.split(","))
    return {"train": tr, "val": va, "test": te}


# ------------------------------------------------------------------------------ main
PROTOCOL_CONSTANTS = {
    "cv": {"C": P.C, "seeds": P.SEEDS, "folds": 5},
    "budget": {"C": P.C, "seeds": P.SEEDS},
    "mlp": {
        "hidden": P.MLP_HIDDEN,
        "batch": P.MLP_BATCH,
        "wd": P.MLP_WD,
        "lr_grid": P.MLP_LR_GRID,
        "n_eval": P.MLP_N_EVAL,
    },
    "official": {"C_grid": P.C_GRID, "max_iter": P.OFFICIAL_MAX_ITER},
}


def main(argv=None) -> str:
    args = _parser().parse_args(argv)
    if args.protocol != "official" and args.view is None:
        raise SystemExit("--view is required for cv/budget/mlp (see eval/features.py)")
    args.pins = F.flux_pins(args.dataset, F.parse_expect(args.expect)) if args.kind == "flux" else None
    args.sizes = parse_smoke_sizes(args.smoke_sizes)
    args.c_grid_t = parse_c_grid(args.c_grid)
    if args.c_grid and args.protocol != "official":
        raise SystemExit("--c-grid applies to --protocol official only")
    if args.head != "lr" and args.protocol != "official":
        raise SystemExit("--head applies to --protocol official only")
    if args.fusion_grid != "satdifuser" and args.head != "tsweight":
        raise SystemExit("--fusion-grid applies to --head tsweight only")
    if args.head == "tsweight" and (args.c_grid or args.view):
        raise SystemExit(
            "--head tsweight has no C grid or views (it selects lr/wd/epoch on val over all slots)"
        )
    if args.sizes and args.kind not in ("flux", "dino"):
        raise SystemExit("--smoke-sizes applies to FLUX and DINO official caches only")
    if args.kind != "flux" and args.expect:
        raise SystemExit("--expect pins FLUX caches only")
    # Content identity of every file actually read (rule 11): a re-extraction or re-shard
    # gets a new hash and so a new run name -- it never overwrites the old results file.
    if args.protocol == "official":
        F.official_spec(args.dataset)  # registered in OFFICIAL or OFFICIAL_CXR (rule 16), else SystemExit
        if args.dataset in F.OFFICIAL_CXR:  # per-image results of patient data stay in the CXR store
            from eval.official_tree import require_store

            require_store(args.dataset, args.out_dir)
        files = {
            s: sorted(glob.glob(args.features.format(split=s)))
            for s in F.official_spec(args.dataset)["sizes"]
        }
        if not all(files.values()):
            raise SystemExit(f"no feature files for some split: { {s: len(v) for s, v in files.items()} }")
        feat_ids = {s: [wb.file_identity(f) for f in v] for s, v in files.items()}
        ident = None
    else:
        if args.kind == "flux":  # refuse a mislabelled cache BEFORE a W&B run exists
            F.check_pins(F.cache_meta(args.features), args.pins, args.features)
        feat_ids = wb.file_identity(args.features)
        ident = args.identity or F.CV_IDENTITY.get(args.dataset)
        ident = wb.file_identity(ident) if ident and os.path.exists(ident) else ident
    config = {
        "protocol": args.protocol,
        "protocol_constants": {
            **PROTOCOL_CONSTANTS[args.protocol],
            **({"C_grid": args.c_grid_t} if args.protocol == "official" and args.head == "lr" else {}),
            **(
                {"head": "tsweight", "fusion": FU.fusion_constants(args.fusion_grid)}
                if args.head == "tsweight"
                else {}
            ),
        },
        "kind": args.kind,
        "view": args.view,
        "features": feat_ids,
        "identity": ident,
        "pins": args.pins,
        "pca": args.pca,
        "nested_c": args.nested_c,
        "budgets": args.budgets if args.protocol == "budget" else None,
        "mlp_epochs": args.mlp_epochs if args.protocol == "mlp" else None,
        "max_images": args.max_images,
        "smoke_sizes": args.sizes,
    }
    exp = f"probe-{args.protocol}" + ("-smoke" if (args.max_images or args.sizes) else "")
    _, name = wb.init(exp, args.dataset, args.arm, config, job_type="probe")
    print(f"== {name}")

    if args.protocol == "official":
        cells, info, paths, labels = run_official(args)
    else:
        _, paths, labels, mode, X = _paired_inputs(args)
        wb.use_features(args.features)
        runner = {"cv": run_cv, "budget": run_budget, "mlp": run_mlp}[args.protocol]
        cells, info = runner(args, labels, mode, X)

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"{name}.npz")
    np.savez(
        out,
        cells=np.array(list(cells)),
        **{f"correct__{c}": v for c, (v, _) in cells.items()},
        **{f"ev__{c}": e for c, (_, e) in cells.items()},
        paths=np.array(paths),
        labels=labels,
        protocol=np.array(args.protocol),
        arm=np.array(args.arm),
        dataset=np.array(args.dataset),
        run_name=np.array(name),
        config=np.array(json.dumps(config, default=str)),
        info=np.array(json.dumps(info, default=str)),
        smoke=np.array(bool(args.max_images or args.sizes)),
    )
    print(f"per-image vectors cached to {out}")
    if wandb.run is not None:
        for c, (v, _) in cells.items():
            wandb.run.summary[f"acc/{c}"] = P.metric(v)
        wandb.run.summary["acc/mean_over_cells"] = float(np.mean([P.metric(v) for v, _ in cells.values()]))
        wandb.run.summary["n_images"] = len(labels)
        for k, v in info.items():
            wandb.run.summary[k] = v if isinstance(v, (int, float, str)) else json.dumps(v, default=str)
        wb.log_results(out)
        wandb.finish()
    return out


if __name__ == "__main__":
    main()
