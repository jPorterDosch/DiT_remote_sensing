"""Frozen mean teacher token of a training corpus, for centred alignment targets (AlignConfig.target_center).

Tokens are produced exactly as in training: AlignTarget.patches(imgs) on the 224 px [-1, 1] training-view
tensor, then match_grid to the student's grid (196 tokens). N images strided over the training view are split
even / odd: the mean is fitted on the even half, and the odd half reads how much mean cosine an
IMAGE-INDEPENDENT prediction can still reach (const = one vector for every token, pos = one vector per grid
position), before and after the mean is subtracted. Rule 1: the gate never reads the rows that fitted the mean.

Writes <out>.npz: mean ((T, D) for --mode pos, (D,) for --mode global), target (name), corpus, n_fit, indices,
ceilings. GATE: the image-independent ceilings after centring must be <= --gate (default 0.2), and the raw
"const" ceiling is printed as the teacher's common-mode cosine (the number reported per teacher).

Usage: python target_mean.py --corpus cxr14|git10m --target <align.target spec> --mode pos|global --out <npz>
       [--n 4000] [--device cuda|cpu] [--float32]     |     python target_mean.py --selftest
"""

import argparse
import os
import sys

import numpy as np

STORE = "/lustre/isaac24/scratch/jdosch1/DiT_remote_sensing"


def unit(z):
    return z / np.linalg.norm(z, axis=-1, keepdims=True).clip(1e-12)


def fit(Za):
    """Za (N, T, D) raw tokens of the fit half -> per-position mean (T, D) and global mean (D,)."""
    Za = Za.astype(np.float64)
    return Za.mean(0), Za.mean((0, 1))


def ceilings(Za, Zb):
    """Mean cosine on Zb of the best image-independent directions fitted on Za (both (N, T, D))."""
    Ua, Ub = unit(Za.astype(np.float64)), unit(Zb.astype(np.float64))
    c, cp = unit(Ua.mean((0, 1))), unit(Ua.mean(0))
    return {"const": float((Ub @ c).mean()), "pos": float(np.einsum("ntd,td->nt", Ub, cp).mean())}


def report(Za, Zb, mode):
    mu_pos, mu_glob = fit(Za)
    mu = mu_pos if mode == "pos" else mu_glob
    return mu, {"raw": ceilings(Za, Zb), "centered": ceilings(Za - mu, Zb - mu)}


def selftest():
    """The gate must fail on what it exists to catch: a per-position constant survives global centring."""
    rng = np.random.default_rng(0)
    iid = rng.standard_normal((80, 16, 64))
    shared = iid + 10.0 * rng.standard_normal(64)
    _, r = report(shared[0::2], shared[1::2], "global")
    assert r["raw"]["const"] > 0.98 and r["centered"]["const"] < 0.1 and r["centered"]["pos"] < 0.2, r
    posc = iid + 10.0 * rng.standard_normal((16, 64))
    _, r = report(posc[0::2], posc[1::2], "global")
    assert r["centered"]["pos"] > 0.9, r  # global centring leaves the per-position constant: gate FAILS
    _, r = report(posc[0::2], posc[1::2], "pos")
    assert r["centered"]["pos"] < 0.2 and r["centered"]["const"] < 0.1, r
    print("TARGET_MEAN_SELFTEST_OK")


def dataset(corpus):
    if corpus == "cxr14":
        from datasets.cxr14 import Cxr14Dataset

        c = f"{STORE}/datasets/cxr/chestxray14"
        return Cxr14Dataset(f"{c}/arrow", f"{c}/index_v2.npz", 224, "train", manifest_dir=f"{c}/manifest_v2")
    from datasets.git10m import Git10MDataset

    g = f"{STORE}/git10m"
    return Git10MDataset(f"{g}/arrow", f"{g}/index_all_cities_unique.npz", 224, which="train", holdout_every=100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--corpus", choices=("cxr14", "git10m"))
    ap.add_argument("--target")
    ap.add_argument("--mode", choices=("pos", "global"), default="pos")
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--tokens", type=int, default=196)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--float32", action="store_true", help="load DINOv3 in float32 (CPU has no bfloat16)")
    ap.add_argument("--gate", type=float, default=0.2)
    a = ap.parse_args()
    selftest()
    if a.selftest:
        return
    import torch

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    sys.path[:0] = [f"{root}/src", root]
    from models import align_targets as AT

    if a.float32:
        import eval.extract_dino as ED

        _load = ED.load_model
        ED.load_model = lambda p, w, d, dtype=None: _load(p, w, d, dtype=torch.float32)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ds = dataset(a.corpus)
    idx = np.unique(np.linspace(0, len(ds) - 1, a.n).astype(int))
    t = AT.build(a.target, a.device)
    print(f"{a.corpus}: {len(ds)} train rows, {len(idx)} strided images; target {t.name} dim {t.dim}", flush=True)
    Z = np.empty((len(idx), a.tokens, t.dim), dtype=np.float32)
    bs = 16
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            x = torch.stack([ds[int(j)]["img"] for j in idx[i : i + bs]]).to(a.device)
            Z[i : i + bs] = AT.match_grid(t.patches(x).float(), a.tokens).cpu().numpy()
            if i % (bs * 25) == 0:
                print(f"  {i}/{len(idx)}", flush=True)
    if not np.isfinite(Z).all():
        raise SystemExit("FATAL: non-finite target tokens")
    Za, Zb = Z[0::2], Z[1::2]
    mu, r = report(Za, Zb, a.mode)
    norms = np.linalg.norm(Z, axis=-1)
    print(
        f"COMMON_MODE {t.name}|{a.corpus}: const {r['raw']['const']:.6f}  pos {r['raw']['pos']:.6f}  "
        f"| after {a.mode} centring: const {r['centered']['const']:.6f}  pos {r['centered']['pos']:.6f}  "
        f"| token norm {norms.mean():.3f}, centred {np.linalg.norm(Z - mu, axis=-1).mean():.3f}"
    )
    worst = max(r["centered"].values())
    ok = worst <= a.gate
    print(f"GATE image-independent ceiling after centring {worst:.4f} <= {a.gate}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit("FATAL: centring leaves an image-independent shortcut; do NOT train on this mean")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(
        a.out, mean=mu.astype(np.float32), target=t.name, corpus=a.corpus, mode=a.mode, n_fit=len(Za),
        indices=idx, raw_const=r["raw"]["const"], raw_pos=r["raw"]["pos"],
        centered_const=r["centered"]["const"], centered_pos=r["centered"]["pos"],
    )  # fmt: skip
    print(f"TARGET_MEAN_OK {a.out} mean {mu.shape}")


if __name__ == "__main__":
    main()
