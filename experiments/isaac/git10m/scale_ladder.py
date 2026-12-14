"""Does denoising quality change with ground scale, and does adaptation change that? (user question
2026-11-13, after the null-prompt coverage analysis could not separate scale from reference density.)

Null-prompt samples start from pure noise and carry no scale label, so a scale-ordered figure built
from them is retrieval. This is the controlled version on REAL Git-10M Google tiles, whose zoom level
(10 coarse .. 18 fine) is known:

  prepare (CPU)  * per-zoom sample: --per-zoom geo-held-out tiles (excluded.csv, never in a training
                   index, checked) at every zoom, taken by a fixed stride over (shard, row): unselected.
                 * ladders: sites that have a tile at EVERY zoom 10..18 (parent of z_x_y is
                   z-1_x>>1_y>>1), --ladders held-out sites by stride plus the first site of the
                   training pool, labelled as seen.
                 Tiles are decoded exactly like the FID reference (geo_heldout_ref.py), at the training
                 resolution.
  run (GPU)      one arm (pretrained or a LoRA checkpoint), null prompt, guidance 1.0 (the operating
                 point every arm was trained and scored at):
                 * flow-matching loss per image at T_GRID, the training objective
                   mean((v_pred - (noise - x0))^2) on x_t = t noise + (1 - t) x0, with ONE fixed noise
                   draw per tile index, identical in every arm;
                 * ladders: x_t at LADDER_T, denoised to t = 0 on the sampler's own shifted schedule
                   truncated at t, decoded and saved.
  report (CPU)   per zoom and t: mean loss per arm and the paired difference arm - pretrained on the
                 same tiles and noise (image-level bootstrap, rule 4), the ladder grids, a curve figure.

What a number here can and cannot say. The raw loss at a zoom mixes model quality with how hard that
zoom's content is (smooth coarse tiles are easier to denoise), so raw loss against zoom is NOT a
degradation curve. The claim-bearing statistic is the PAIRED difference between arms on identical
tiles and noise. T_GRID and LADDER_T are fixed here, before any result exists (rule 1).

Gates (printed PASS / FAIL, exit 1 on FAIL):
  run     VAE round trip PSNR; loss finite; the flow target is the right one (the true target must
          beat both its negation and a target built from another image's latent).
  report  every arm scored the same tiles (image sha1) on the same x_t (sha1); no arm gate failed.
Prints SCALE_LADDER_PREP_OK / SCALE_LADDER_OK <tag> / SCALE_LADDER_REPORT_OK.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for _p in (HERE, REPO_ROOT, os.path.join(REPO_ROOT, "src"), os.path.join(REPO_ROOT, "src", "models")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

STORE = "/lustre/isaac24/scratch/jdosch1/DiT_remote_sensing"
ZMIN, ZMAX = 10, 18
T_GRID = (0.25, 0.5, 0.75)
LADDER_T = (0.5, 0.75)
PSNR_FLOOR_DB = 20.0
ARM_LABELS = {
    "pretrained": "Pretrained",
    "fm-s42": "FM-only",
    "sem-s42": "Semantic-only",
    "naive-s42": "Joint",
    "proj-s42": "Projected joint",
}
BASE_ARM = "pretrained"
NOISE_RULE = (
    "torch.Generator('cpu').manual_seed(seed * 1_000_003 + tile_index), randn (1, 16, H/8, W/8) fp32 -> bf16"
)


# --------------------------------------------------------------------------------------------- pure
def parse_loc(loc: str) -> tuple[int, int, int]:
    """'z_x_y' -> (z, x, y). Refuses anything that is not three non-negative integers in tile range."""
    parts = str(loc).split("_")
    if len(parts) != 3:
        raise ValueError(f"google_location {loc!r} is not z_x_y")
    z, x, y = (int(p) for p in parts)
    if z < 0 or not (0 <= x < 2**z and 0 <= y < 2**z):
        raise ValueError(f"google_location {loc!r} is outside the zoom-{z} tile range")
    return z, x, y


def ancestors(tile: tuple[int, int, int], zmin: int) -> list[tuple[int, int, int]]:
    """The tile and its parents down to zoom zmin, finest first."""
    z, x, y = tile
    if z < zmin:
        raise ValueError(f"tile zoom {z} is below zmin {zmin}")
    return [(z - k, x >> k, y >> k) for k in range(z - zmin + 1)]


def full_chains(tiles, zmin: int = ZMIN, zmax: int = ZMAX) -> list[list[tuple[int, int, int]]]:
    """Every finest-zoom tile whose parents at ALL zooms zmin..zmax are also in `tiles`, as chains ordered
    coarse to fine, sorted. `tiles`: a set (or dict) of (z, x, y)."""
    out = []
    for t in tiles:
        if t[0] != zmax:
            continue
        ch = ancestors(t, zmin)
        if all(c in tiles for c in ch):
            out.append(ch[::-1])
    out.sort()
    return out


def stride_pick(items: list, n: int) -> list:
    """n items at a fixed stride (index i * len // n): deterministic and unselected. Refuses a short list."""
    if n <= 0:
        raise ValueError(f"n={n} must be positive")
    if len(items) < n:
        raise ValueError(f"only {len(items)} items, need {n}")
    return [items[i * len(items) // n] for i in range(n)]


def truncated_schedule(ts: list[float], t_start: float) -> list[float]:
    """The tail of a descending sampler schedule (1 .. 0) that starts at the first step <= t_start.
    The caller noises to ts'[0] (the schedule's own value, not t_start) and denoises along ts'."""
    if not 0.0 < t_start <= 1.0:
        raise ValueError(f"t_start={t_start} must be in (0, 1]")
    if len(ts) < 2 or any(a <= b for a, b in zip(ts[:-1], ts[1:])) or abs(ts[-1]) > 1e-9:
        raise ValueError("schedule must be strictly descending and end at 0")
    k = next(i for i, t in enumerate(ts) if t <= t_start + 1e-9)
    tail = ts[k:]
    if len(tail) < 2:
        raise ValueError(f"t_start={t_start} leaves no denoising step")
    return tail


def noise_seed(seed: int, tile_index: int) -> int:
    return seed * 1_000_003 + tile_index


def per_image_mse(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Mean squared error per row over every other axis (float64)."""
    d = pred.astype(np.float64) - target.astype(np.float64)
    return (d * d).reshape(d.shape[0], -1).mean(axis=1)


def psnr_uint8(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """PSNR in dB per image for uint8 NHWC arrays (inf for identical images)."""
    mse = per_image_mse(a, b)
    with np.errstate(divide="ignore"):
        return np.where(mse == 0, np.inf, 10.0 * np.log10(255.0**2 / np.maximum(mse, 1e-300)))


def paired_bootstrap(d: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Mean of per-image paired differences with a percentile 95 % interval; the resampling unit is the
    image (rule 4)."""
    d = np.asarray(d, dtype=np.float64)
    if d.ndim != 1 or d.size < 2 or not np.isfinite(d).all():
        raise ValueError("paired differences must be a finite 1-D vector of at least 2 images")
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": int(d.size), "mean": float(d.mean()), "lo": float(lo), "hi": float(hi)}


def spearman_trend(zoom: np.ndarray, d: np.ndarray, n_boot: int = 2_000, seed: int = 0) -> dict:
    """Spearman rho between zoom and the per-image paired difference, with a percentile 95 % interval from
    an image-level bootstrap. rho < 0: the arm's loss, relative to the base arm, grows toward COARSE zoom."""
    from scipy.stats import spearmanr

    zoom, d = np.asarray(zoom, dtype=np.float64), np.asarray(d, dtype=np.float64)
    if zoom.shape != d.shape or d.ndim != 1 or d.size < 3 or not np.isfinite(d).all():
        raise ValueError("zoom and differences must be matching finite 1-D vectors of at least 3 images")
    if np.unique(zoom).size < 2:
        raise ValueError("a trend needs at least two zoom levels")
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, d.size, size=d.size)
        if np.unique(zoom[i]).size > 1 and np.unique(d[i]).size > 1:
            boots.append(spearmanr(zoom[i], d[i]).statistic)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n": int(d.size), "rho": float(spearmanr(zoom, d).statistic), "lo": float(lo), "hi": float(hi)}


def image_sha1(arr: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(arr).tobytes()).hexdigest()


def check_same_inputs(manifests: dict) -> list[str]:
    """Problems that make arms incomparable: different tiles, different x_t, different grids, a failed gate.
    Empty list = comparable. `manifests`: {tag: run manifest}."""
    problems = []
    tags = sorted(manifests)
    ref = manifests[tags[0]]
    for tag in tags:
        m = manifests[tag]
        for key in (
            "tiles_sha1",
            "xt_sha1",
            "t_grid",
            "ladder_t",
            "steps",
            "guidance",
            "img_size",
            "n_tiles",
        ):
            if m.get(key) != ref.get(key):
                problems.append(f"{tag}: {key} {m.get(key)!r} != {tags[0]} {ref.get(key)!r}")
        for g, ok in (m.get("gates") or {}).items():
            if ok is not True:
                problems.append(f"{tag}: gate {g} is {ok!r}")
        if not m.get("gates"):
            problems.append(f"{tag}: no gates recorded")
    return problems


# ------------------------------------------------------------------------------------------ prepare
def _read_google(manifest_dir: str, fname: str):
    """Google tiles of one dedup manifest with zoom / x / y. unassessable.csv has no google_location column
    (its rows have no coordinates); that is accepted only when it provably holds no Google tile."""
    import pandas as pd

    path = os.path.join(manifest_dir, fname)
    cols = ["shard", "row", "img_name", "google_location", "source"]
    header = pd.read_csv(path, nrows=0).columns.tolist()
    missing = [c for c in cols if c not in header]
    if missing == ["google_location"]:
        df = pd.read_csv(path, usecols=["img_name", "source"], dtype=str)
        stray = (df["source"] == "google_tile") | df["img_name"].str.startswith("Google-")
        if stray.any():
            raise SystemExit(f"{path}: {int(stray.sum())} Google tiles but no google_location column")
        print(f"{fname}: no google_location column and no Google tile among {len(df)} rows", flush=True)
        return pd.DataFrame({c: pd.Series(dtype="int64") for c in ("shard", "row", "zoom", "x", "y")}).assign(
            img_name=pd.Series(dtype=str), google_location=pd.Series(dtype=str)
        )
    if missing:
        raise SystemExit(f"{path}: columns {missing} missing (header {header})")
    df = pd.read_csv(path, usecols=cols, dtype={"img_name": str, "google_location": str, "source": str})
    df = df[df["source"] == "google_tile"].drop(columns="source").reset_index(drop=True)
    zxy = np.array([parse_loc(v) for v in df["google_location"]], dtype=np.int64).reshape(-1, 3)
    df["zoom"], df["x"], df["y"] = zxy[:, 0], zxy[:, 1], zxy[:, 2]
    return df


def prepare(a) -> int:
    if os.path.exists(a.out) and os.listdir(a.out):
        raise SystemExit(f"{a.out} exists and is not empty: tile sets are never overwritten")
    import pandas as pd
    import pyarrow as pa
    import pyarrow.ipc as ipc
    import torch
    from datasets.git10m import BATCH_ROWS, shard_name
    from geo_heldout_ref import assert_disjoint
    from PIL import Image
    from torchvision.transforms import PILToTensor

    held = _read_google(a.manifest_dir, "excluded.csv")
    pool = pd.concat(
        [_read_google(a.manifest_dir, f) for f in ("retained.csv", "unassessable.csv")], ignore_index=True
    )
    print(f"google tiles: held-out {len(held)}, training pool {len(pool)}", flush=True)
    twin = held["img_name"].isin(set(pool["img_name"]))
    print(f"twin guard: {int(twin.sum())} held-out tiles share an img_name with the training pool, dropped")
    held = held[~twin].sort_values(["shard", "row"]).reset_index(drop=True)
    zooms = sorted(set(held["zoom"]) | set(pool["zoom"]))
    if zooms != list(range(ZMIN, ZMAX + 1)):
        raise SystemExit(f"GATE zoom range FAIL: found {zooms}, expected {ZMIN}..{ZMAX}")
    print(f"GATE zoom range PASS: {ZMIN}..{ZMAX}")

    rows = []
    for z in range(ZMIN, ZMAX + 1):
        sub = held[held["zoom"] == z]
        for i in stride_pick(list(range(len(sub))), a.per_zoom):
            r = sub.iloc[i]
            rows.append(("zoom", -1, "held-out", r))
    for status, df, n in (("held-out", held, a.ladders), ("training pool", pool, 1)):
        key = {(int(z), int(x), int(y)): i for i, (z, x, y) in enumerate(zip(df["zoom"], df["x"], df["y"]))}
        chains = full_chains(key)
        print(
            f"{status}: {len(chains)} full z{ZMIN}..z{ZMAX} chains under {len({c[0] for c in chains})} distinct z{ZMIN} tiles"
        )
        if len(chains) < n:
            raise SystemExit(f"{status}: only {len(chains)} full chains, need {n}")
        base = len({s for k, s, _, _ in rows if k == "ladder"})
        for s, ch in enumerate(stride_pick(chains, n)):
            for t in ch:
                rows.append(("ladder", base + s, status, df.iloc[key[t]]))
    sel = pd.DataFrame(
        [
            {
                "kind": k,
                "site": s,
                "status": st,
                "zoom": int(r["zoom"]),
                "x": int(r["x"]),
                "y": int(r["y"]),
                "shard": int(r["shard"]),
                "row": int(r["row"]),
                "img_name": r["img_name"],
            }
            for k, s, st, r in rows
        ]
    )
    disjoint = assert_disjoint(sel[sel["status"] == "held-out"], a.train_index)
    z = np.load(a.train_index)
    train = set(zip(z["shard"].astype(np.int64).tolist(), z["row"].astype(np.int64).tolist()))
    sel["in_train_index"] = [(s, r) in train for s, r in zip(sel["shard"], sel["row"])]

    os.makedirs(a.out, exist_ok=True)
    readers, imgs = {}, []
    for k, (s, r, name) in enumerate(zip(sel["shard"], sel["row"], sel["img_name"])):
        rd = readers.get(s)
        if rd is None:
            rd = readers[s] = ipc.open_file(pa.memory_map(os.path.join(a.arrow_dir, shard_name(int(s)))))
        b = rd.get_batch(int(r) // BATCH_ROWS)
        j = int(r) % BATCH_ROWS
        got, raw = b.column("img_name")[j].as_py(), b.column("image_bytes")[j].as_py()
        if got != name:
            raise SystemExit(f"shard {s} row {r}: arrow img_name {got!r} != manifest {name!r}")
        img = (
            Image.open(io.BytesIO(raw))
            .convert("RGB")
            .resize((a.img_size, a.img_size), Image.Resampling.BICUBIC)
        )
        x = (PILToTensor()(img) / 255.0 - 0.5) * 2  # == Git10M.__getitem__ / geo_heldout_ref
        u8 = ((x.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).numpy()
        imgs.append(u8)
        Image.fromarray(u8).save(os.path.join(a.out, f"{k:05d}.png"))
    arr = np.stack(imgs)
    sel.to_csv(os.path.join(a.out, "rows.csv"), index=False)
    man = {
        "kind": "scale ladder tiles: Git-10M Google tiles by zoom (held-out sample + same-site ladders)",
        "manifest_dir": a.manifest_dir,
        "n": int(len(sel)),
        "per_zoom": a.per_zoom,
        "ladders_heldout": a.ladders,
        "img_size": a.img_size,
        "twin_guard_dropped": int(twin.sum()),
        "tiles_sha1": image_sha1(arr),
        "disjoint_check": disjoint,
        "ladder_rows_in_train_index": int(sel[sel["kind"] == "ladder"]["in_train_index"].sum()),
    }
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    print(json.dumps(man, indent=1))
    print("SCALE_LADDER_PREP_OK")
    return 0


def load_tiles(tiles_dir: str):
    """(uint8 NHWC array, rows DataFrame, manifest); the PNGs must hash to the manifest's identity."""
    import pandas as pd
    from PIL import Image

    man = json.load(open(os.path.join(tiles_dir, "manifest.json")))
    rows = pd.read_csv(os.path.join(tiles_dir, "rows.csv"))
    arr = np.stack(
        [
            np.asarray(Image.open(os.path.join(tiles_dir, f"{k:05d}.png")).convert("RGB"))
            for k in range(len(rows))
        ]
    )
    if len(rows) != man["n"] or image_sha1(arr) != man["tiles_sha1"]:
        raise SystemExit(f"{tiles_dir}: PNGs do not match manifest.json (n or sha1): tile set was modified")
    return arr, rows, man


# ---------------------------------------------------------------------------------------------- run
def run(a) -> int:
    import torch
    from models.flux.feat_flux import prepare as pack
    from models.flux.sampling import denoise, get_schedule, unpack
    from PIL import Image
    from prompt_gen import build_model
    from tasks.train_diffusion import _expand_null_embeddings

    if os.path.exists(a.out) and os.listdir(a.out):
        raise SystemExit(f"{a.out} exists and is not empty (a finished or a failed run): never overwritten")
    if a.ckpt and not os.path.isfile(a.ckpt):
        raise SystemExit(f"--ckpt {a.ckpt} does not exist")
    arr, rows, tman = load_tiles(a.tiles)
    N, H = arr.shape[0], arr.shape[1]
    if arr.shape[1] != arr.shape[2] or H != tman["img_size"]:
        raise SystemExit(f"tiles are {arr.shape[1:3]}, manifest says {tman['img_size']}")
    device = torch.device(a.device)
    torch.backends.cudnn.deterministic = True  # the VAE latent of a tile must be bit-identical in every arm
    torch.backends.cudnn.benchmark = False
    feat = build_model(a.ckpt, a.guidance, H, a.seed)
    flux, ae = feat.model, feat.ae
    flux.eval()
    ae_dtype = next(ae.parameters()).dtype

    def fwd(x_t, t: float):
        img, img_ids = pack(x_t)
        img, img_ids = img.to(device), img_ids.to(device)
        n = img.shape[0]
        txt, txt_ids, y = _expand_null_embeddings(feat, batch_size=n, device=device, dtype=img.dtype)
        return flux(
            img=img, img_ids=img_ids, txt=txt, txt_ids=txt_ids, y=y,
            timesteps=torch.full((n,), t, dtype=img.dtype, device=device),
            guidance=torch.full((n,), a.guidance, device=device, dtype=img.dtype),
        )  # fmt: skip

    def decode(packed):
        x = unpack(packed.float(), H, H)
        pix = ae.decode(x.to(ae_dtype)).float().clamp(-1, 1)
        return ((pix + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()

    loss = np.full((N, len(T_GRID)), np.nan)
    loss_neg = np.full((N, len(T_GRID)), np.nan)
    loss_other = np.full((N, len(T_GRID)), np.nan)
    xt_hash = hashlib.sha1()
    rt_psnr, ladder_start = [], {}
    is_ladder = (rows["kind"] == "ladder").to_numpy()

    def batch(idx: list[int], lad: list[int], store: bool):
        """Every code path for the tiles `idx` (ladder denoising for `lad`); store=False computes and
        discards (the preflight)."""
        x = torch.from_numpy(arr[idx]).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        x0 = ae.encode(x.to(ae_dtype)).to(torch.bfloat16)
        # CPU generator: the draw does not depend on the GPU model
        eps = torch.cat(
            [
                torch.randn(
                    (1, *x0.shape[1:]), generator=torch.Generator().manual_seed(noise_seed(a.seed, i))
                )
                for i in idx
            ]
        ).to(device=device, dtype=torch.bfloat16)
        psnr = psnr_uint8(decode(pack(x0)[0]), arr[idx])
        target = pack(eps - x0)[0].float().cpu().numpy()
        for j, t in enumerate(T_GRID):
            x_t = (t * eps.float() + (1.0 - t) * x0.float()).to(torch.bfloat16)
            v = fwd(x_t, t).float().cpu().numpy()
            if v.shape != target.shape:
                raise SystemExit(f"velocity shape {v.shape} != target shape {target.shape}")
            if store:
                xt_hash.update(x_t.float().cpu().numpy().tobytes())
                loss[idx, j] = per_image_mse(v, target)
                loss_neg[idx, j] = per_image_mse(v, -target)
                loss_other[idx, j] = per_image_mse(v, np.roll(target, 1, axis=0))
        for t_start in LADDER_T if lad else ():
            sel = [idx.index(i) for i in lad]
            seq = pack(x0[sel])[0].shape[1]
            ts = truncated_schedule(get_schedule(a.steps, seq, shift=True), t_start)
            x_t = (ts[0] * eps[sel].float() + (1.0 - ts[0]) * x0[sel].float()).to(torch.bfloat16)
            img, img_ids = pack(x_t)
            img, img_ids = img.to(device), img_ids.to(device)
            txt, txt_ids, y = _expand_null_embeddings(
                feat, batch_size=len(sel), device=device, dtype=img.dtype
            )
            out = decode(denoise(flux, img, img_ids, txt, txt_ids, y, timesteps=ts, guidance=a.guidance))
            if out.shape != (len(sel), H, H, 3):
                raise SystemExit(f"decoded ladder batch is {out.shape}, expected {(len(sel), H, H, 3)}")
            if store:
                ladder_start[f"{t_start:.2f}"] = {"t": float(ts[0]), "steps": len(ts) - 1}
                xt_hash.update(x_t.float().cpu().numpy().tobytes())
                for o, i in zip(out, lad):
                    Image.fromarray(o).save(os.path.join(a.out, "ladder", f"t{t_start:.2f}_{i:05d}.png"))
        return psnr

    reg_prev = ae.reg.sample
    ae.reg.sample = False  # posterior mean: the latent of a tile is the same in every arm
    try:
        with torch.no_grad():
            # preflight: two tiles through the loss, the ladder denoising and the decoder, nothing kept, so a
            # broken path stops the run in its first minute instead of at the ladder rows (the last tiles)
            pre = list(range(min(2, N)))
            batch(pre, pre, store=False)
            print("preflight ok: loss, ladder and decode paths ran on 2 tiles", flush=True)
            os.makedirs(os.path.join(a.out, "ladder"), exist_ok=True)
            for b0 in range(0, N, a.batch):
                idx = list(range(b0, min(N, b0 + a.batch)))
                psnr = batch(idx, [i for i in idx if is_ladder[i]], store=True)
                if b0 < 64:
                    rt_psnr.append(psnr)
                print(f"  {idx[-1] + 1}/{N}", flush=True)
    finally:
        ae.reg.sample = reg_prev

    rt = float(np.concatenate(rt_psnr).mean())
    # roll(target) pairs the last image of a batch with the first: every row gets another image's target,
    # except in a batch of one, where it is the image's own (excluded from the control).
    multi = np.ones(N, dtype=bool)
    if N % a.batch == 1:
        multi[-1] = False
    gates = {
        "vae_round_trip_psnr": bool(rt >= PSNR_FLOOR_DB),
        "loss_finite": bool(np.isfinite(loss).all()),
        "target_sign": bool(loss.mean() < loss_neg.mean()),
        "target_is_this_image": bool(loss[multi].mean() < loss_other[multi].mean()),
    }
    print(f"VAE round trip PSNR {rt:.2f} dB (floor {PSNR_FLOOR_DB}); loss mean {loss.mean():.6f}, "
          f"negated target {loss_neg.mean():.6f}, other image's target {loss_other[multi].mean():.6f}")  # fmt: skip
    for g, ok in gates.items():
        print(f"GATE {g} {'PASS' if ok else 'FAIL'}")
    np.savez(
        os.path.join(a.out, "loss.npz"),
        loss=loss,
        loss_neg=loss_neg,
        loss_other=loss_other,
        t_grid=np.array(T_GRID),
    )
    ck_sha = ""
    if a.ckpt:
        h = hashlib.sha1()
        with open(a.ckpt, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        ck_sha = h.hexdigest()
    man = {
        "tag": a.tag,
        "ckpt": a.ckpt,
        "ckpt_sha1": ck_sha,
        "tiles": os.path.abspath(a.tiles),
        "tiles_sha1": tman["tiles_sha1"],
        "n_tiles": N,
        "img_size": H,
        "steps": a.steps,
        "guidance": a.guidance,
        "seed": a.seed,
        "noise_rule": NOISE_RULE,
        "t_grid": list(T_GRID),
        "ladder_t": list(LADDER_T),
        "ladder_start": ladder_start,  # the schedule's own first value <= each nominal t, and the steps left
        "xt_sha1": xt_hash.hexdigest(),
        "vae_round_trip_psnr_db": rt,
        "gates": gates,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
    }
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    if not all(gates.values()):
        print(f"FATAL: gate FAIL for {a.tag}: do NOT quote any number from {a.out}")
        return 1
    print(f"SCALE_LADDER_OK {a.tag} n={N} xt_sha1={man['xt_sha1'][:12]}")
    return 0


# ------------------------------------------------------------------------------------------- report
def summarize(rows, losses: dict, n_boot: int = 10_000) -> dict:
    """{t: {zoom: {arm: {mean, n, diff_vs_base: {mean, lo, hi}, ratio_vs_base}}}} over the per-zoom sample
    (kind == 'zoom'). `losses`: {tag: (N, len(T_GRID)) array}."""
    if BASE_ARM not in losses:
        raise ValueError(f"the paired statistic needs the {BASE_ARM!r} arm")
    zs = rows["zoom"].to_numpy()
    samp = (rows["kind"] == "zoom").to_numpy()
    out = {}
    for j, t in enumerate(T_GRID):
        out[f"{t:.2f}"] = {}
        for z in sorted(set(zs[samp].tolist())):
            m = samp & (zs == z)
            base = losses[BASE_ARM][m, j]
            cell = {}
            for tag, L in sorted(losses.items()):
                v = L[m, j]
                cell[tag] = {"n": int(m.sum()), "mean": float(v.mean())}
                if tag != BASE_ARM:
                    cell[tag]["diff_vs_base"] = paired_bootstrap(v - base, n_boot=n_boot, seed=1000 * z + j)
                    cell[tag]["ratio_vs_base"] = float(v.mean() / base.mean())
            out[f"{t:.2f}"][str(z)] = cell
    return out


def trends(rows, losses: dict, n_boot: int = 2_000) -> dict:
    """{t: {arm: spearman_trend of zoom against (arm - base) per image}} over the per-zoom sample."""
    zs = rows["zoom"].to_numpy()
    samp = (rows["kind"] == "zoom").to_numpy()
    return {
        f"{t:.2f}": {
            tag: spearman_trend(zs[samp], L[samp, j] - losses[BASE_ARM][samp, j], n_boot=n_boot, seed=j)
            for tag, L in sorted(losses.items())
            if tag != BASE_ARM
        }
        for j, t in enumerate(T_GRID)
    }


def report(a) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw

    if os.path.exists(a.out) and os.listdir(a.out):
        raise SystemExit(f"{a.out} exists and is not empty: reports are never overwritten")
    arr, rows, tman = load_tiles(a.tiles)
    mans, losses = {}, {}
    for d in a.runs:
        m = json.load(open(os.path.join(d, "manifest.json")))
        if m["tag"] in mans:
            raise SystemExit(f"arm {m['tag']} given twice")
        mans[m["tag"]] = {**m, "dir": d}
        losses[m["tag"]] = np.load(os.path.join(d, "loss.npz"))["loss"]
    problems = check_same_inputs(mans)
    if next(iter(mans.values()))["tiles_sha1"] != tman["tiles_sha1"]:
        problems.append("runs were scored on a different tile set than --tiles")
    for p in problems:
        print("  " + p)
    print(f"GATE arms comparable {'FAIL' if problems else 'PASS'}: {len(mans)} arms, {len(rows)} tiles")
    if problems:
        print("FATAL: do NOT quote any cell: the arms did not see identical inputs")
        return 1
    os.makedirs(a.out, exist_ok=True)
    summ, trend = summarize(rows, losses), trends(rows, losses)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(
            {"tiles_sha1": tman["tiles_sha1"], "arms": sorted(mans), "summary": summ, "trend": trend},
            f,
            indent=1,
        )
    arms = [t for t in ARM_LABELS if t in mans] + sorted(t for t in mans if t not in ARM_LABELS)
    lines = [
        "# Scale ladder: flow-matching loss by Google zoom (held-out tiles, null prompt)",
        "",
        f"Tiles sha1 `{tman['tiles_sha1'][:12]}`, {tman['per_zoom']} per zoom. Paired difference = arm minus "
        f"{BASE_ARM} on the same tiles and noise, 95 % image-level bootstrap. Negative = lower loss than pretrained.",
        "Raw loss against zoom mixes content difficulty with model quality; compare arms within a row.",
    ]
    for t, by_z in summ.items():
        lines += ["", f"## t = {t}", "", "| zoom | " + " | ".join(ARM_LABELS.get(x, x) for x in arms) + " |"]
        lines += ["|" + "---|" * (len(arms) + 1)]
        for z, cell in by_z.items():
            cols = []
            for tag in arms:
                c = cell[tag]
                if tag == BASE_ARM:
                    cols.append(f"{c['mean']:.6f}")
                else:
                    d = c["diff_vs_base"]
                    cols.append(f"{c['mean']:.6f} ({d['mean']:+.6f} [{d['lo']:+.6f}, {d['hi']:+.6f}])")
            lines.append(f"| {z} | " + " | ".join(cols) + " |")
        lines += [
            "",
            "Trend (Spearman rho of zoom against the per-image difference; rho < 0 = worse toward coarse zoom):",
        ]
        for tag, tr in trend[t].items():
            lines.append(
                f"- {ARM_LABELS.get(tag, tag)}: rho {tr['rho']:+.6f} [{tr['lo']:+.6f}, {tr['hi']:+.6f}], n {tr['n']}"
            )
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, len(T_GRID), figsize=(4.2 * len(T_GRID), 3.4), sharey=True)
    for ax, (t, by_z) in zip(np.atleast_1d(axes), summ.items()):
        zs = [int(z) for z in by_z]
        for tag in arms:
            if tag == BASE_ARM:
                continue
            d = [by_z[str(z)][tag]["diff_vs_base"] for z in zs]
            mean = np.array([x["mean"] for x in d])
            err = np.array([[x["mean"] - x["lo"] for x in d], [x["hi"] - x["mean"] for x in d]])
            ax.errorbar(zs, mean, yerr=err, marker="o", ms=3, lw=1, capsize=2, label=ARM_LABELS.get(tag, tag))
        ax.axhline(0, color="0.4", lw=0.8)
        ax.set_title(f"t = {t}")
        ax.set_xlabel("Google zoom (10 coarse, 18 fine)")
    np.atleast_1d(axes)[0].set_ylabel("flow loss, arm minus pretrained")
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "loss_vs_zoom.png"), dpi=200)
    plt.close(fig)

    # ladder grids: rows = zoom coarse -> fine, columns = real + arms; one image per site and start t
    lad = rows[rows["kind"] == "ladder"]
    T, pad, head = arr.shape[1], 4, 18
    for site in sorted(lad["site"].unique()):
        sub = lad[lad["site"] == site].sort_values("zoom")
        status = sub["status"].iloc[0]
        for t_start in LADDER_T:
            cols = ["Real"] + [ARM_LABELS.get(x, x) for x in arms]
            sheet = Image.new("RGB", (40 + len(cols) * (T + pad), head + len(sub) * (T + pad)), "white")
            dr = ImageDraw.Draw(sheet)
            for c, name in enumerate(cols):
                dr.text((40 + c * (T + pad) + 2, 3), name, fill="black")
            for r, (i, z) in enumerate(zip(sub.index, sub["zoom"])):
                dr.text((2, head + r * (T + pad) + T // 2), f"z{z}", fill="black")
                sheet.paste(Image.fromarray(arr[i]), (40, head + r * (T + pad)))
                for c, tag in enumerate(arms):
                    p = os.path.join(mans[tag]["dir"], "ladder", f"t{t_start:.2f}_{i:05d}.png")
                    sheet.paste(
                        Image.open(p).convert("RGB"), (40 + (c + 1) * (T + pad), head + r * (T + pad))
                    )
            name = f"ladder_site{site}_{status.replace(' ', '_').replace('-', '')}_t{t_start:.2f}.png"
            sheet.save(os.path.join(a.out, name))
            print(f"wrote {name} ({status}; site by stride, not selected)")
    print("SCALE_LADDER_REPORT_OK")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--manifest-dir", default=f"{STORE}/geo_dedup/dedup_v3_b1000_cities")
    p.add_argument("--arrow-dir", default=f"{STORE}/git10m/arrow")
    p.add_argument("--train-index", default=f"{STORE}/git10m/index_all_cities_unique.npz")
    p.add_argument("--per-zoom", type=int, default=200)
    p.add_argument(
        "--ladders", type=int, default=4, help="held-out same-site ladders (plus one training-pool site)"
    )
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--out", required=True)
    p = sub.add_parser("run")
    p.add_argument("--tag", required=True)
    p.add_argument("--ckpt", default="", help="LoRA checkpoint; empty = pretrained FLUX.1-dev")
    p.add_argument("--tiles", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=28)
    p.add_argument("--guidance", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda", help="cuda; cpu only for the stub-model test")
    p = sub.add_parser("report")
    p.add_argument("--tiles", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"prepare": prepare, "run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
