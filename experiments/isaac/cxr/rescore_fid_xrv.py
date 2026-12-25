"""FID_XRV: re-score saved CXR gen-eval samples on chest X-ray domain features (no regeneration).

Second, declared Frechet distance for the CXR rows, reported NEXT TO the Inception FID (which stays
the primary number). Extractor: eval.gen_metrics.XRVFeatures (TorchXRayVision DenseNet-121
"densenet121-res224-all", 1024-d pooled features). Declared 2026-12-24, before any FID_XRV value
was computed, so it cannot have been chosen for the ranking it gives.

Every gen-eval run dir (<gen-root>/<run>/) holds samples/*.png, fid_ref/*.png and gen_metrics.json.
For each dir this
  1. checks the PNGs ARE the scored images: sha1 of samples == gen_metrics.json "fake", sha1 of
     fid_ref == "real" (fatal otherwise);
  2. requires one reference across all dirs (same "real" sha1), so every row is scored against the
     identical images;
  3. writes <dir>/gen_metrics_xrv.json with FID_XRV, KID_XRV and the recorded Inception FID
     (refuses to overwrite a different result).
GATES (executed, printed PASS / FAIL; on FAIL the summary says do NOT quote):
  floor   : FID_XRV between the two halves of the reference (even / odd rows) must be below every
            model's FID_XRV (computed on the same half size, so the small-n bias is matched);
  power   : a blurred copy of the reference (8x average pool, upsampled) must score at least 10x the
            floor against the reference, i.e. the features see image degradation;
Prints a table and RESCORE_FID_XRV_OK; writes --summary json.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from eval import gen_metrics as GM  # noqa: E402

SCRATCH = "/lustre/isaac24/scratch/jdosch1/DiT_remote_sensing"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-root", default=f"{SCRATCH}/models/cxr14_gen_eval/n5000_g1.0")
    ap.add_argument("--pkg-dir", default=f"{SCRATCH}/cache/pydeps/torchxrayvision")
    ap.add_argument("--weights-dir", default=f"{SCRATCH}/cache/torchxrayvision")
    ap.add_argument("--summary", required=True)
    ap.add_argument("--subsets", type=int, default=100)
    ap.add_argument("--only", default="", help="comma-separated run-dir basenames (default: all)")
    a = ap.parse_args()
    import torch
    import torch.nn.functional as F

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ext = GM.XRVFeatures(dev, a.pkg_dir, a.weights_dir)
    print(f"[fid-xrv] extractor {ext.name} device {dev}", flush=True)
    only = {s for s in a.only.split(",") if s}
    dirs = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(a.gen_root, "*", "gen_metrics.json")))
    dirs = [d for d in dirs if not only or os.path.basename(d) in only]
    if not dirs:
        raise SystemExit(f"no gen_metrics.json under {a.gen_root}")

    ref_sha, f_ref, half, floor, power = None, None, None, None, None
    rows, pending = [], []
    for run in dirs:
        g = json.load(open(os.path.join(run, "gen_metrics.json")))
        if ref_sha is None:
            ref = GM._load_pngs(os.path.join(run, "fid_ref"), None)
            if GM.image_identity(ref)["sha1"] != g["real"]["sha1"]:
                raise SystemExit(f"{run}: fid_ref/*.png are not the recorded reference")
            ref_sha = g["real"]["sha1"]
            f_ref = ext(ref)
            half = len(f_ref) // 2
            floor = GM.fid(f_ref[0::2][:half], f_ref[1::2][:half])
            x = torch.from_numpy(ref).permute(0, 3, 1, 2).float() / 255.0
            blur = F.interpolate(F.avg_pool2d(x, 8), size=x.shape[-2:], mode="bilinear", align_corners=False)
            power = GM.fid(f_ref, ext((blur * 2 - 1).clamp(-1, 1)))
            del x, blur, ref
            print(
                f"[fid-xrv] reference n={len(f_ref)} sha1={ref_sha[:12]} half-split FID_XRV={floor:.4f} "
                f"blurred-reference FID_XRV={power:.4f}",
                flush=True,
            )
        elif g["real"]["sha1"] != ref_sha:
            raise SystemExit(f"{run}: reference sha1 {g['real']['sha1'][:12]} differs from {ref_sha[:12]}")
        fake = GM._load_pngs(os.path.join(run, "samples"), None)
        if GM.image_identity(fake)["sha1"] != g["fake"]["sha1"]:
            raise SystemExit(f"{run}: samples/*.png are not the scored samples (sha1 mismatch)")
        if len(fake) != len(f_ref):
            raise SystemExit(f"{run}: n differs: reference {len(f_ref)}, samples {len(fake)}")
        f_fake = ext(fake)
        fid = GM.fid(f_ref, f_fake)
        fid_half = GM.fid(f_ref[0::2][:half], f_fake[1::2][:half])
        km, ks = GM.kid(f_ref, f_fake, subsets=a.subsets)
        res = {
            "run": os.path.basename(run),
            "checkpoint": g.get("checkpoint"),
            "n": len(f_fake),
            "fid_xrv": fid,
            "fid_xrv_half": fid_half,
            "kid_xrv_mean": km,
            "kid_xrv_std": ks,
            "kid_subsets": a.subsets,
            "extractor": ext.name,
            "real": g["real"],
            "fake": g["fake"],
            "device": dev,
            "fid_inception": g["fid"],
            "kid_inception": g["kid_mean"],
            "reference_half_split_fid_xrv": floor,
            "reference_blurred_fid_xrv": power,
        }
        pending.append((os.path.join(run, "gen_metrics_xrv.json"), res))
        ck = (g.get("checkpoint") or {}).get("lora_checkpoint") or "pretrained"
        rows.append(res | {"checkpoint": ck})
        print(
            f"{os.path.basename(run):28s} {ck.split('/models/cxr14/')[-1][:58]:58s} FID_XRV {fid:8.4f} "
            f"(half {fid_half:8.4f}) KID_XRV {km:.5f}  Inception FID {g['fid']:7.2f}",
            flush=True,
        )

    worst = min(r["fid_xrv_half"] for r in rows)
    gates = {
        "floor": bool(floor < worst),
        "power": bool(power >= 10 * floor),
    }
    print(
        f"GATE floor: reference half-split {floor:.4f} < smallest model half-size FID_XRV {worst:.4f} "
        f"{'PASS' if gates['floor'] else 'FAIL'}"
    )
    print(
        f"GATE power: blurred reference {power:.4f} >= 10 x half-split {floor:.4f} "
        f"{'PASS' if gates['power'] else 'FAIL'}"
    )
    ok = all(gates.values())
    with open(a.summary, "w") as f:
        json.dump(
            {
                "extractor": ext.name,
                "device": dev,
                "reference_sha1": ref_sha,
                "gates": gates,
                "ok": ok,
                "rows": rows,
            },
            f,
            indent=1,
        )
    if not ok:
        print("FID_XRV GATE FAIL: do NOT quote any row above; no per-run file written")
        return 1
    for out, res in pending:
        if os.path.exists(out):
            prev = json.load(open(out))
            if prev["fake"]["sha1"] != res["fake"]["sha1"] or abs(
                prev["fid_xrv"] - res["fid_xrv"]
            ) > 0.01 * max(prev["fid_xrv"], 1e-9):
                raise SystemExit(f"{out} exists with a different result: refusing to overwrite")
            continue
        with open(out, "w") as f:
            json.dump(res, f, indent=1)
    print("RESCORE_FID_XRV_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
