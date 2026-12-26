#!/bin/bash
# ============================================================================
# The remote-sensing proj arm with centred teacher targets (the Git-10M counterpart of the chest X-ray
# proj-ctr arm, experiments/isaac/cxr/arms.sh). ONE GPU per job (the GPU Utilization Policy cancels a job
# that leaves an allocated GPU idle for 120 min, so no whole-node train + extract job):
#
#   1. train     git10m/train.sbatch with the production exports of the seed-42 proj run (ARM=proj,
#                index_all_cities_unique, 20,000 steps, batch 2 x accumulation 4, checkpoints every 500;
#                every other setting is train.sbatch's default, as in that run) plus TARGET_CENTER.
#   2. after GIT10M_TRAIN_OK, by hand (lines printed below): the six-dataset extraction array and the
#      generation eval from the run's lora_last checkpoint.
#
#   bash experiments/isaac/git10m/arm_ctr.sh [--submit]       SEED (default 42)
#   TARGET_CENTER  mean file from target_mean.sbatch CORPUS=git10m TARGET=dinov3_vit7b16_sat MODE=pos HFLIP=1
#                  (training flips horizontally: a per-position mean must be fitted on mirrored views too;
#                  MODE=global is position-free and also accepted). Dry run by default.
# ============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
STORE="${STORE:-/lustre/isaac24/scratch/jdosch1/DiT_remote_sensing}"
SEED="${SEED:-42}"
TARGET_CENTER="${TARGET_CENTER:-$STORE/models/target_means/dinov3_vit7b16_sat_git10m_pos_hflip_n4000.npz}"
for v in ARM ALIGN_TARGET SEM_T_WEIGHTS STOP_STEP TARGET_SHUFFLE RANK LORA_ALPHA LR ALIGN_WEIGHT T_WEIGHTS K HFLIP CD \
         EXTRA RESUME CORPUS EXTRACT_DATASETS SMOKE; do
    [ -z "${!v:-}" ] || { echo "FATAL: $v is set in this shell; the reference run used the defaults" >&2; exit 1; }
done
[ -f "$TARGET_CENTER" ] || { echo "FATAL: TARGET_CENTER=$TARGET_CENTER does not exist" >&2; exit 1; }
"$HOME/.conda/envs/DiTF/bin/python" - "$TARGET_CENTER" <<'PY'
import sys
import numpy as np

with np.load(sys.argv[1]) as f:
    got = {k: (str(f[k]) if k in f.files else "") for k in ("corpus", "target", "mode", "hflip")}
ok = got["corpus"] == "git10m" and got["target"] == "dinov3_vit7b16_sat" and (got["mode"] == "global" or got["hflip"] == "True")
print("TARGET_CENTER check:", got, "OK" if ok else "MISMATCH (want Git-10M, the sat teacher, and mode global or mirrored views)")
sys.exit(0 if ok else 1)
PY
EXPORT="--export=ALL,ARM=proj,SEED=$SEED,INDEX=$STORE/git10m/index_all_cities_unique.npz,TRAIN_STEPS=20000,BATCH_SIZE=2,GRAD_ACCUM=4,CKPT_EVERY=500,TARGET_CENTER=$TARGET_CENTER"
cmd=(sbatch --parsable -p ai-tenn -q ai-tenn -t 2-00:00:00 --job-name="git10m-train-proj-ctr-s$SEED" "$EXPORT" experiments/isaac/git10m/train.sbatch)
echo "train:   ${cmd[*]}"
echo "then:    sbatch --job-name=git10m-eval-proj-ctr-s$SEED --array=0-5 --export=ALL,CKPT=<run>/checkpoints/lora_last_step00020000.pt experiments/isaac/git10m/extract_ckpt.sbatch"
echo "         sbatch --job-name=git10m-gen-eval-proj-ctr-s$SEED --export=ALL,CKPT=<same> experiments/isaac/git10m/gen_eval.sbatch"
if [ "${1:-}" = "--submit" ]; then mkdir -p logs; "${cmd[@]}"; else echo "(dry run: add --submit)"; fi
