#!/bin/bash
# ============================================================================
# The six tier-1 chest X-ray training arms (design 8.1), one train.sbatch job each with
# CORPUS=cxr14. Dry run by default (prints the sbatch lines); --submit submits them.
#
#   bash experiments/isaac/cxr/submit_arms.sh                 # print
#   bash experiments/isaac/cxr/submit_arms.sh --smoke --submit  # one proj smoke (run first)
#   bash experiments/isaac/cxr/submit_arms.sh --submit [arm ...]  # all six, or the named ones
#
# Arms (seed 42; every other setting is the paper's, passed explicitly -- a default is not a pin):
#   fm        ARM=fm    MedSigLIP (teacher measured only; no semantic gradient)
#   sem       ARM=sem   MedSigLIP
#   proj      ARM=proj  MedSigLIP          (headline; also scores the pretrained model: FID_STEP0=1)
#   semt-lo   ARM=proj  MedSigLIP, SEM_T_WEIGHTS="1 1 0 0 0 0 0 0 0"
#   semt-hi   ARM=proj  MedSigLIP, SEM_T_WEIGHTS="0 0 0 0 0 0 1 1 1"
#   web       ARM=proj  dinov3_vit7b16_web (teacher ablation)
# Named only (never part of "all six"): the proj weight x centring grid, proj-w5 | proj-w20 | proj-ctr |
# proj-w20-ctr (alignment weight 5 / 20, centred MedSigLIP targets; arms.sh).
# 20,000 steps, batch 2 x accumulation 4, LR 1e-3, warm-up 100, LoRA rank 4 / alpha 16, k = 28,
# t grid 100..900 with weights 1 1 1 1 1 1 1 0.5 0.5, guidance 1.0, 224 px, checkpoints every 500,
# snapshots every 2,000 (the quality curve, quality_curve.sbatch). Jobs run at --nice=$NICE (default 0;
# NICE=6000 queues them behind the user's own jobs and every other user's: age priority outweighs 100-130).
# ============================================================================
set -euo pipefail
NICE="${NICE:-0}"
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

source experiments/isaac/cxr/arms.sh  # MEDSIGLIP, WEB, ARMS, COMMON, arm_env, check_clean_env
DO_SUBMIT=0; DO_SMOKE=0; WANT=()
for a in "$@"; do
    case "$a" in
        --submit) DO_SUBMIT=1 ;;
        --smoke) DO_SMOKE=1 ;;
        *) is_arm "$a" || { echo "unknown argument $a" >&2; exit 2; }; WANT+=("$a") ;;
    esac
done
check_clean_env
mkdir -p logs
if [ "$DO_SMOKE" = 1 ]; then
    [ "${#WANT[@]}" -le 1 ] || { echo "FATAL: --smoke runs one arm" >&2; exit 1; }
    arm="${WANT[0]:-proj}"
    cmd=(sbatch --nice="$NICE" --time=2:00:00 --job-name="cxr14-train-smoke-$arm"
         "--export=ALL,CORPUS=cxr14,SMOKE=1,$(arm_env "$arm")" experiments/isaac/git10m/train.sbatch)
    echo "${cmd[*]}"
    [ "$DO_SUBMIT" = 1 ] && "${cmd[@]}"
    exit 0
fi
[ "${#WANT[@]}" -gt 0 ] || WANT=("${ARMS[@]}")
for arm in "${WANT[@]}"; do
    cmd=(sbatch --nice="$NICE" --job-name="cxr14-train-$arm" "--export=ALL,$(arm_export "$arm")" experiments/isaac/git10m/train.sbatch)
    echo "${cmd[*]}"
    [ "$DO_SUBMIT" = 1 ] && "${cmd[@]}"
done
[ "$DO_SUBMIT" = 1 ] || echo "(dry run: add --submit)"
