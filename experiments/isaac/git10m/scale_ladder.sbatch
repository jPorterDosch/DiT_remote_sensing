#!/bin/bash
# ============================================================================
# GPU stage of the scale ladder (experiments/isaac/git10m/scale_ladder.py run): flow-matching loss per
# real tile at fixed t and same-site image-to-image ladders, one arm after the other on ONE GPU
# (each arm is a few minutes of forwards after the model load, so one job, no array).
#
#   mkdir -p logs
#   sbatch experiments/isaac/git10m/scale_ladder.sbatch                            # all five arms
#   SMOKE=1 sbatch --time=0:45:00 experiments/isaac/git10m/scale_ladder.sbatch     # smoke tile set, arms 0 and 2
# Arm index: 0 pretrained, 1 proj-s42, 2 naive-s42 (the "joint" arm), 3 fm-s42, 4 sem-s42 (same order as
# prompt_gen.sbatch). Env: ARMS ("0 1 2 3 4"), PER_ZOOM / LADDERS / IMG (must match the prepared tile set),
# STEPS (28), GUIDANCE (1.0), BATCH (16).
# Needs the tile set first: MODE=prepare sbatch experiments/isaac/git10m/scale_ladder_cpu.sbatch
# Writes $STORE/models/scale_ladder[_smoke]/<tile set>/<arm>/ ; an existing arm directory (finished or
# failed) is never overwritten. Either GPU type: add --partition=campus-gpu,campus-gpu-bigmem
# --gpus-per-task=1 --exclude=clrt1151 (the T4 node) to take the first free V100S or A40.
# Success is SCALE_LADDER_JOB_OK plus one SCALE_LADDER_OK <arm> per arm in the log, not the job state.
# ============================================================================
#SBATCH --job-name=scale-ladder
#SBATCH -A isaac-utk0256
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --qos=campus-gpu
#SBATCH --partition=campus-gpu-bigmem
#SBATCH --time=3:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
_dir="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)}"
while [ "$_dir" != "/" ] && [ ! -e "$_dir/.git" ]; do _dir="$(dirname "$_dir")"; done  # -e: worktrees
PROJECT_ROOT="$_dir"; cd "$PROJECT_ROOT"
source "$PROJECT_ROOT/experiments/isaac/scratch_env.sh" || exit 1
export PATH="$HOME/.conda/envs/DiTF/bin:$PATH"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export WANDB_MODE=disabled
python3 -c "import sys, torch, tyro, transformers; assert sys.version_info[:2] >= (3, 11) and 'DiTF' in sys.prefix, sys.prefix" \
    || { echo "FATAL: bad env: $(command -v python3)" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
set -euo pipefail
RUNS="$STORE/models/git10m"
TAGS=(pretrained proj-s42 naive-s42 fm-s42 sem-s42)
CKPTS=("" "$RUNS/git10m_flux_ca8e6ce7+42+proj-ffcd7963/checkpoints/lora_last_step00020000.pt"
          "$RUNS/git10m_flux_ca8e6ce7+42+naive-11e56b1e/checkpoints/lora_last_step00020000.pt"
          "$RUNS/git10m_flux_ca8e6ce7+42+fm-8c098506/checkpoints/lora_last_step00020000.pt"
          "$RUNS/git10m_flux_ca8e6ce7+42+sem-55ae3c4c/checkpoints/lora_last_step00020000.pt")
IMG="${IMG:-224}"
if [ "${SMOKE:-0}" = 1 ]; then
    PER_ZOOM="${PER_ZOOM:-4}"; LADDERS="${LADDERS:-1}"; KIND=scale_ladder_smoke; ARMS="${ARMS:-0 2}"
else
    PER_ZOOM="${PER_ZOOM:-200}"; LADDERS="${LADDERS:-4}"; KIND=scale_ladder; ARMS="${ARMS:-0 1 2 3 4}"
fi
NAME="z10-18_n${PER_ZOOM}_l${LADDERS}_${IMG}"
TILES="$STORE/git10m/${KIND}_tiles_${NAME}"
RUN_ROOT="$STORE/models/${KIND}/${NAME}"
[ -f "$TILES/manifest.json" ] || { echo "FATAL: $TILES/manifest.json missing (MODE=prepare first)" >&2; exit 1; }
# every arm is validated before the first model load, so a bad index or path costs no GPU time
for i in $ARMS; do
    case "$i" in ''|*[!0-9]*) echo "FATAL: arm index '$i' is not a number" >&2; exit 1 ;; esac
    [ "$i" -lt "${#TAGS[@]}" ] || { echo "FATAL: arm index $i, arms are 0..$(( ${#TAGS[@]} - 1 ))" >&2; exit 1; }
    [ -z "${CKPTS[$i]}" ] || [ -f "${CKPTS[$i]}" ] || { echo "FATAL: ${CKPTS[$i]} missing" >&2; exit 1; }
    [ ! -e "$RUN_ROOT/${TAGS[$i]}" ] \
        || { echo "FATAL: $RUN_ROOT/${TAGS[$i]} exists (a finished or a failed run); move it aside or drop arm $i from ARMS" >&2; exit 1; }
done
mkdir -p "$RUN_ROOT"
for i in $ARMS; do
    TAG="${TAGS[$i]}"; CKPT="${CKPTS[$i]}"
    echo "=== scale-ladder $TAG ckpt=${CKPT:-<pretrained>} tiles=$TILES -> $RUN_ROOT/$TAG $(date -Is)"
    python3 experiments/isaac/git10m/scale_ladder.py run --tag "$TAG" --ckpt "$CKPT" --tiles "$TILES" \
        --out "$RUN_ROOT/$TAG" --steps "${STEPS:-28}" --guidance "${GUIDANCE:-1.0}" --batch "${BATCH:-16}" --seed 0
done
echo "SCALE_LADDER_JOB_OK arms=[$ARMS] $(date -Is)"
