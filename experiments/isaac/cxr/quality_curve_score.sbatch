#!/bin/bash
# ============================================================================
# CPU half of experiments/isaac/cxr/quality_curve.sbatch (submitted by it, not by hand): eval.cxr_curve over
# the per-step train / val caches listed in $BASE/caches.txt. Env: BASE, TS, DATASET. Success line
# CXR_CURVE_OK <json>.
# ============================================================================
#SBATCH -A isaac-utk0256
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --qos=campus
#SBATCH --partition=campus
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

_dir="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)}"
while [ "$_dir" != "/" ] && [ ! -e "$_dir/.git" ]; do _dir="$(dirname "$_dir")"; done  # -e: worktrees
PROJECT_ROOT="$_dir"
cd "$PROJECT_ROOT"
source "$PROJECT_ROOT/experiments/isaac/scratch_env.sh" || exit 1
export PATH="$HOME/.conda/envs/DiTF/bin:$PATH"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"  # ISAAC's submit filter requires this line verbatim
export OVR_N_JOBS="${OVR_N_JOBS:-$SLURM_CPUS_PER_TASK}"  # one-vs-rest workers (results identical, protocols)
export JOBLIB_TEMP_FOLDER="$STORE/tmp/joblib"
mkdir -p "$JOBLIB_TEMP_FOLDER"
export WANDB_MODE=disabled
python3 -c "import sys, numpy, sklearn; assert sys.version_info[:2] >= (3, 11) and 'DiTF' in sys.prefix, sys.prefix" \
    || { echo "FATAL: bad env: $(command -v python3) $(python3 -V 2>&1)" >&2; exit 1; }
set -euo pipefail
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT"
: "${BASE:?}" "${TS:?}" "${DATASET:?}"
mapfile -t CACHES < "$BASE/caches.txt"
[ "${#CACHES[@]}" -ge 2 ] || { echo "FATAL: $BASE/caches.txt lists ${#CACHES[@]} steps" >&2; exit 1; }
MINPOS_ARGS=()  # AUROC_SELECT_MIN_POS: unset = protocol value 10 (eval.protocols); smokes may set less
[ -n "${AUROC_SELECT_MIN_POS:-}" ] && MINPOS_ARGS=(--auroc-select-min-pos "$AUROC_SELECT_MIN_POS")
python3 -m eval.cxr_curve --dataset "$DATASET" --out "$BASE/curve_t${TS}.json" "${MINPOS_ARGS[@]}" "${CACHES[@]}"
