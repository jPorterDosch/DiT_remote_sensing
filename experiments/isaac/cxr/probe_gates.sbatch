#!/bin/bash
# ============================================================================
# Probe-instrument gates of one chest X-ray dataset (design 9.4, eval/cxr_gates.py): label-shuffled
# positive (real features beat shuffled train labels by >= 0.10, the remote-sensing control gate) and
# null (the shuffled-label AUROC interval must contain 0.5),
# through the matrix's own probe (AUROC selection on val, one test evaluation, the dataset's
# bootstrap unit). CPU only. Run once per dataset before any arm on it is quoted.
#
#   sbatch --nice=6000 --export=ALL,DATASET=chestxray14 experiments/isaac/cxr/probe_gates.sbatch
#
# FEATURES (pattern with {split}) defaults to the MedSigLIP @224up caches (real features for the
# null). Success line CXR_GATES_OK <dataset>; the log holds aggregates only.
# ============================================================================
#SBATCH --job-name=cxr-probe-gates
#SBATCH -A isaac-utk0256
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --qos=short
#SBATCH --partition=short
#SBATCH --time=3:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

_dir="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)}"
while [ "$_dir" != "/" ] && [ ! -e "$_dir/.git" ]; do _dir="$(dirname "$_dir")"; done  # -e: worktrees
PROJECT_ROOT="$_dir"
cd "$PROJECT_ROOT"
source "$PROJECT_ROOT/experiments/isaac/scratch_env.sh" || exit 1
export PATH="$HOME/.conda/envs/DiTF/bin:$PATH"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"  # ISAAC's submit filter requires this line verbatim
export OVR_N_JOBS="${OVR_N_JOBS:-$SLURM_CPUS_PER_TASK}"
export JOBLIB_TEMP_FOLDER="$STORE/tmp/joblib"
mkdir -p "$JOBLIB_TEMP_FOLDER"
export WANDB_MODE=disabled
python3 -c "import sys, numpy, sklearn; assert sys.version_info[:2] >= (3, 11) and 'DiTF' in sys.prefix, sys.prefix" \
    || { echo "FATAL: bad env: $(command -v python3) $(python3 -V 2>&1)" >&2; exit 1; }
set -euo pipefail
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT"

DATASET="${DATASET:?set DATASET=chestxray14 | chexpert | vindr_cxr_kaggle}"
[ "$(python3 -m eval.official_tree kind "$DATASET")" = cxr ] || { echo "FATAL: $DATASET is not a chest X-ray dataset" >&2; exit 1; }
D=/lustre/isaac24/scratch/jdosch1/DiT_remote_sensing/datasets/cxr
DEFAULT_FEATURES="$D/eval_feats/medsiglip448-9cea28a1a119_224up_${DATASET}_{split}.npz"  # not inside ${..:-..}: {split}'s brace would close it
FEATURES="${FEATURES:-$DEFAULT_FEATURES}"
python3 -m eval.cxr_gates --dataset "$DATASET" --features "$FEATURES" --view "${VIEW:-mp}"
