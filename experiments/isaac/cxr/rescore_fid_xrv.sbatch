#!/bin/bash
# CPU: FID_XRV (TorchXRayVision DenseNet-121 features) for every saved CXR gen-eval dir; no regeneration.
# Success line RESCORE_FID_XRV_OK. See rescore_fid_xrv.py for the gates.
#   GEN_ROOT  gen-eval root (default models/cxr14_gen_eval/n5000_g1.0)   ONLY  comma-separated run dirs
#   SUMMARY   summary json (default <GEN_ROOT>/fid_xrv_summary.json)
# The library is read from scratch (cache/pydeps/torchxrayvision, pip --target --no-deps, v1.5.7) and
# the weight file from cache/torchxrayvision; nothing is installed into the DiTF environment.
#SBATCH --job-name=cxr14-fid-xrv
#SBATCH -A isaac-utk0256
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --qos=short
#SBATCH --partition=short
#SBATCH --time=03:00:00
#SBATCH --output=/lustre/isaac24/scratch/jdosch1/DiT_remote_sensing/logs/%x-%j.out
#SBATCH --error=/lustre/isaac24/scratch/jdosch1/DiT_remote_sensing/logs/%x-%j.out

PROJECT_ROOT="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
cd "$PROJECT_ROOT"
source "$PROJECT_ROOT/experiments/isaac/scratch_env.sh" || exit 1
export PATH="$HOME/.conda/envs/DiTF/bin:$PATH"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"  # ISAAC's submit filter requires this line verbatim
set -euo pipefail
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT"
GEN_ROOT="${GEN_ROOT:-/lustre/isaac24/scratch/jdosch1/DiT_remote_sensing/models/cxr14_gen_eval/n5000_g1.0}"
python3 experiments/isaac/cxr/rescore_fid_xrv.py --gen-root "$GEN_ROOT" --only "${ONLY:-}" \
    --summary "${SUMMARY:-$GEN_ROOT/fid_xrv_summary.json}"
