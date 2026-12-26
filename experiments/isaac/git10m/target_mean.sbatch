#!/bin/bash
# CPU: frozen mean teacher token for centred alignment targets (target_mean.py). Success line TARGET_MEAN_OK.
#   CORPUS cxr14|git10m   TARGET <align.target spec>   MODE pos|global   N training views (default 4000)   OUT npz
#   HFLIP=1  the corpus trains with a random horizontal flip (Git-10M): N / 2 images, each with its mirror
#SBATCH --job-name=target-mean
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
cd "$PROJECT_ROOT"  # DINOv3 weights resolve relative to the repo root (ditf_models/)
source "$PROJECT_ROOT/experiments/isaac/scratch_env.sh" || exit 1
export PATH="$HOME/.conda/envs/DiTF/bin:$PATH"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"  # ISAAC's submit filter requires this line verbatim
export HF_HUB_CACHE=/lustre/isaac24/scratch/jdosch1/hf_cache/hub  # where the training jobs find the MedSigLIP snapshot
export HF_HUB_OFFLINE=1
export WANDB_MODE=disabled
set -euo pipefail
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT"
# Identity: off = unchanged (no key); on = keyed by the file's content.
python3 -c "
import numpy as np, tempfile, os
from config_types import AlignConfig
assert 'target_center' not in AlignConfig().identity()
f = os.path.join(tempfile.mkdtemp(), 'm.npz'); np.savez(f, mean=np.zeros(4, np.float32), target='x')
a = AlignConfig(target_center=f).identity()['target_center']; np.savez(f, mean=np.ones(4, np.float32), target='x')
assert a != AlignConfig(target_center=f).identity()['target_center'] and len(a) == 64
print('TARGET_CENTER_IDENTITY_OK')"
python3 experiments/isaac/git10m/target_mean.py --corpus "${CORPUS:?}" --target "${TARGET:?}" --mode "${MODE:-pos}" \
    --n "${N:-4000}" --out "${OUT:?}" --float32 ${HFLIP:+--hflip}
