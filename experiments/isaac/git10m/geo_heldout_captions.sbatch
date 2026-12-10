#!/bin/bash
# Captioned copy of the geographically held-out reference (geo_heldout_captions.py), CPU only:
#   mkdir -p logs && sbatch experiments/isaac/git10m/geo_heldout_captions.sbatch
# Runs the builder's tests on the working tree first; a failing test stops the job before anything is
# written. Env: REF (source reference), OUT (default $STORE/git10m/fid_ref_geoheldout_n5000_captions),
# TEST=0 skips the tests. Success is the line GEO_HELDOUT_CAPTIONS_JOB_OK in the log, not the job state.
# The prompted runs then read it:
#   REF=$STORE/git10m/fid_ref_geoheldout_n5000_captions N=5000 IMG=224 GUIDANCE=1.0 \
#     OUT_ROOT=$STORE/models/prompt_gen_geoheldout sbatch --array=0-4 --mem=96G experiments/isaac/git10m/prompt_gen.sbatch
#SBATCH --job-name=geo-heldout-captions
#SBATCH -A isaac-utk0256
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --qos=short
#SBATCH --partition=short
#SBATCH --time=0:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
_dir="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)}"
while [ "$_dir" != "/" ] && [ ! -e "$_dir/.git" ]; do _dir="$(dirname "$_dir")"; done  # -e: worktrees
PROJECT_ROOT="$_dir"; cd "$PROJECT_ROOT"
source "$PROJECT_ROOT/experiments/isaac/scratch_env.sh" || exit 1
export PATH="$HOME/.conda/envs/DiTF/bin:$PATH"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
python3 -c "import sys, numpy, pandas, pyarrow, torch, pytest; assert sys.version_info[:2] >= (3, 11) and 'DiTF' in sys.prefix, sys.prefix" \
    || { echo "FATAL: bad env: $(command -v python3)" >&2; exit 1; }
set -euo pipefail
REF="${REF:-$STORE/git10m/fid_ref_geoheldout_n5000}"
OUT="${OUT:-$STORE/git10m/fid_ref_geoheldout_n5000_captions}"
[ -f "$REF/manifest.json" ] && [ -f "$REF/rows.csv" ] || { echo "FATAL: $REF is not a geo_heldout_ref.py reference" >&2; exit 1; }
echo "=== geo-heldout-captions ref=$REF out=$OUT test=${TEST:-1} host=$(hostname) $(date -Is)"
if [ "${TEST:-1}" = 1 ]; then
  python3 -m pytest tests/test_geo_heldout_captions.py tests/test_prompt_gen.py -q -p no:cacheprovider
fi
python3 experiments/isaac/git10m/geo_heldout_captions.py --ref "$REF" --out "$OUT"
echo "GEO_HELDOUT_CAPTIONS_JOB_OK test=${TEST:-1} out=$OUT $(date -Is)"
