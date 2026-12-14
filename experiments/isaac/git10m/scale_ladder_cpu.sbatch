#!/bin/bash
# ============================================================================
# CPU stages of the scale ladder (experiments/isaac/git10m/scale_ladder.py): does denoising quality on
# real Git-10M Google tiles change with zoom, and does adaptation change that?
#
#   mkdir -p logs
#   MODE=test    sbatch experiments/isaac/git10m/scale_ladder_cpu.sbatch   # tests/test_scale_ladder.py only
#   MODE=prepare sbatch experiments/isaac/git10m/scale_ladder_cpu.sbatch   # tests, then the tile set
#   (GPU)        sbatch experiments/isaac/git10m/scale_ladder.sbatch       # one run per arm
#   MODE=report  sbatch experiments/isaac/git10m/scale_ladder_cpu.sbatch   # tables, curve, ladder grids
# SMOKE=1 on all three: 4 tiles per zoom, 1 held-out ladder, separate *_smoke directories.
# Env: PER_ZOOM (200), LADDERS (4), IMG (224), ARMS (report: which run dirs, default every arm present).
#
# The tile set goes to $STORE/git10m/<name>, the report to results/scale_ladder/<name>; neither is ever
# overwritten (the tool refuses a non-empty output directory). Nothing else is written.
# Success is the tool's own line (SCALE_LADDER_TESTS_OK / SCALE_LADDER_PREP_OK / SCALE_LADDER_REPORT_OK),
# not the job state. Variables travel through the submitting shell's environment.
# ============================================================================
#SBATCH --job-name=scale-ladder-cpu
#SBATCH -A isaac-utk0256
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --qos=short
#SBATCH --partition=short
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

_dir="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)}"
while [ "$_dir" != "/" ] && [ ! -e "$_dir/.git" ]; do _dir="$(dirname "$_dir")"; done  # -e: worktrees
PROJECT_ROOT="$_dir"
cd "$PROJECT_ROOT"
source "$PROJECT_ROOT/experiments/isaac/scratch_env.sh" || exit 1

export PATH="$HOME/.conda/envs/DiTF/bin:$PATH"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}  # ISAAC's submit filter requires this line verbatim
export MPLCONFIGDIR="$STORE/cache/matplotlib"
python3 -c "import sys, numpy, pandas, pyarrow, scipy, torch; assert sys.version_info[:2] >= (3, 11) and 'DiTF' in sys.prefix, sys.prefix" \
    || { echo "FATAL: bad env: $(command -v python3) $(python3 -V 2>&1)" >&2; exit 1; }
set -euo pipefail

MODE="${MODE:?set MODE=test|prepare|report}"
IMG="${IMG:-224}"
if [ "${SMOKE:-0}" = 1 ]; then
    PER_ZOOM="${PER_ZOOM:-4}"; LADDERS="${LADDERS:-1}"; KIND=scale_ladder_smoke
else
    PER_ZOOM="${PER_ZOOM:-200}"; LADDERS="${LADDERS:-4}"; KIND=scale_ladder
fi
NAME="z10-18_n${PER_ZOOM}_l${LADDERS}_${IMG}"
TILES="$STORE/git10m/${KIND}_tiles_${NAME}"
RUN_ROOT="$STORE/models/${KIND}/${NAME}"
REPORT="results/${KIND}/${NAME}"
echo "scale-ladder-cpu MODE=$MODE tiles=$TILES runs=$RUN_ROOT report=$REPORT host=$(hostname) $(date -Is)"

run_tests() {
    python3 -m pytest tests/test_scale_ladder.py -q -p no:cacheprovider
    echo "SCALE_LADDER_TESTS_OK"
}

case "$MODE" in
test)
    run_tests ;;
prepare)
    run_tests  # GATE 1: the helpers the tile set is built with
    [ ! -e "$TILES" ] || { echo "FATAL: $TILES exists; tile sets are never overwritten" >&2; exit 1; }
    python3 experiments/isaac/git10m/scale_ladder.py prepare --per-zoom "$PER_ZOOM" --ladders "$LADDERS" \
        --img-size "$IMG" --out "$TILES" ;;
report)
    [ -f "$TILES/manifest.json" ] || { echo "FATAL: $TILES/manifest.json missing (MODE=prepare first)" >&2; exit 1; }
    [ ! -e "$REPORT" ] || { echo "FATAL: $REPORT exists; reports are never overwritten, move it aside" >&2; exit 1; }
    RUNS=()
    for tag in ${ARMS:-pretrained fm-s42 sem-s42 naive-s42 proj-s42}; do
        if [ -f "$RUN_ROOT/$tag/manifest.json" ]; then RUNS+=("$RUN_ROOT/$tag")
        elif [ -n "${ARMS:-}" ]; then echo "FATAL: requested arm $tag has no finished run under $RUN_ROOT" >&2; exit 1
        else echo "NOTE: arm $tag has no finished run under $RUN_ROOT; left out of the report"; fi
    done
    [ "${#RUNS[@]}" -ge 2 ] || { echo "FATAL: ${#RUNS[@]} finished runs under $RUN_ROOT, a comparison needs 2" >&2; exit 1; }
    mkdir -p "$(dirname "$REPORT")"
    python3 experiments/isaac/git10m/scale_ladder.py report --tiles "$TILES" --runs "${RUNS[@]}" --out "$REPORT" ;;
*)
    echo "FATAL: MODE=$MODE is not test|prepare|report" >&2; exit 1 ;;
esac
