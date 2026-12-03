#!/bin/bash
# ============================================================================
# The link between training segments of one chest X-ray arm (experiments/isaac/cxr/arm_chain.sh submits it
# with --dependency=afterany on a training segment; not meant to be submitted by hand).
#
# A40 jobs end at the campus-gpu wall clock (1 day) and one arm needs ~32-40 A40-hours (estimate from the
# smokes), so training runs in segments. After each segment this job reads its state and log:
#   CXR14_TRAIN_OK in the log  -> training finished: run the dispatcher (curve, extraction, generation)
#   TIMEOUT with a [ckpt] line -> submit the next segment with RESUME=<that ckpt.pt> and the next link
#   anything else              -> FATAL: a real failure, the chain stops (nothing is resubmitted blindly)
# Every resumed segment trains with the arm's identical exports; run.py checks the resume identity
# (tasks/align.resume_identity) against the checkpoint, so a changed setting refuses instead of mixing.
# Env (from arm_chain.sh): ARM_NAME, SEG_JOB, SEGMENT (1-based), MAX_SEGMENTS, EXPORT_FILE (the arm's
# --export=... argument, in a file: it holds commas, which sbatch --export would split), TRAIN_PART, BLOCKS,
# ROOT. Record: logs/cxr14-chain-<arm>-segments.txt.
# ============================================================================
#SBATCH -A isaac-utk0256
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=3:00:00

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}  # ISAAC's submit filter requires this line verbatim
set -euo pipefail
cd "${ROOT:?}"
: "${ARM_NAME:?}" "${SEG_JOB:?}" "${SEGMENT:?}" "${MAX_SEGMENTS:?}" "${EXPORT_FILE:?}" "${TRAIN_PART:?}" "${BLOCKS:?}"
EXPORT_ARG="$(cat "$EXPORT_FILE")"
[[ "$EXPORT_ARG" == --export=ALL,* ]] || { echo "FATAL: $EXPORT_FILE does not hold an --export=ALL,... argument" >&2; exit 1; }
# the dispatcher and the next segment must not inherit this 1-CPU job's SLURM_* (see arm_dispatch.sbatch)
while read -r v; do unset "$v"; done < <(compgen -e | grep '^SLURM_')

REC="logs/cxr14-chain-${ARM_NAME}-segments.txt"
LOG="logs/cxr14-train-${ARM_NAME}-${SEG_JOB}.out"
STATE="$(sacct -j "$SEG_JOB" -X -n -o State | head -1 | tr -d ' ')"
echo "arm $ARM_NAME segment $SEGMENT job $SEG_JOB state $STATE log $LOG" | tee -a "$REC"
[ -f "$LOG" ] || { echo "FATAL: training log $LOG missing" | tee -a "$REC" >&2; exit 1; }

if grep -q '^CXR14_TRAIN_OK ' "$LOG"; then
    echo "segment $SEGMENT finished training: dispatching follow-up stages" | tee -a "$REC"
    export ARM_NAME TRAIN_JOB="$SEG_JOB" BLOCKS ROOT
    exec bash experiments/isaac/cxr/arm_dispatch.sbatch
fi

case "$STATE" in TIMEOUT*) ;; *)
    echo "FATAL: segment $SEGMENT ended $STATE without CXR14_TRAIN_OK: a real failure, chain stopped ($LOG)" | tee -a "$REC" >&2
    exit 1 ;;
esac
[ "$SEGMENT" -lt "$MAX_SEGMENTS" ] || { echo "FATAL: $MAX_SEGMENTS segments used without finishing" | tee -a "$REC" >&2; exit 1; }
CKPT="$(grep -E '^\[ckpt\] step [0-9]+ -> .*/ckpt\.pt$' "$LOG" | tail -1 | sed 's/.* -> //' || true)"  # none -> FATAL below
[ -n "$CKPT" ] && [ -f "$CKPT" ] || { echo "FATAL: segment $SEGMENT timed out before its first checkpoint ($LOG)" | tee -a "$REC" >&2; exit 1; }
STEP="$(grep -E '^\[ckpt\] step [0-9]+ -> ' "$LOG" | tail -1 | sed -E 's/^\[ckpt\] step ([0-9]+) .*/\1/' || true)"
echo "segment $SEGMENT timed out at checkpoint step $STEP: resuming from $CKPT" | tee -a "$REC"

# shellcheck disable=SC2206  # TRAIN_PART is a flag list
PART=($TRAIN_PART)
NEXT="$(sbatch --parsable --nice=6000 "${PART[@]}" --job-name="cxr14-train-$ARM_NAME" \
    "$EXPORT_ARG,RESUME=$CKPT" experiments/isaac/git10m/train.sbatch)"
NEXT="${NEXT%%;*}"
LINK="$(sbatch --parsable --nice=6000 --dependency="afterany:$NEXT" -p short -q short -t 3:00:00 -c 1 --mem=2G \
    -J "cxr14-link-$ARM_NAME" -o "logs/%x-%j.out" \
    --export=ALL,ARM_NAME="$ARM_NAME",MAX_SEGMENTS="$MAX_SEGMENTS",TRAIN_PART="$TRAIN_PART",BLOCKS="$BLOCKS",ROOT="$ROOT",SEG_JOB="$NEXT",SEGMENT="$((SEGMENT + 1))",EXPORT_FILE="$EXPORT_FILE" \
    experiments/isaac/cxr/arm_link.sbatch)"
echo "segment $((SEGMENT + 1)): training $NEXT, link ${LINK%%;*}" | tee -a "$REC"
echo "CXR14_LINK_OK $ARM_NAME"
