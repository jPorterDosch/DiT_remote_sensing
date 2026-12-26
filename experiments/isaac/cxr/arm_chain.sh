#!/bin/bash
# ============================================================================
# One chest X-ray arm end to end, as chained Slurm jobs (the chest X-ray counterpart of
# experiments/isaac/git10m/arm_full.sh, which is Git-10M only):
#
#   1. train         git10m/train.sbatch CORPUS=cxr14 with the arm's exports (arms.sh defines them), on
#                    TRAIN_PART (default: one A40, 1-day segments -- ai-tenn is days deep)
#   1b. link         a small CPU job after each segment (cxr/arm_link.sbatch): a segment that ends at the
#                    wall clock is resumed from its last ckpt.pt (up to MAX_SEGMENTS, default 4); a finished
#                    one goes on to
#   2. dispatch      (run by the link) reads the run dir from the training log's CXR14_TRAIN_OK line and the
#                    one lora_last checkpoint in it, then submits
#   3a. curve        cxr/quality_curve.sbatch RUN_DIR=<run>               (A40)
#   3b. extraction   git10m/extract_ckpt.sbatch CKPT=<lora_last> EXTRACT_DATASETS="chestxray14 chexpert
#                    vindr_cxr_kaggle" BLOCKS=<BLOCKS> --array=0-2         (H100)
#   3c. generation   git10m/gen_eval.sbatch CORPUS=cxr14 CKPT=<lora_last> N=5000   (A40)
#
# The block sweep (sweep/probe_multiblock + select_multiblock) and the matrix rows need the arm's run
# name in eval/matrix_specs/phase13_cxr.json first; the dispatcher prints the exact values to fill.
# Every job runs at --nice=$NICE (default 0; NICE=6000 queues the chain behind the user's own jobs, but also
# behind every other user: priority floor). Dry run by default.
#
#   bash experiments/isaac/cxr/arm_chain.sh <arm> [--submit]     arm: fm | sem | proj | semt-lo | semt-hi | web
#                                    or a cell of the proj weight x centring grid: proj-w5 | proj-w20 | proj-ctr |
#                                    proj-w20-ctr (weight 5 / 20, centred MedSigLIP targets; arms.sh)
#   BLOCKS  hyphen list for the arm's extraction (default: the remote-sensing 14-block list, the full sweep)
#
# The chain record (job ids, run dir) is written to logs/cxr14-chain-<arm>-<train job>.txt by the dispatcher.
# ============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
ROOT="$(pwd)"

ARM_NAME="${1:?usage: arm_chain.sh <fm|sem|proj|semt-lo|semt-hi|web> [--submit]}"
SUBMIT=0
[ "${2:-}" = "--submit" ] && SUBMIT=1
BLOCKS="${BLOCKS:-4-8-12-18-19-24-28-33-38-43-48-54-55-56}"
# A40 segments by default (the smokes measured 38.4 GB peak, ~2.9 s per batch-2 x accum-2 step); the web arm's
# 7B teacher does not fit an A40 (~49 GB at batch 2 on an H100): it gets an H100 segment.
TRAIN_PART="${TRAIN_PART:--p campus-gpu-bigmem -q campus-gpu --gpus-per-task=a40:1 -t 24:00:00}"
[ "$ARM_NAME" = web ] && TRAIN_PART="${WEB_TRAIN_PART:--p ai-tenn -q ai-tenn -t 2-00:00:00}"
MAX_SEGMENTS="${MAX_SEGMENTS:-4}"
NICE="${NICE:-0}"
[[ "$BLOCKS" =~ ^[0-9]+(-[0-9]+)+$ ]] || { echo "FATAL: BLOCKS=$BLOCKS is not a hyphen list of >= 2 blocks" >&2; exit 2; }
case "-$BLOCKS-" in *-28-*) ;; *) echo "FATAL: BLOCKS must include 28 (the probe's pinned block)" >&2; exit 2 ;; esac

source experiments/isaac/cxr/arms.sh  # the arm definitions submit_arms.sh uses
is_arm "$ARM_NAME" || { echo "FATAL: unknown arm $ARM_NAME (arms.sh: ${ARMS[*]} ${GRID_ARMS[*]})" >&2; exit 2; }
check_clean_env
EXPORT_ARG="--export=ALL,$(arm_export "$ARM_NAME")"
echo "train:    sbatch --nice=$NICE $TRAIN_PART --job-name=cxr14-train-$ARM_NAME $EXPORT_ARG experiments/isaac/git10m/train.sbatch"
echo "link:     after each segment: resume from ckpt.pt (max $MAX_SEGMENTS segments) or, when finished, dispatch"
echo "dispatch: curve + extraction (BLOCKS=$BLOCKS, 3 datasets) + generation"
[ "$SUBMIT" = 1 ] || { echo "(dry run: add --submit)"; exit 0; }

mkdir -p logs
EXPORT_FILE="logs/cxr14-chain-${ARM_NAME}-export.txt"
printf '%s' "$EXPORT_ARG" > "$EXPORT_FILE"
# shellcheck disable=SC2206  # TRAIN_PART is a flag list
PART=($TRAIN_PART)
TRAIN_JOB="$(sbatch --parsable --nice="$NICE" "${PART[@]}" --job-name="cxr14-train-$ARM_NAME" "$EXPORT_ARG" experiments/isaac/git10m/train.sbatch)"
TRAIN_JOB="${TRAIN_JOB%%;*}"
echo "submitted training segment 1: $TRAIN_JOB ($TRAIN_PART)"
LINK_JOB="$(sbatch --parsable --nice="$NICE" --dependency="afterany:$TRAIN_JOB" -p short -q short -t 3:00:00 \
    -c 1 --mem=2G -J "cxr14-link-$ARM_NAME" -o "logs/%x-%j.out" \
    --export=ALL,NICE="$NICE",ARM_NAME="$ARM_NAME",SEG_JOB="$TRAIN_JOB",SEGMENT=1,MAX_SEGMENTS="$MAX_SEGMENTS",EXPORT_FILE="$EXPORT_FILE",TRAIN_PART="$TRAIN_PART",BLOCKS="$BLOCKS",ROOT="$ROOT" \
    experiments/isaac/cxr/arm_link.sbatch)"
echo "submitted link ${LINK_JOB%%;*} (resumes or dispatches when $TRAIN_JOB ends)"
