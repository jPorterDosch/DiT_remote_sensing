#!/bin/bash
# ============================================================================
# One chest X-ray arm end to end, as chained Slurm jobs (the chest X-ray counterpart of
# experiments/isaac/git10m/arm_full.sh, which is Git-10M only):
#
#   1. train         git10m/train.sbatch CORPUS=cxr14 with the arm's exports (submit_arms.sh defines them)
#   2. dispatch      a small CPU job, --dependency=afterok on 1: reads the run dir from the training log's
#                    CXR14_TRAIN_OK line and the one lora_last checkpoint in it, then submits
#   3a. curve        cxr/quality_curve.sbatch RUN_DIR=<run>               (A40)
#   3b. extraction   git10m/extract_ckpt.sbatch CKPT=<lora_last> EXTRACT_DATASETS="chestxray14 chexpert
#                    vindr_cxr_kaggle" BLOCKS=<BLOCKS> --array=0-2         (H100)
#   3c. generation   git10m/gen_eval.sbatch CORPUS=cxr14 CKPT=<lora_last> N=5000   (A40)
#
# The block sweep (sweep/probe_multiblock + select_multiblock) and the matrix rows need the arm's run
# name in eval/matrix_specs/phase13_cxr.json first; the dispatcher prints the exact values to fill.
# Every job runs at --nice=6000 (behind the user's own jobs). Dry run by default.
#
#   bash experiments/isaac/cxr/arm_chain.sh <arm> [--submit]     arm: fm | sem | proj | semt-lo | semt-hi | web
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
case "$ARM_NAME" in fm|sem|proj|semt-lo|semt-hi|web) ;; *) echo "FATAL: unknown arm $ARM_NAME" >&2; exit 2 ;; esac
BLOCKS="${BLOCKS:-4-8-12-18-19-24-28-33-38-43-48-54-55-56}"
[[ "$BLOCKS" =~ ^[0-9]+(-[0-9]+)+$ ]] || { echo "FATAL: BLOCKS=$BLOCKS is not a hyphen list of >= 2 blocks" >&2; exit 2; }
case "-$BLOCKS-" in *-28-*) ;; *) echo "FATAL: BLOCKS must include 28 (the probe's pinned block)" >&2; exit 2 ;; esac

source experiments/isaac/cxr/arms.sh  # the arm definitions submit_arms.sh uses
check_clean_env
EXPORT_ARG="--export=ALL,$COMMON,$(arm_env "$ARM_NAME")"
echo "train:    sbatch --nice=6000 --job-name=cxr14-train-$ARM_NAME $EXPORT_ARG experiments/isaac/git10m/train.sbatch"
echo "dispatch: (after training succeeds) curve + extraction (BLOCKS=$BLOCKS, 3 datasets) + generation"
[ "$SUBMIT" = 1 ] || { echo "(dry run: add --submit)"; exit 0; }

mkdir -p logs
TRAIN_JOB="$(sbatch --parsable --nice=6000 --job-name="cxr14-train-$ARM_NAME" "$EXPORT_ARG" experiments/isaac/git10m/train.sbatch)"
echo "submitted training $TRAIN_JOB"

DISPATCH_JOB="$(sbatch --parsable --nice=6000 --dependency="afterok:$TRAIN_JOB" -p short -q short -t 3:00:00 \
    -c 1 --mem=2G -J "cxr14-chain-$ARM_NAME" -o "logs/%x-%j.out" \
    --export=ALL,ARM_NAME="$ARM_NAME",TRAIN_JOB="$TRAIN_JOB",BLOCKS="$BLOCKS",ROOT="$ROOT" \
    experiments/isaac/cxr/arm_dispatch.sbatch)"
echo "submitted dispatcher $DISPATCH_JOB (runs when $TRAIN_JOB succeeds)"
