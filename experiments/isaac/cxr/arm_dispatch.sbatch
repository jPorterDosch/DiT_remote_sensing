#!/bin/bash
# ============================================================================
# Second link of experiments/isaac/cxr/arm_chain.sh (submitted by it with --dependency=afterok on the
# training job; not meant to be submitted by hand). Reads the finished run from the training log, checks
# it, and submits the arm's three follow-up stages at --nice=$NICE (default 0):
#   curve       cxr/quality_curve.sbatch RUN_DIR=<run>
#   extraction  git10m/extract_ckpt.sbatch --array=0-2 (chestxray14, chexpert, vindr_cxr_kaggle), BLOCKS
#   generation  git10m/gen_eval.sbatch CORPUS=cxr14 N=5000
# Env (from arm_chain.sh): ARM_NAME, TRAIN_JOB, BLOCKS, ROOT. Success line CXR14_CHAIN_OK; the record of
# job ids and the run dir is logs/cxr14-chain-<arm>-<train job>.txt.
# SMOKE=1 (testing the chain on a finished training smoke): any lora_last step, and the three stages in
# their own SMOKE modes (curve: 400 + 400 images; extraction: 20 images, ensemble 2; generation: N = 32).
# ============================================================================
#SBATCH -A isaac-utk0256
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=3:00:00

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}  # ISAAC's submit filter requires this line verbatim
set -euo pipefail
cd "${ROOT:?}"
: "${ARM_NAME:?}" "${TRAIN_JOB:?}" "${BLOCKS:?}"
NICE="${NICE:-0}"
# --export=ALL would hand this 1-CPU job's SLURM_* (SLURM_CPUS_PER_TASK=1 -> OMP_NUM_THREADS=1, job name,
# array ids) to the children: clear them so each child sees only its own allocation's.
while read -r v; do unset "$v"; done < <(compgen -e | grep '^SLURM_')
SMOKE_ENV=""; N=5000
if [ "${SMOKE:-0}" = 1 ]; then SMOKE_ENV=",SMOKE=1"; N=32; fi
unset SMOKE

LOG="logs/cxr14-train-${ARM_NAME}-${TRAIN_JOB}.out"
[ -f "$LOG" ] || { echo "FATAL: training log $LOG missing" >&2; exit 1; }
RUN_DIR="$(grep -E '^CXR14_TRAIN_OK ' "$LOG" | tail -1 | cut -d' ' -f2)"
[ -n "$RUN_DIR" ] && [ -f "$RUN_DIR/meta.json" ] || { echo "FATAL: no CXR14_TRAIN_OK run dir with meta.json in $LOG" >&2; exit 1; }
grep -q 'teacher check: .*PASS' "$LOG" || { echo "FATAL: no teacher-check PASS in $LOG" >&2; exit 1; }
CKPTS=("$RUN_DIR"/checkpoints/lora_last_step*.pt)
[ "${#CKPTS[@]}" = 1 ] && [ -f "${CKPTS[0]}" ] || { echo "FATAL: expected one lora_last checkpoint in $RUN_DIR, got ${#CKPTS[@]}" >&2; exit 1; }
CKPT="${CKPTS[0]}"
[ -n "$SMOKE_ENV" ] || [[ "$CKPT" == *_step00020000.pt ]] \
    || { echo "FATAL: $CKPT is not the step-20,000 checkpoint (design 8.2)" >&2; exit 1; }
echo "arm $ARM_NAME: run $RUN_DIR, checkpoint $CKPT"

# campus-gpu allows 6 submitted jobs per user (sacctmgr QOS MaxSubmitJobsPerUser): six arms finishing close
# together would be refused there. A refused submission is retried every 5 min until ONE deadline shared by
# all three submissions (2 h 40 min after start, inside this job's 3 h), then the job fails loudly. Every
# submitted job is appended to the record the moment it is submitted, so a failure still says what went out.
DEADLINE=$(( $(date +%s) + 160 * 60 ))
REC="logs/cxr14-chain-${ARM_NAME}-${TRAIN_JOB}.txt"
{
    echo "arm=$ARM_NAME train_job=$TRAIN_JOB run_dir=$RUN_DIR"
    echo "checkpoint=$CKPT blocks=$BLOCKS"
} > "$REC"
submit() {
    # the job id comes from stdout only: sbatch also prints notices on stderr (the OpenMP hint) even
    # when the submission succeeds, so a merged stream would look like a failure -- and a retry would
    # submit the job twice
    local out err rc i=0
    err="$(mktemp)"
    while [ "$(date +%s)" -lt "$DEADLINE" ]; do
        i=$((i + 1))
        rc=0; out="$(sbatch --parsable "$@" 2>"$err")" || rc=$?
        if [ "$rc" = 0 ] && [[ "$out" =~ ^[0-9]+ ]]; then rm -f "$err"; echo "${out%%;*}"; return 0; fi
        if grep -q 'QOSMaxSubmitJobPerUserLimit\|job submit limit' "$err"; then
            echo "submit refused (QOS limit), attempt $i, retry in 5 min (deadline $(date -d @"$DEADLINE" +%T))" >&2; sleep 300
        else
            echo "FATAL: sbatch failed (rc $rc): $(cat "$err") $out" >&2; rm -f "$err"; return 1
        fi
    done
    rm -f "$err"; echo "FATAL: still over the QOS submit limit at the deadline; see $REC for what was submitted" >&2; return 1
}

CURVE="$(submit --nice="$NICE" --job-name="cxr14-curve-$ARM_NAME" \
    --export=ALL,NICE="$NICE",RUN_DIR="$RUN_DIR"$SMOKE_ENV experiments/isaac/cxr/quality_curve.sbatch)"
echo "curve_job=$CURVE" | tee -a "$REC"
# 2 days: ChestX-ray14's 43,596 images x 14 blocks x 9 t x ensemble 8 take ~37 h on an H100 (measured
# 2026-12-08: train 13.5 h, val 2 h, test ~22 h at 3.05 s/image); extract_ckpt.sbatch's own default is 30 h
EXTRACT="$(submit --nice="$NICE" -t 2-00:00:00 --job-name="cxr14-eval-$ARM_NAME" --array=0-2 \
    --export=ALL,CKPT="$CKPT",EXTRACT_DATASETS="chestxray14 chexpert vindr_cxr_kaggle",BLOCKS="$BLOCKS"$SMOKE_ENV \
    experiments/isaac/git10m/extract_ckpt.sbatch)"
echo "extract_array=$EXTRACT" | tee -a "$REC"
GEN="$(submit --nice="$NICE" --job-name="cxr14-gen-eval-$ARM_NAME" \
    --export=ALL,CORPUS=cxr14,CKPT="$CKPT",N="$N" experiments/isaac/git10m/gen_eval.sbatch)"
echo "gen_eval_job=$GEN" | tee -a "$REC"
echo "fill eval/matrix_specs/phase13_cxr.json: <RUN_${ARM_NAME}> = $(basename "$RUN_DIR")" | tee -a "$REC"
echo "CXR14_CHAIN_OK $ARM_NAME"
