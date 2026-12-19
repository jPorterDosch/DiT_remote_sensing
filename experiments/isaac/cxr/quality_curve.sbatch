#!/bin/bash
# ============================================================================
# Checkpoint quality curve of ONE chest X-ray training run (design 8.2): the pretrained model
# (step 0), every lora_snap_step*.pt snapshot and the final lora_last checkpoint, each extracted on
# two pinned image sets of the ChestX-ray14 probe tree -- a seeded TRAIN_N-image subset of the train
# split and the whole val split (2,000 images of validation-bucket patients) -- at the nine training
# timesteps, ensemble 1, block 28; then eval.cxr_curve (CPU, quality_curve_score.sbatch, submitted at the
# end of this job): fit on the train subset per C
# of the matrix grid, choose C on one patient half of val, read mean per-label AUROC on the other half,
# one curve per view (each timestep and the nine-timestep concat; none is picked). No test image.
# A monitor, never a result row; the reported checkpoint stays step 20,000 unless the user decides.
#
#   RUN_DIR  models/cxr14/<run> (required; finished: meta.json present)
#   TS       hyphen list of timesteps, default the training / probe grid 100-180-...-740-900 (the user,
#            2026-11-30: keep the timestep sweep rather than one pinned t; design 8.2 had one t)
#   TRAIN_N  train-subset size (2000; the same seeded subset at every step, subset-seed 42)
#   SMOKE=1  first and last checkpoint only, 400 train / 400 val images, its own output dir (never quoted)
#
#   sbatch --nice=6000 --export=ALL,RUN_DIR=models/cxr14/<run> experiments/isaac/cxr/quality_curve.sbatch
#
# Output (the mode-700 CXR store, eval/official_tree.py): <store>/feats/cxr14_curve/<run>/step<NNNNNNNN>/
# and <store>/feats/cxr14_curve/<run>/curve_t<TS>.json. Success line CXR_CURVE_OK. Resume-safe: a step
# whose cache exists is skipped. Cost (estimate, from the remote-sensing rate of ~1,000 images per
# H100-hour at 9 t x ensemble 8): 9 t x ensemble 1 is ~8x cheaper per image, so ~0.25 H100-hour per
# step per 2,000 images, and train + val = 4,000 images per step: ~6 H100-hours (measured on an A40: 9 steps
# in ~11 h, so the 24 h limit; a timeout resumes from the cached steps) for the
# 12 steps of a 20,000-step run.
# ============================================================================
#SBATCH --job-name=cxr14-curve
#SBATCH -A isaac-utk0256
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --qos=campus-gpu
#SBATCH --partition=campus-gpu-bigmem
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

_dir="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)}"
while [ "$_dir" != "/" ] && [ ! -e "$_dir/.git" ]; do _dir="$(dirname "$_dir")"; done  # -e: worktrees
PROJECT_ROOT="$_dir"
cd "$PROJECT_ROOT"
source "$PROJECT_ROOT/experiments/isaac/scratch_env.sh" || exit 1
source "$PROJECT_ROOT/experiments/_common.sh" || { echo "FATAL: _common.sh" >&2; exit 1; }
setup_environment
export PATH="$HOME/.conda/envs/DiTF/bin:$PATH"
python3 -c "import sys, numpy, torch, tyro; assert sys.version_info[:2] >= (3, 11) and 'DiTF' in sys.prefix, sys.prefix" \
    || { echo "FATAL: bad env: $(command -v python3) $(python3 -V 2>&1)" >&2; exit 1; }
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
set -euo pipefail
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT"

RUN_DIR="${RUN_DIR:?set RUN_DIR=models/cxr14/<run>}"
TS="${TS:-100-180-260-340-420-500-580-740-900}"
[[ "$TS" =~ ^[0-9]+(-[0-9]+)*$ ]] || { echo "FATAL: TS=$TS is not a hyphen list of timesteps" >&2; exit 1; }
read -r -a T_LIST <<<"${TS//-/ }"
[ -f "$RUN_DIR/meta.json" ] || { echo "FATAL: $RUN_DIR/meta.json missing -- the run did not finish" >&2; exit 1; }
DATASET=chestxray14
read -r ARM LORA_RANK LORA_ALPHA CORPUS < <(python3 -c "
import json, sys
m = json.load(open(sys.argv[1]))
c = m['cfg']
print(c['align']['arm'], int(c['lora_rank']), float(c['lora_alpha']), c['dataset']['name'])" "$RUN_DIR/meta.json")
[ "$CORPUS" = cxr14 ] || { echo "FATAL: $RUN_DIR trained on $CORPUS, not cxr14" >&2; exit 1; }
RUN="$(basename "$RUN_DIR")"
TRAIN_N="${TRAIN_N:-2000}"; VAL_SUB=(); TAG=""
if [ "${SMOKE:-0}" = 1 ]; then TRAIN_N=400; VAL_SUB=(--subset-size 400); TAG="_smoke"; fi
# the request is in the directory name (t grid, train-subset size): a changed TS / TRAIN_N never reuses caches
BASE="$(python3 -m eval.official_tree out "$DATASET" "models/cxr14_curve$TAG/$RUN/t${TS}_n${TRAIN_N}")"
python3 -I experiments/isaac/cxr/quota_guard.py --min-free-gb 50
DATA="$(python3 -c "from eval.features import official_spec; print(official_spec('chestxray14')['root'])")"
python3 -m eval.official_tree verify "$DATASET" "$DATA"  # the tree == its manifest

# step -> checkpoint ("" = the pretrained model)
declare -A CK=([0]="")
for f in "$RUN_DIR"/checkpoints/lora_snap_step*.pt "$RUN_DIR"/checkpoints/lora_last_step*.pt; do
    [ -f "$f" ] || continue
    s="$(basename "$f" .pt)"; s="${s##*step}"; CK[$((10#$s))]="$f"
done
STEPS=($(printf '%s\n' "${!CK[@]}" | sort -n))
[ "${#STEPS[@]}" -ge 2 ] || { echo "FATAL: no snapshots under $RUN_DIR/checkpoints" >&2; exit 1; }
if [ "${SMOKE:-0}" = 1 ]; then STEPS=("${STEPS[0]}" "${STEPS[-1]}"); fi
echo "=== curve $RUN arm=$ARM t=${T_LIST[*]} steps=${STEPS[*]} -> $BASE $(date -Is)"

# extract_split <step> <split> <seed> <subset args...>: one cached split of one step (resume-safe)
extract_split() {
    local s="$1" split="$2" seed="$3"; shift 3
    local out="$BASE/step$(printf %08d "$s")/$split" hit
    hit="$(ls "$out"/*/multistep_"$split"_feats_oneshot_g1.0*.npz 2>/dev/null | head -1 || true)"
    # reuse only a COMPLETE cache (run.py writes _meta.json after the npz; a killed write leaves none) made
    # from THIS step's weights: the checkpoint's sha1 (pretrained: no adapter), timesteps, ensemble and size
    # recorded in the meta must equal this request -- a retrained arm with the same run name never reuses
    # the old run's features (as extract_ckpt.sbatch's reuse check)
    if [ -n "$hit" ] && [ -f "${hit%.npz}_meta.json" ]; then
        local want_sha=""; [ -n "${CK[$s]}" ] && want_sha="$(sha1sum "${CK[$s]}" | cut -d' ' -f1)"
        python3 - "${hit%.npz}_meta.json" "$want_sha" "${T_LIST[*]}" "$@" <<'PY' || hit=""
import json, sys
m = json.load(open(sys.argv[1]))
want_sha, ts, sub = sys.argv[2] or None, [int(t) for t in sys.argv[3].split()], sys.argv[4:]
want = {"lora_checkpoint_sha1": want_sha, "t": ts, "ensemble_size": 1}
if "--subset-size" in sub:
    want["subset_size"] = int(sub[sub.index("--subset-size") + 1])
bad = {k: (m.get(k), v) for k, v in want.items() if m.get(k) != v}
print(f"  reuse check {sys.argv[1]}: " + (f"differs {bad} -- re-extracting" if bad else "matches"), file=sys.stderr)
sys.exit(1 if bad else 0)
PY
    else
        hit=""
    fi
    if [ -z "$hit" ]; then
        rm -rf "$out"  # an interrupted extraction: start it clean
        local LORA=()
        [ -n "${CK[$s]}" ] && LORA=(--lora-checkpoint "${CK[$s]}" --lora-rank "$LORA_RANK" --lora-alpha "$LORA_ALPHA" --lora-dropout 0.0 --wrap-output)
        echo "=== step $s $split ${CK[$s]:-pretrained} $(date -Is)" >&2
        python3 run.py --task extract \
            --model.name flux --model.ensemble-size 1 \
            --dataset.name "$DATASET" --dataset.path "$DATA" \
            --img-size 224 224 --t "${T_LIST[@]}" --extraction-mode ONESHOT --k 28 --guidance-scale 1.0 \
            --seed "$seed" --eps-seed "$seed" --subset-seed 42 \
            --extract-split "$split" --label-fraction 1.0 --batch-size 1 \
            "${LORA[@]}" "$@" --save-dir "$out" >&2
        hit="$(ls "$out"/*/multistep_"$split"_feats_oneshot_g1.0*.npz | head -1)"
    fi
    echo "$hit"
}

CACHES=()
for s in "${STEPS[@]}"; do
    tr="$(extract_split "$s" train 42 --subset-size "$TRAIN_N")"  # seeds as the matrix caches: train 42, val 44
    va="$(extract_split "$s" val 44 "${VAL_SUB[@]}")"
    CACHES+=("$s=$tr,$va")
done
# The probe fits (13 steps x 10 views x 9 C, one-vs-rest) are CPU work: a separate CPU job, so this A40
# never idles through them (ISAAC cancels a GPU idle for 120 min). It reads the cache list written here.
printf '%s\n' "${CACHES[@]}" > "$BASE/caches.txt"
NICE="${NICE:-0}"
SCORE_PART=()  # campus (the script's default; long is ~a week deep); a smoke's few hundred images fit short
[ "${SMOKE:-0}" = 1 ] && SCORE_PART=(-p short -q short -t 1:00:00)
SCORE_JOB="$(sbatch --parsable --nice="$NICE" "${SCORE_PART[@]}" --job-name="cxr14-curve-score${TAG}" \
    --export=ALL,BASE="$BASE",TS="$TS",DATASET="$DATASET" experiments/isaac/cxr/quality_curve_score.sbatch)"
echo "extraction done; CPU scoring job $SCORE_JOB (logs/cxr14-curve-score${TAG}-$SCORE_JOB.out, success line CXR_CURVE_OK)"
