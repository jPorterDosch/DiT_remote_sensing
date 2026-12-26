# Sourced by experiments/isaac/cxr/submit_arms.sh and arm_chain.sh: the ONE definition of the six tier-1
# chest X-ray arms (design 8.1) and their shared settings (every one the paper's, passed explicitly).
MEDSIGLIP="medsiglip:448@9cea28a1a1195f665105faa6e8544c112fd960a4"  # python -m models.medsiglip prints the pin
WEB="dinov3_vit7b16_web"
ARMS=(proj fm sem semt-lo semt-hi web)
# The weight x centring grid of the proj arm (2026-12): proj is weight 0.5 uncentred; these fill the other
# cells. Not in ARMS: submit_arms.sh / arm_chain.sh run them only when named.
GRID_ARMS=(proj-w5 proj-w20 proj-ctr proj-w20-ctr)
# Frozen MedSigLIP mean token of the ChestX-ray14 training corpus (target_mean.py --mode pos, n = 4000,
# job 6833818); the run's identity is keyed by this file's sha256, not its path (AlignConfig.identity).
CXR_CENTER="${CXR_CENTER:-/lustre/isaac24/scratch/jdosch1/DiT_remote_sensing/models/target_means/medsiglip448_cxr14_pos_n4000.npz}"
# Every training setting train.sbatch reads is pinned here (rule 9: a default is not a pin); the values are
# train.sbatch's defaults = the remote-sensing arms', so run names / align hashes are those of the defaults.
COMMON="CORPUS=cxr14,SEED=42,TRAIN_STEPS=20000,BATCH_SIZE=2,GRAD_ACCUM=4,CKPT_EVERY=500,LR=1e-3,WARMUP_STEPS=100,RANK=4,LORA_ALPHA=16.0,K=28,SNAPSHOT_EVERY=2000"
COMMON="$COMMON,ALIGN_WEIGHT=0.5,ALIGN_FEAT=ditf,PROJ_WARMUP=100,T_WEIGHTS=1 1 1 1 1 1 1 0.5 0.5"
COMMON="$COMMON,MEAS_EVERY=2000,VAL_EVERY=500,KEEP_CKPT_EVERY=5000,FID_N=600"

arm_env() {  # arm -> the arm's own exports
    case "$1" in
        fm)      echo "ARM=fm,ALIGN_TARGET=$MEDSIGLIP" ;;
        sem)     echo "ARM=sem,ALIGN_TARGET=$MEDSIGLIP" ;;
        proj)    echo "ARM=proj,ALIGN_TARGET=$MEDSIGLIP,FID_STEP0=1" ;;
        semt-lo) echo "ARM=proj,ALIGN_TARGET=$MEDSIGLIP,SEM_T_WEIGHTS=1 1 0 0 0 0 0 0 0" ;;
        semt-hi) echo "ARM=proj,ALIGN_TARGET=$MEDSIGLIP,SEM_T_WEIGHTS=0 0 0 0 0 0 1 1 1" ;;
        web)     echo "ARM=proj,ALIGN_TARGET=$WEB" ;;
        proj-w5|proj-w20) echo "ARM=proj,ALIGN_TARGET=$MEDSIGLIP" ;;
        proj-ctr|proj-w20-ctr) echo "ARM=proj,ALIGN_TARGET=$MEDSIGLIP,TARGET_CENTER=$CXR_CENTER" ;;
        *) echo "FATAL: unknown arm $1" >&2; return 1 ;;
    esac
}

arm_weight() {  # arm -> alignment weight (COMMON's 0.5 unless the arm's name carries one)
    case "$1" in proj-w5) echo 5 ;; proj-w20|proj-w20-ctr) echo 20 ;; *) echo 0.5 ;; esac
}

arm_export() {  # arm -> the whole --export list: COMMON with the arm's weight, then the arm's own exports
    local own; own="$(arm_env "$1")" || return 1
    [[ "$COMMON" == *",ALIGN_WEIGHT=0.5,"* ]] || { echo "FATAL: COMMON has no ALIGN_WEIGHT=0.5 to replace" >&2; return 1; }
    echo "${COMMON/,ALIGN_WEIGHT=0.5,/,ALIGN_WEIGHT=$(arm_weight "$1"),},$own"
}

is_arm() {  # arm name -> 0 when arms.sh defines it
    local a; for a in "${ARMS[@]}" "${GRID_ARMS[@]}"; do [ "$a" = "$1" ] && return 0; done; return 1
}

check_clean_env() {  # leftover exports would leak into the jobs through --export=ALL: refuse them
    local v
    # every variable train.sbatch reads (grep '${[A-Z_]*' train.sbatch), plus the chain's own
    for v in ARM ALIGN_TARGET SEM_T_WEIGHTS INDEX VAL_INDEX HFLIP STOP_STEP TARGET_SHUFFLE RANK LORA_ALPHA LR \
             ALIGN_WEIGHT ALIGN_FEAT T_WEIGHTS PROJ_WARMUP TARGET_CENTER MEAS_EVERY VAL_EVERY KEEP_CKPT_EVERY FID_N MANIFEST \
             SPLIT_EVAL K CD EXTRA RESUME SMOKE SIZE FID_STEP0 EXTRACT_DATASETS DATASETS CKPT RUN_DIR CORPUS SEED \
             TRAIN_STEPS BATCH_SIZE GRAD_ACCUM CKPT_EVERY WARMUP_STEPS SNAPSHOT_EVERY; do
        [ -z "${!v:-}" ] || { echo "FATAL: $v is set in this shell; unset it (it would reach the job)" >&2; return 1; }
    done
}
