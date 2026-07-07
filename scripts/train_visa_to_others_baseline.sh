#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CODE_DIR="${PROJECT_ROOT}/code"

PYTHON=${PYTHON:-python}
GPU=${GPU:-cuda:0}
NUM_WORKERS=${NUM_WORKERS:-0}
BATCH_SIZE=${BATCH_SIZE:-8}
EPOCHS=${EPOCHS:-15}
TARGET_EPOCH=${TARGET_EPOCH:-15}
EVAL_INTERVAL=${EVAL_INTERVAL:-0}
EVAL_METRIC=${EVAL_METRIC:-mean_auc}

BACKBONE=${BACKBONE:-"ViT-L/14@336px"}
IMAGE_SIZE=${IMAGE_SIZE:-518}
TEMPERATURE=${TEMPERATURE:-0.07}
SCORE_FUSION_WEIGHT=${SCORE_FUSION_WEIGHT:-0.5}
FINAL_SEG_LOSS_WEIGHT=${FINAL_SEG_LOSS_WEIGHT:-0.0}
FEATURE_LAYERS=(12 15 18 21 24)
ENABLE_CAA=${ENABLE_CAA:-1}

CLS_LOSS_WEIGHT=${CLS_LOSS_WEIGHT:-1.0}
SEG_LOSS_WEIGHT=${SEG_LOSS_WEIGHT:-2.0}
FOCAL_ALPHA=${FOCAL_ALPHA:-0.25}
FOCAL_GAMMA=${FOCAL_GAMMA:-2.0}
FOCAL_BALANCE_INDEX=${FOCAL_BALANCE_INDEX:-1}
GAUSSIAN_SIGMA=${GAUSSIAN_SIGMA:-4}

VISA_PATH=${VISA_PATH:-"/path/to/visa"}
MVTEC_PATH=${MVTEC_PATH:-"/path/to/mvtec"}
BTAD_PATH=${BTAD_PATH:-"/path/to/btad"}
DTD_PATH=${DTD_PATH:-"/path/to/DTD-Synthetic"}
SDD_PATH=${SDD_PATH:-"/path/to/SDD"}

RUN_TIMESTAMP=${RUN_TIMESTAMP:-$(date '+%Y%m%d_%H%M%S')}
EXP_DIR="${PROJECT_ROOT}/experiments/uniadet_clean/visa_to_others/${RUN_TIMESTAMP}"
CHECKPOINT_DIR="${EXP_DIR}/checkpoints"
EVAL_RESULT_ROOT="${PROJECT_ROOT}/experiments/uniadet_clean_eval/visa_trained/${RUN_TIMESTAMP}"

TRAIN_ARGS=(
    --train_data_path "${VISA_PATH}"
    --save_path "${CHECKPOINT_DIR}"
    --train_dataset visa
    --data_mode test
    --backbone "${BACKBONE}"
    --features_list "${FEATURE_LAYERS[@]}"
    --epoch "${EPOCHS}"
    --batch_size "${BATCH_SIZE}"
    --image_size "${IMAGE_SIZE}"
    --temperature "${TEMPERATURE}"
    --score_fusion_weight "${SCORE_FUSION_WEIGHT}"
    --final_seg_loss_weight "${FINAL_SEG_LOSS_WEIGHT}"
    --cls_loss_weight "${CLS_LOSS_WEIGHT}"
    --seg_loss_weight "${SEG_LOSS_WEIGHT}"
    --focal_alpha "${FOCAL_ALPHA}"
    --focal_gamma "${FOCAL_GAMMA}"
    --focal_balance_index "${FOCAL_BALANCE_INDEX}"
    --eval_interval "${EVAL_INTERVAL}"
    --eval_metric "${EVAL_METRIC}"
    --save_freq 1
    --num_workers "${NUM_WORKERS}"
    --device "${GPU}"
)
if [ "${ENABLE_CAA}" = "1" ]; then
    TRAIN_ARGS+=(--enable_caa)
fi

(cd "${CODE_DIR}" && "${PYTHON}" train_uniadet_zs_late_fusion.py "${TRAIN_ARGS[@]}")

SELECTED_CHECKPOINT="${CHECKPOINT_DIR}/epoch_${TARGET_EPOCH}.pth"
run_eval() {
    local dataset=$1
    local path=$2
    local mode=$3
    local result_dir="${EVAL_RESULT_ROOT}/${dataset}/epoch_${TARGET_EPOCH}_${mode}_sigma${GAUSSIAN_SIGMA}"
    (cd "${CODE_DIR}" && "${PYTHON}" test_uniadet_zs_late_fusion.py         --test_data_path "${path}"         --test_dataset "${dataset}"         --data_mode test         --checkpoint_path "${SELECTED_CHECKPOINT}"         --save_path "${result_dir}"         --metrics_json "${result_dir}/metrics.json"         --image_score_mode "${mode}"         --gaussian_sigma "${GAUSSIAN_SIGMA}"         --num_workers "${NUM_WORKERS}"         --device "${GPU}")
}

for mode in late_fuse_mean final_mean; do
    run_eval mvtec "${MVTEC_PATH}" "${mode}"
    run_eval btad "${BTAD_PATH}" "${mode}"
    run_eval DTD "${DTD_PATH}" "${mode}"
    run_eval SDD "${SDD_PATH}" "${mode}"
done
