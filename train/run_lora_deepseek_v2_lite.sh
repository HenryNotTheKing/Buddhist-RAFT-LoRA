#!/usr/bin/env bash
# 基于 ms-swift + PEFT 对 DeepSeek-V2-Lite-Chat 进行 RAFT 混合 LoRA 微调
# 运行前请填写下方基座模型与输出目录路径
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ==================== 请填写实际路径 ====================
MODEL_PATH="${MODEL_PATH:-}"     # 例如: /path/to/DeepSeek-V2-Lite-Chat
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/outputs/lora_checkpoints}"
MERGED_DIR="${MERGED_DIR:-${PROJECT_ROOT}/outputs/merged_model}"
# =======================================================

if [[ -z "${MODEL_PATH}" ]]; then
    echo "请先通过环境变量或修改脚本指定 MODEL_PATH（DeepSeek-V2-Lite-Chat 模型路径）。" >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NUM_WORKERS="${NUM_WORKERS:-16}"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

uv run python -u "${PROJECT_ROOT}/train/train_swift_lora.py" \
    --model_path "${MODEL_PATH}" \
    --train_file "${PROJECT_ROOT}/outputs/synth/train.jsonl" \
    --val_file "${PROJECT_ROOT}/outputs/synth/val.jsonl" \
    --output_dir "${OUTPUT_DIR}" \
    --merged_dir "${MERGED_DIR}" \
    --telemetry_dir "${PROJECT_ROOT}/outputs/telemetry" \
    --epochs "${EPOCHS:-3.0}" \
    --lr "${LR:-1e-4}" \
    --per_device_batch_size "${BATCH_SIZE:-2}" \
    --grad_accum "${GRAD_ACCUM:-8}" \
    --max_length "${MAX_LENGTH:-2816}" \
    --lora_r "${LORA_R:-16}" \
    --lora_alpha "${LORA_ALPHA:-32}"
