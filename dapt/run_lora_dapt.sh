#!/usr/bin/env bash
set -euo pipefail

USER_NAME=$(whoami)
CONDA_ENV_NAME=${CONDA_DEFAULT_ENV:-fm}
PYTHON_PATH=${PYTHON_PATH:-/home/$USER_NAME/.conda/envs/$CONDA_ENV_NAME/bin/python}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-3B-Instruct}
DATA_PATH=${DATA_PATH:-$SCRIPT_DIR/outputs/mri_captions.jsonl}
OUTPUT_DIR=${OUTPUT_DIR:-$SCRIPT_DIR/outputs/lora}
LOG_DIR=${LOG_DIR:-$SCRIPT_DIR/logs}
LOG_FILE=${LOG_FILE:-$LOG_DIR/qwen_lora_dapt.log}

GPU=${GPU:-0}
export CUDA_VISIBLE_DEVICES="$GPU"

mkdir -p "$LOG_DIR"
echo "[INFO] GPU: $GPU"
echo "[INFO] Log: $LOG_FILE"
echo "[INFO] Model path: $MODEL_PATH"
echo "[INFO] Data path: $DATA_PATH"
echo "[INFO] Output dir: $OUTPUT_DIR"

nohup "$PYTHON_PATH" "$SCRIPT_DIR/train_lora_dapt.py" \
  --model_path "$MODEL_PATH" \
  --data_path "$DATA_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --max_length 256 \
  --per_device_batch_size 8 \
  --grad_accum_steps 4 \
  --lr 2e-4 \
  --epochs 3 \
  --dtype fp16 \
  >> "$LOG_FILE" 2>&1 &

echo "[INFO] DAPT started in background."
