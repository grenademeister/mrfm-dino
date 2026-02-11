#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
USER_NAME=$(whoami)

LOG_ROOT="${RUN_DIR:-$ROOT_DIR/logs_baseline}"
mkdir -p "$LOG_ROOT"

PYTHON_PATH="/home/$USER_NAME/.conda/envs/fm/bin/python"
ACCELERATE_PATH="/home/$USER_NAME/.conda/envs/fm/bin/accelerate"
TENSORBOARD_PATH="/home/$USER_NAME/.conda/envs/fm/bin/tensorboard"

if [[ -z "${DATA_ROOTS:-}" ]]; then
  echo "[ERROR] DATA_ROOTS must be set and contain exactly one task root."
  echo "[ERROR] Example: DATA_ROOTS=/fast_storage/.../instruct_pix2pix_crop/accelerated_reconstruction"
  exit 1
fi

IFS=',' read -r -a RAW_ROOTS <<< "$DATA_ROOTS"
ROOTS=()
for raw in "${RAW_ROOTS[@]}"; do
  trimmed=$(echo "$raw" | xargs)
  if [[ -n "$trimmed" ]]; then
    ROOTS+=("$trimmed")
  fi
done

if [[ "${#ROOTS[@]}" -ne 1 ]]; then
  echo "[ERROR] DATA_ROOTS must contain exactly one root, got ${#ROOTS[@]}: $DATA_ROOTS"
  exit 1
fi

SINGLE_TASK_ROOT="${ROOTS[0]}"
for split in train val test; do
  if [[ ! -d "$SINGLE_TASK_ROOT/$split" ]]; then
    echo "[ERROR] Missing split directory: $SINGLE_TASK_ROOT/$split"
    exit 1
  fi
done

export DATA_ROOTS="$SINGLE_TASK_ROOT"
export RUN_DIR="$LOG_ROOT"

GPU="${GPU:-0}"
TRAIN_BATCH="${TRAIN_BATCH:-16}"
VALID_BATCH="${VALID_BATCH:-32}"
TEST_RUN_STEPS="${TEST_RUN_STEPS:-0}"
TB_PORT="${TB_PORT:-6007}"

export CUDA_VISIBLE_DEVICES="$GPU"
NUM_PROCESSES=$(awk -F',' '{print NF}' <<<"$GPU")

cd "$ROOT_DIR"

echo "[INFO] Root directory: $ROOT_DIR"
echo "[INFO] Baseline run logs: $LOG_ROOT"
echo "[INFO] DATA_ROOTS: $DATA_ROOTS"
echo "[INFO] GPUs: $GPU"

nohup "$ACCELERATE_PATH" launch \
  --num_processes "$NUM_PROCESSES" \
  --mixed_precision fp16 \
  -m baseline_unet.train \
  --train_batch "$TRAIN_BATCH" \
  --valid_batch "$VALID_BATCH" \
  --test_run_steps "$TEST_RUN_STEPS" \
  --tag "baseline_unet" \
  --debugmode False \
  > "$LOG_ROOT/accelerate_baseline.out" 2>&1 &

echo "[INFO] Baseline training started on GPU: $GPU"

nohup "$TENSORBOARD_PATH" \
  --logdir "$LOG_ROOT" \
  --port "$TB_PORT" \
  --bind_all \
  > /dev/null 2>&1 &

echo "[INFO] TensorBoard started on port $TB_PORT"
echo "[INFO] script finished."
