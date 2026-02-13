#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
USER_NAME=$(whoami)

LOG_ROOT="${RUN_DIR:-$ROOT_DIR/logs_baseline/crossmodal_t1_to_t2}"
mkdir -p "$LOG_ROOT"

ACCELERATE_PATH="/home/$USER_NAME/.conda/envs/fm/bin/accelerate"
TENSORBOARD_PATH="/home/$USER_NAME/.conda/envs/fm/bin/tensorboard"
DEFAULT_TASK_ROOT="/fast_storage/intern/data/instruction_tuning/fastmri_crossmodal_mat_t1tot2"

export DATA_ROOTS="${DATA_ROOTS:-$DEFAULT_TASK_ROOT}"
export RUN_DIR="$LOG_ROOT"

GPU="${GPU:-1}"
TRAIN_BATCH="${TRAIN_BATCH:-32}"
VALID_BATCH="${VALID_BATCH:-32}"
TEST_RUN_STEPS="${TEST_RUN_STEPS:-0}"
TB_PORT="${TB_PORT:-6010}"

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
  --tag "baseline_unet_crossmodal_t1_to_t2" \
  --debugmode False \
  > "$LOG_ROOT/accelerate_baseline_crossmodal_t1_to_t2.out" 2>&1 &

echo "[INFO] Baseline crossmodal (t1->t2) training started on GPU: $GPU"

nohup "$TENSORBOARD_PATH" \
  --logdir "$LOG_ROOT" \
  --port "$TB_PORT" \
  --bind_all \
  > /dev/null 2>&1 &

echo "[INFO] TensorBoard started on port $TB_PORT"
echo "[INFO] script finished."
