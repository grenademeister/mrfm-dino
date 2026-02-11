#!/usr/bin/env bash
set -euo pipefail

USER_NAME=$(whoami)
ROOT_DIR="/home/$USER_NAME/fm2026/mrfm-intern/code_it_dino_llm"
LOG_ROOT="${RUN_DIR:-$ROOT_DIR/logs}"
mkdir -p "$LOG_ROOT"

PYTHON_PATH="/home/$USER_NAME/.conda/envs/fm/bin/python"
ACCELERATE_PATH="/home/$USER_NAME/.conda/envs/fm/bin/accelerate"
TENSORBOARD_PATH="/home/$USER_NAME/.conda/envs/fm/bin/tensorboard"

echo "[INFO] Current directory: $(pwd)"
echo "[INFO] Log root: $LOG_ROOT"

# export DATA_ROOTS="/fast_storage/intern/data/instruction_tuning/instruct_pix2pix_crop/accelerated_reconstruction,/fast_storage/intern/data/instruction_tuning/instruct_pix2pix_crop/denoising"
export DATA_ROOTS="/fast_storage/intern/data/instruction_tuning/instruct_pix2pix_crop/accelerated_reconstruction"


export RUN_DIR="$LOG_ROOT"
export TRAIN_ITER=1

GPU="${GPU:-0,1,2}"
TRAIN_BATCH="${TRAIN_BATCH:-48}"
VALID_BATCH="${VALID_BATCH:-48}"
TEST_RUN_STEPS="${TEST_RUN_STEPS:-0}"
PRETRAINED_CKPT="${PRETRAINED_CKPT:-/home/intern2/fm2026/mrfm-intern/code_it_dino_llm/logs/00010_train/checkpoints/checkpoint_latest.ckpt}"

export CUDA_VISIBLE_DEVICES="$GPU"
NUM_PROCESSES=$(awk -F',' '{print NF}' <<<"$GPU")

nohup "$ACCELERATE_PATH" launch \
  --num_processes "$NUM_PROCESSES" \
  --mixed_precision fp16 \
  train.py \
  --train_batch "$TRAIN_BATCH" \
  --valid_batch "$VALID_BATCH" \
  --test_run_steps "$TEST_RUN_STEPS" \
  --tag "code_it_dino_llm" \
  --pretrained "$PRETRAINED_CKPT" \
  --resume False \
  > "$LOG_ROOT/accelerate.out" 2>&1 &

echo "[INFO] Training started on GPU: $GPU"

pkill -f "tensorboard --logdir $LOG_ROOT" || true
sleep 1

nohup "$TENSORBOARD_PATH" \
  --logdir "$LOG_ROOT" \
  --port 6006 \
  --bind_all \
  > /dev/null 2>&1 &

echo "[INFO] TensorBoard started on port 6006"

echo "[INFO] script finished."
