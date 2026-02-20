#!/usr/bin/env bash
set -euo pipefail

USER_NAME=$(whoami)
ROOT_DIR="/home/$USER_NAME/fm2026/dino"
PYTHON_BIN="/home/$USER_NAME/.conda/envs/fm/bin/python"
ACCELERATE_BIN="/home/$USER_NAME/.conda/envs/fm/bin/accelerate"

DATA_SRC_ROOT="${DATA_SRC_ROOT:-/fast_storage/intern/data/instruction_tuning/instruct_pix2pix_crop/synthetic_lesion}"
PREPARED_ROOT="${PREPARED_ROOT:-$ROOT_DIR/.prepared_data/instructpix2pix/synthetic_lesion}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/logs_ip2p/synthetic_lesion_lora_full}"
GPU="${GPU:-0}"
MIXED_PRECISION="${MIXED_PRECISION:-fp16}"

RESOLUTION="${RESOLUTION:-256}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-100}"
CHECKPOINTING_STEPS="${CHECKPOINTING_STEPS:-1000}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
RANK="${RANK:-8}"
SEED="${SEED:-42}"

mkdir -p "$OUTPUT_DIR"

"$PYTHON_BIN" "$ROOT_DIR/instructpix2pix/scripts/prepare_synthetic_lesion_metadata.py" \
  --src_root "$DATA_SRC_ROOT" \
  --dst_root "$PREPARED_ROOT" \
  --splits train_512 val_512 test_512

export CUDA_VISIBLE_DEVICES="$GPU"
NUM_PROCESSES=$(awk -F',' '{print NF}' <<<"$GPU")

"$ACCELERATE_BIN" launch \
  --num_processes "$NUM_PROCESSES" \
  --mixed_precision "$MIXED_PRECISION" \
  "$ROOT_DIR/instructpix2pix/scripts/train_instruct_pix2pix_lora.py" \
  --pretrained_model_name_or_path "runwayml/stable-diffusion-v1-5" \
  --train_data_dir "$PREPARED_ROOT/train_512" \
  --original_image_column "input_image" \
  --edited_image_column "edited_image" \
  --edit_prompt_column "edit_prompt" \
  --resolution "$RESOLUTION" \
  --train_batch_size "$TRAIN_BATCH_SIZE" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --gradient_checkpointing \
  --max_train_steps "$MAX_TRAIN_STEPS" \
  --checkpointing_steps "$CHECKPOINTING_STEPS" \
  --learning_rate "$LEARNING_RATE" \
  --lr_scheduler "constant" \
  --lr_warmup_steps 0 \
  --rank "$RANK" \
  --seed "$SEED" \
  --mixed_precision "$MIXED_PRECISION" \
  --report_to "tensorboard" \
  --output_dir "$OUTPUT_DIR"
