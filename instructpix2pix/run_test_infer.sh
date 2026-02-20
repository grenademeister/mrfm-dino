#!/usr/bin/env bash
set -euo pipefail

USER_NAME=$(whoami)
ROOT_DIR="/home/$USER_NAME/fm2026/dino"
PYTHON_BIN="/home/$USER_NAME/.conda/envs/fm/bin/python"

PREPARED_ROOT="${PREPARED_ROOT:-$ROOT_DIR/.prepared_data/instructpix2pix/synthetic_lesion}"
SPLIT="${SPLIT:-test_512}"
BASE_MODEL="${BASE_MODEL:-runwayml/stable-diffusion-v1-5}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-30}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-7.0}"
IMAGE_GUIDANCE_SCALE="${IMAGE_GUIDANCE_SCALE:-1.5}"
SEED="${SEED:-42}"
START_INDEX="${START_INDEX:-0}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"
WAIT_FOR_LORA_SEC="${WAIT_FOR_LORA_SEC:-0}"
POLL_INTERVAL_SEC="${POLL_INTERVAL_SEC:-10}"
OVERWRITE="${OVERWRITE:-0}"

LORA_PATH="${LORA_PATH:-${1:-}}"
if [[ -z "$LORA_PATH" ]]; then
  echo "Usage: LORA_PATH=/path/to/lora_dir bash instructpix2pix/run_test_infer.sh"
  echo "   or: bash instructpix2pix/run_test_infer.sh /path/to/lora_dir"
  exit 1
fi

OUTPUT_DIR="${OUTPUT_DIR:-$LORA_PATH/test_results_${SPLIT}}"
mkdir -p "$OUTPUT_DIR"

CMD=(
  "$PYTHON_BIN" "$ROOT_DIR/instructpix2pix/scripts/run_test_infer.py"
  --prepared_root "$PREPARED_ROOT"
  --split "$SPLIT"
  --lora_path "$LORA_PATH"
  --base_model "$BASE_MODEL"
  --output_dir "$OUTPUT_DIR"
  --num_inference_steps "$NUM_INFERENCE_STEPS"
  --guidance_scale "$GUIDANCE_SCALE"
  --image_guidance_scale "$IMAGE_GUIDANCE_SCALE"
  --seed "$SEED"
  --start_index "$START_INDEX"
  --max_samples "$MAX_SAMPLES"
  --wait_for_lora_sec "$WAIT_FOR_LORA_SEC"
  --poll_interval_sec "$POLL_INTERVAL_SEC"
)

if [[ "$OVERWRITE" == "1" ]]; then
  CMD+=(--overwrite)
fi

"${CMD[@]}"
