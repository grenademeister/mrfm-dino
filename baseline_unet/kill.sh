#!/usr/bin/env bash
set -euo pipefail

USER_NAME=$(whoami)
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
LOG_ROOT="${RUN_DIR:-$ROOT_DIR/logs_baseline}"

echo "[INFO] Stopping baseline UNet processes for $USER_NAME"

TRAIN_PIDS=$(pgrep -u "$USER_NAME" -f "baseline_unet\.train" || true)
if [[ -n "${TRAIN_PIDS}" ]]; then
  echo "[INFO] Killing baseline train processes: ${TRAIN_PIDS}"
  kill -9 ${TRAIN_PIDS} || true
else
  echo "[INFO] No baseline train processes found."
fi

TB_PIDS=$(pgrep -u "$USER_NAME" -f "tensorboard.*--logdir[= ]${LOG_ROOT}" || true)
if [[ -n "${TB_PIDS}" ]]; then
  echo "[INFO] Killing baseline tensorboard processes: ${TB_PIDS}"
  kill -9 ${TB_PIDS} || true
else
  echo "[INFO] No baseline tensorboard processes found for logdir: $LOG_ROOT"
fi
