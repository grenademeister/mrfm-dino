#!/usr/bin/env bash
set -euo pipefail

USER_NAME=$(whoami)

echo "[INFO] Stopping accelerate/train.py processes for $USER_NAME"

TRAIN_PIDS=$(ps -u "$USER_NAME" -f | grep -E "accelerate launch|train.py" | grep -v grep | awk '{print $2}' || true)
if [[ -n "${TRAIN_PIDS}" ]]; then
  echo "[INFO] Killing train processes: ${TRAIN_PIDS}"
  kill -9 ${TRAIN_PIDS} || true
else
  echo "[INFO] No accelerate/train.py processes found."
fi

TB_PIDS=$(pgrep -u "$USER_NAME" -f "tensorboard" || true)
if [[ -n "${TB_PIDS}" ]]; then
  echo "[INFO] Killing tensorboard processes: ${TB_PIDS}"
  kill -9 ${TB_PIDS} || true
else
  echo "[INFO] No tensorboard processes found."
fi
