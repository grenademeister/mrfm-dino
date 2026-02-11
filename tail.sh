#!/usr/bin/env bash
set -euo pipefail

LOG_ROOT="${RUN_DIR:-logs}"
if [[ ! -d "$LOG_ROOT" ]]; then
  echo "[ERROR] Log directory not found: $LOG_ROOT" >&2
  exit 1
fi

LATEST_RUN=$(ls -1dt "$LOG_ROOT"/*_train 2>/dev/null | head -n 1 || true)
if [[ -z "$LATEST_RUN" ]]; then
  FALLBACK_LOG="$LOG_ROOT/accelerate.out"
  if [[ -f "$FALLBACK_LOG" ]]; then
    echo "[INFO] Tailing $FALLBACK_LOG"
    tail -n 200 -f "$FALLBACK_LOG"
    exit 0
  fi
  echo "[ERROR] No run directories or accelerate.out found in $LOG_ROOT" >&2
  exit 1
fi

LOG_FILE="$LATEST_RUN/log.log"
if [[ ! -f "$LOG_FILE" ]]; then
  echo "[ERROR] Log file not found: $LOG_FILE" >&2
  exit 1
fi

echo "[INFO] Tailing $LOG_FILE"
tail -n 200 -f "$LOG_FILE"
