#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT="${RUN_DIR:-/home/intern2/fm2026/mrfm-intern/code_it_dino_llm/logs}"

if [[ ! -d "$RUN_ROOT" ]]; then
  echo "[INFO] Run root not found: $RUN_ROOT"
  exit 0
fi

latest_dir=$(ls -1dt "$RUN_ROOT"/*_train 2>/dev/null | head -n 1 || true)
if [[ -z "$latest_dir" ]]; then
  echo "[INFO] No run directories in: $RUN_ROOT"
  exit 0
fi

rm -rf "$latest_dir"
echo "[INFO] Removed latest run: $latest_dir"
