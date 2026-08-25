#!/usr/bin/env bash
# Run the low-resource classifier-only LVIS continuation experiment.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
YOLOW_ROOT="$(dirname "$REPO_ROOT")/YOLO-World"
PYTHON_BIN="${PYTHON_BIN:-/home/user/.conda/envs/yoloworld/bin/python3.9}"
GPU="${GPU:-0}"
WORK_DIR="${WORK_DIR:-$REPO_ROOT/work_dirs/tessera_pan_lvis_classifier_finetune}"

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$REPO_ROOT/third_party/mmyolo:$REPO_ROOT:$YOLOW_ROOT${PYTHONPATH:+:$PYTHONPATH}"

cd "$REPO_ROOT"
exec "$PYTHON_BIN" tools/train.py \
  configs/tessera_pan/tessera_pan_lvis_classifier_finetune.py \
  --work-dir "$WORK_DIR" \
  "$@"
