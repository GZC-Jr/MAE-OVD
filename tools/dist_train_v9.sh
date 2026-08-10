#!/usr/bin/env bash
# Launch v9 training (full Objects365 ~609k images) on GPUs 1+2.
#
# v9 vs. v7/v8:
#   - Dataset: 50k Obj365 subset  →  full Objects365 (~609k images, 365 classes)
#   - All other settings identical to v7.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
CONFIG="$ROOT/configs/pretrain/v2_l_tessera_pan_obj365_full_2gpu_v9.py"
GPUS=2
PORT=${PORT:-29502}

CONDA_ENV=/home/user/.conda/envs/yoloworld
PYTHON="$CONDA_ENV/bin/python"

export CUDA_VISIBLE_DEVICES=1,2
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

WORK_DIR="$ROOT/work_dirs/mae_ovd_v2l_tessera_obj365_full_2gpu_v9"
mkdir -p "$WORK_DIR"
LOG="$WORK_DIR/v9_train_$(date +%Y%m%d_%H%M%S).log"

echo "=== v9 launch ==="
echo "  config   : $CONFIG"
echo "  work_dir : $WORK_DIR"
echo "  log      : $LOG"
echo "  gpus     : $CUDA_VISIBLE_DEVICES"
echo "  python   : $($PYTHON --version 2>&1)"
echo

# Use python -m torch.distributed.launch (same as v7 and YOLO-World original)
# NOT torchrun (torchrun requires module-style invocation and conflicts with
# mmengine's --launcher pytorch argument).
exec "$PYTHON" -m torch.distributed.launch \
    --nproc_per_node=$GPUS \
    --master_port=$PORT \
    "$SCRIPT_DIR/train.py" \
    "$CONFIG" \
    --launcher pytorch \
    2>&1 | tee "$LOG"
