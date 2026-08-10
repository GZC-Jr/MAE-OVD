#!/usr/bin/env bash
# Launch v10 training (full Objects365 ~609k images) on GPUs 1+2.
#
# v10 vs. v9:
#   - CRITICAL FIX: YOLOv5ParamSchedulerHook warmup_epochs=0 (was 2)
#     → no epoch-based warmup freeze that scales with dataset size
#   - TesseraParamwiseWarmup: warmup_iters=1000, ramp_iters=2000 (fixed, not epoch-based)
#   - BaselineParamwiseFreeze: freeze_iters=1000, ramp_iters=5000 (fixed, not epoch-based)
#
# Effective behavior:
#   - 0-1000 iters:   Baseline frozen, TesseraPAN frozen
#   - 1000-3000 iters: Baseline ramps, TesseraPAN ramps (lr→target_lr_mult*base_lr)
#   - 3000-6000 iters: Baseline continues ramping, TesseraPAN at target_lr_mult*base_lr
#   - 6000+ iters:     All at full LR (cosine schedule)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
CONFIG="$ROOT/configs/pretrain/v2_l_tessera_pan_obj365_full_2gpu_v10.py"
GPUS=2
PORT=${PORT:-29503}

CONDA_ENV=/home/user/.conda/envs/yoloworld
PYTHON="$CONDA_ENV/bin/python"

export CUDA_VISIBLE_DEVICES=1,2
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

WORK_DIR="$ROOT/work_dirs/mae_ovd_v2l_tessera_obj365_full_2gpu_v10"
mkdir -p "$WORK_DIR"
LOG="$WORK_DIR/v10_train_$(date +%Y%m%d_%H%M%S).log"

echo "=== v10 launch ==="
echo "  config   : $CONFIG"
echo "  work_dir : $WORK_DIR"
echo "  log      : $LOG"
echo "  gpus     : $CUDA_VISIBLE_DEVICES"
echo "  python   : $($PYTHON --version 2>&1)"
echo

exec "$PYTHON" -m torch.distributed.launch \
    --nproc_per_node=$GPUS \
    --master_port=$PORT \
    "$SCRIPT_DIR/train.py" \
    "$CONFIG" \
    --launcher pytorch \
    2>&1 | tee "$LOG"
