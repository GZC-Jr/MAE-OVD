#!/usr/bin/env bash
# Launch v11 training (full Objects365 ~545k images) on GPUs 2+3.
#
# v11 vs v9:
#   1. tessera_pan.py: ToASAG/CMB/TIA ``scale`` -> 0.0 (was 0.01)
#   2. num_neg_samples: (1203, 1203) + padding_to_max (was (80,80))
#   3. TesseraParamwiseWarmup + BaselineParamwiseFreeze: 68k+136k iter
#      (was 1+4 epochs which on full obj365 ~ epoch 5 the freeze ends)
#   4. Added mmdet.PipelineSwitchHook at switch_epoch=40
#   5. YOLOv5ParamSchedulerHook in default_hooks.param_scheduler
#      (was top-level ``param_scheduler=`` in v10 which KeyError'd)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
CONFIG="$ROOT/configs/pretrain/v2_l_tessera_pan_obj365_full_2gpu_v11.py"
GPUS=2
PORT=${PORT:-29511}

CONDA_ENV=/home/user/.conda/envs/maeovd-ostrack
PYTHON="$CONDA_ENV/bin/python"

# GPUs 0/1 occupied by other jobs; pin to 2/3. GPU 3 has ~2 GiB in use
# by an unrelated process, ~17 GiB free -> v2-l + TesseraPAN + bs=4 fits.
export CUDA_VISIBLE_DEVICES=2,3
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

WORK_DIR="$ROOT/work_dirs/mae_ovd_v2l_tessera_obj365_full_2gpu_v11"
mkdir -p "$WORK_DIR"
LOG="$WORK_DIR/v11_train_$(date +%Y%m%d_%H%M%S).log"

echo "=== v11 launch ==="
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
