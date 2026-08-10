#!/usr/bin/env bash
# Launch v12 training (full Objects365 ~545k images) on GPUs 1+2.
#
# v11 → v12 fixes (see configs/pretrain/v2_l_tessera_pan_obj365_full_2gpu_v12.py):
#   1. train_pipeline restored to YOLO-World 1280ft stage1 (MultiModalMosaic).
#   2. CheckpointHook by_epoch=False, interval=2000 -> first .pth at ~17 min.
#   3. base_lr 1.25e-4 → 5e-4 to match the v_lvis recipe.
#   4. lr_factor 0.01 → 0.05 (final cosine lr 2.5e-5).
#   5. PipelineSwitchHook wired with a CORRECT train_pipeline_stage2.
#   6. BaselineParamwiseFreeze + TesseraParamwiseWarmup use _iters (the
#      current hook API) — the v11 → v12 draft momentarily regressed these
#      to the legacy _epochs form, which crashed on launch with
#      TypeError: __init__() got an unexpected keyword argument 'freeze_epochs'.
#
# GPU choice (2026-07-17):
#   GPU 0: yolox_nano_seadrones + sot_seqtrackv2 eval (~few hours, ~3 GB)
#   GPU 1: free (last seen rk3588_hyp, no live process — clean state)
#   GPU 2: completely free (3 MiB used)
#   GPU 3: MyGSR15 full-train (~26 GB, multi-day)
# Pinning to 1+2 leaves the contended GPUs alone. v11 used 2+3 but v12
# was retargeted because GPU 3 is now permanently busy.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
CONFIG="$ROOT/configs/pretrain/v2_l_tessera_pan_obj365_full_2gpu_v12.py"
GPUS=2
PORT=${PORT:-29512}

CONDA_ENV=/home/user/.conda/envs/maeovd-ostrack
PYTHON="$CONDA_ENV/bin/python"

# GPU 0 occupied by short seqtrack eval (completes soon) + yolox long-running.
# GPU 3 occupied by MyGSR15. Use GPU 1+2: GPU 2 is empty, GPU 1 has no live
# PID even though the CUDA context of the previous job is not yet released
# (PyTorch re-allocates a fresh context at startup, ~16 GB headroom remains).
export CUDA_VISIBLE_DEVICES=1,2
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

WORK_DIR="$ROOT/work_dirs/mae_ovd_v2l_tessera_obj365_full_2gpu_v12"
mkdir -p "$WORK_DIR"
LOG="$WORK_DIR/v12_train_$(date +%Y%m%d_%H%M%S).log"

echo "=== v12 launch ==="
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