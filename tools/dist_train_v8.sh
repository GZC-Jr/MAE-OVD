#!/usr/bin/env bash
# Launch v8 training (Obj365 + LVIS-train) on GPUs 1+2.
#
# We avoid GPU 0 and 3 because:
#   GPU 3 is already at 97% utilization running another training job.
#   GPU 0 has ~3.6 GiB resident memory from the same workload.
#
# If this OOMs, the alternative is to wait for GPU 3 to free up, or run
# single-GPU with batch_size_per_gpu=4 and accept ~2x slower throughput.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
CONFIG="$ROOT/configs/pretrain/v2_l_tessera_pan_obj365_lvis_2gpu.py"

# Force the yoloworld conda env so torchrun/Python resolve to its pytorch 2.1
# + mmyolo stack — using the system /usr/bin/python3.8 gives a ModuleNotFoundError
# on `mmyolo` (see /tmp/v8_train_launch.log first failure).
CONDA_ENV=/home/user/.conda/envs/yoloworld
PYTHON="$CONDA_ENV/bin/python"
TORCHRUN="$CONDA_ENV/bin/torchrun"

# Use GPUs 1 and 2 only.
export CUDA_VISIBLE_DEVICES=1,2
# Make sure MAE-OVD wins shadow-resolutions.
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
# Force this exact interpreter so worker subprocs can't fall back to system py.
export PYTHON_BIN="$PYTHON"

WORK_DIR="$ROOT/work_dirs/mae_ovd_v2l_tessera_obj365_lvis_2gpu_v8"
mkdir -p "$WORK_DIR"
LOG="$WORK_DIR/v8_train_$(date +%Y%m%d_%H%M%S).log"

echo "=== v8 launch ==="
echo "  config   : $CONFIG"
echo "  work_dir : $WORK_DIR"
echo "  log      : $LOG"
echo "  gpus     : $CUDA_VISIBLE_DEVICES"
echo "  python   : $($PYTHON -V 2>&1)"
echo

exec "$TORCHRUN" \
    --nproc_per_node=2 \
    --master_port=29501 \
    "$SCRIPT_DIR/train.py" \
    "$CONFIG" \
    --launcher pytorch \
    2>&1 | tee "$LOG"
