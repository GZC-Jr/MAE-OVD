#!/usr/bin/env bash
# MAE-OVD single / multi-GPU launcher (uses torchrun, the modern replacement
# for torch.distributed.launch which is deprecated since PyTorch 2.0).

CONFIG=$1
GPUS=${2:-1}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
PORT=${MASTER_PORT:-29500}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}

if [ -z "$CONFIG" ]; then
    echo "Usage: $0 <config.py> [num_gpus] [extra args...]"
    echo "Example: $0 configs/pretrain/v2_l_bitl_pan_obj365.py 4"
    exit 1
fi

# Ensure MAE-OVD wins shadow-resolutions when both are on PYTHONPATH.
export PYTHONPATH="$(dirname $0)/..":${PYTHONPATH}

torchrun \
    --nnodes=$NNODES \
    --node-rank=$NODE_RANK \
    --master-addr=$MASTER_ADDR \
    --nproc-per-node=$GPUS \
    --master-port=$PORT \
    $(dirname "$0")/train.py \
    $CONFIG \
    --launcher pytorch ${@:3}
