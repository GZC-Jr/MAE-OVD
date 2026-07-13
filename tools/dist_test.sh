#!/usr/bin/env bash
# MAE-OVD multi-GPU tester launcher.

CONFIG=$1
CHECKPOINT=$2
GPUS=${3:-1}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
PORT=${PORT:-29500}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}

if [ -z "$CONFIG" ] || [ -z "$CHECKPOINT" ]; then
    echo "Usage: $0 <config.py> <checkpoint.pth> [num_gpus]"
    exit 1
fi

export PYTHONPATH="$(dirname $0)/..":${PYTHONPATH}

torchrun \
    --nnodes=$NNODES \
    --node-rank=$NODE_RANK \
    --master-addr=$MASTER_ADDR \
    --nproc-per-node=$GPUS \
    --master-port=$PORT \
    $(dirname "$0")/test.py \
    $CONFIG \
    $CHECKPOINT \
    --launcher pytorch ${@:4}
