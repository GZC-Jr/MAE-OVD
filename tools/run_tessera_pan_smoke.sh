#!/usr/bin/env bash
# Run the reproducible RepVL-PAN/TesseraPAN smoke comparison.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
YOLOW_ROOT="$(dirname "$REPO_ROOT")/YOLO-World"
CONDA_BIN="${CONDA_BIN:-/opt/anaconda3/bin/conda}"
CONDA_ENV="${CONDA_ENV:-maeovd-ostrack}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export PYTHONPATH="$REPO_ROOT:$YOLOW_ROOT:$YOLOW_ROOT/third_party/mmyolo:$YOLOW_ROOT/third_party/mmdet:$REPO_ROOT/third_party/mmyolo${PYTHONPATH:+:$PYTHONPATH}"

REP_CONFIG="$REPO_ROOT/configs/tessera_pan/repvl_pan_obj365_smoke.py"
TES_CONFIG="$REPO_ROOT/configs/tessera_pan/tessera_pan_obj365_smoke.py"
OUT_ROOT="${OUT_ROOT:-$REPO_ROOT/work_dirs/tessera_pan_smoke_v1val_1280}"
OFFICIAL_CKPT="$YOLOW_ROOT/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth"
REP_CKPT="$OUT_ROOT/repvl_pan/iter_100.pth"
TES_CKPT="$OUT_ROOT/tessera_pan/iter_100.pth"

run_python() {
    "$CONDA_BIN" run -n "$CONDA_ENV" python "$@"
}

cd "$REPO_ROOT"
run_python tools/prepare_tessera_pan_smoke_data.py
run_python -m pytest -q \
    tests/test_obj365_smoke_protocol.py \
    tests/test_freeze_batch_norm.py \
    tests/test_tessera_checkpoint_audit.py \
    tests/test_tessera_smoke_metrics.py \
    tests/test_tessera_pan_trainability.py
run_python tests/validate_tessera_pan.py

run_python tools/test.py "$REP_CONFIG" "$OFFICIAL_CKPT" \
    --work-dir "$OUT_ROOT/eval_initial_repvl"
run_python tools/test.py "$TES_CONFIG" "$OFFICIAL_CKPT" \
    --work-dir "$OUT_ROOT/eval_initial_tessera"

run_python tools/train.py "$REP_CONFIG" \
    --work-dir "$OUT_ROOT/repvl_pan"
run_python tools/train.py "$TES_CONFIG" \
    --work-dir "$OUT_ROOT/tessera_pan"

run_python tools/test.py "$REP_CONFIG" "$REP_CKPT" \
    --work-dir "$OUT_ROOT/eval_finetuned_repvl"
run_python tools/test.py "$TES_CONFIG" "$TES_CKPT" \
    --work-dir "$OUT_ROOT/eval_finetuned_tessera"

run_python tools/audit_tessera_checkpoints.py \
    --reference "$OFFICIAL_CKPT" \
    --repvl "$REP_CKPT" \
    --tessera "$TES_CKPT" \
    --output "$OUT_ROOT/checkpoint_audit.json"

run_python tools/audit_tessera_smoke_metrics.py \
    --initial-repvl "$OUT_ROOT/eval_initial_repvl" \
    --initial-tessera "$OUT_ROOT/eval_initial_tessera" \
    --finetuned-repvl "$OUT_ROOT/eval_finetuned_repvl" \
    --finetuned-tessera "$OUT_ROOT/eval_finetuned_tessera" \
    --output "$OUT_ROOT/metric_audit.json" \
    --fail-on-rejection

echo "Smoke comparison complete: $OUT_ROOT"
