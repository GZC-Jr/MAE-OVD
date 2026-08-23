#!/usr/bin/env bash
# Train the paired 4k full-model probe, then consume audit2 exactly once.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
YOLOW_ROOT="$(dirname "$REPO_ROOT")/YOLO-World"
CONDA_BIN="${CONDA_BIN:-/opt/anaconda3/bin/conda}"
CONDA_ENV="${CONDA_ENV:-maeovd-ostrack}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export CUDA_VISIBLE_DEVICES
export PYTHONPATH="$REPO_ROOT:$YOLOW_ROOT:$YOLOW_ROOT/third_party/mmyolo:$YOLOW_ROOT/third_party/mmdet:$REPO_ROOT/third_party/mmyolo${PYTHONPATH:+:$PYTHONPATH}"

REP_CONFIG="$REPO_ROOT/configs/tessera_pan/repvl_pan_obj365_full_probe_4k.py"
TES_CONFIG="$REPO_ROOT/configs/tessera_pan/tessera_pan_obj365_full_probe_4k.py"
OUT_ROOT="${OUT_ROOT:-$REPO_ROOT/work_dirs/tessera_pan_full_probe_4k}"
REP_DIR="$OUT_ROOT/repvl_pan"
TES_DIR="$OUT_ROOT/tessera_pan"
REP_CKPT="$REP_DIR/iter_4000.pth"
TES_CKPT="$TES_DIR/iter_4000.pth"
AUDIT_LOCK="$OUT_ROOT/audit2_consumed.lock"

run_python() {
    "$CONDA_BIN" run -n "$CONDA_ENV" python "$@"
}

train_arm() {
    local config="$1"
    local work_dir="$2"
    local checkpoint="$3"
    if test -f "$checkpoint"; then
        return
    fi
    if test -f "$work_dir/last_checkpoint"; then
        run_python tools/train.py "$config" --work-dir "$work_dir" \
            --resume auto
    else
        run_python tools/train.py "$config" --work-dir "$work_dir"
    fi
    test -f "$checkpoint"
}

cd "$REPO_ROOT"
run_python -m pytest -q tests/test_obj365_smoke_protocol.py
run_python tools/validate_tessera_full_probe.py

# GPU use is serial by construction. Existing jobs are never signalled or
# terminated; CUDA scheduling is left to the driver.
train_arm "$REP_CONFIG" "$REP_DIR" "$REP_CKPT"
train_arm "$TES_CONFIG" "$TES_DIR" "$TES_CKPT"

# Creating this directory is the irreversible protocol boundary: neither arm
# may be evaluated on audit2 again, even if a later evaluation step fails.
if ! mkdir "$AUDIT_LOCK"; then
    echo "audit2 is already marked consumed: $AUDIT_LOCK" >&2
    exit 2
fi

run_python tools/test.py "$REP_CONFIG" "$REP_CKPT" \
    --work-dir "$OUT_ROOT/eval_audit2_repvl"
run_python tools/test.py "$TES_CONFIG" "$TES_CKPT" \
    --work-dir "$OUT_ROOT/eval_audit2_tessera"

run_python tools/audit_tessera_smoke_metrics.py \
    --reference "$OUT_ROOT/eval_audit2_repvl" \
    --candidate "$OUT_ROOT/eval_audit2_tessera" \
    --output "$OUT_ROOT/metric_audit2.json" \
    --fail-on-rejection

echo "Paired full-model probe complete: $OUT_ROOT"
