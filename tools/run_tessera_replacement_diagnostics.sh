#!/usr/bin/env bash
# Diagnose absolute detection quality on the reusable development2 split.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
YOLOW_ROOT="$(dirname "$REPO_ROOT")/YOLO-World"
CONDA_ENV="${CONDA_ENV:-maeovd-ostrack}"
PYTHON_BIN="${PYTHON_BIN:-/home/user/.conda/envs/$CONDA_ENV/bin/python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
GPU_INDEX="${GPU_INDEX:-${CUDA_VISIBLE_DEVICES%%,*}}"
GPU_MIN_FREE_MIB="${GPU_MIN_FREE_MIB:-16000}"
GPU_WAIT_SECONDS="${GPU_WAIT_SECONDS:-60}"
export CUDA_VISIBLE_DEVICES
export PYTHONPATH="$REPO_ROOT:$YOLOW_ROOT:$YOLOW_ROOT/third_party/mmyolo:$YOLOW_ROOT/third_party/mmdet:$REPO_ROOT/third_party/mmyolo${PYTHONPATH:+:$PYTHONPATH}"

DEVELOPMENT_ANN="$REPO_ROOT/data/tessera_pan_replacement_v1val/development2_annotations.json"
OUT_ROOT="${OUT_ROOT:-$REPO_ROOT/work_dirs/tessera_pan_replacement_diagnostics}"
OFFICIAL_CKPT="$YOLOW_ROOT/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth"
REPVL_CKPT="$REPO_ROOT/work_dirs/tessera_pan_full_probe_4k/repvl_pan/iter_4000.pth"
TESSERA_CKPT="$REPO_ROOT/work_dirs/tessera_pan_full_probe_4k/tessera_pan/iter_4000.pth"
REPVL_CONFIG="$REPO_ROOT/configs/tessera_pan/repvl_pan_obj365_full_probe_4k.py"
TESSERA_CONFIG="$REPO_ROOT/configs/tessera_pan/tessera_pan_obj365_full_probe_4k.py"

case "$DEVELOPMENT_ANN" in
    *audit3*)
        echo "Refusing to evaluate the reserved audit3 split." >&2
        exit 2
        ;;
esac

for required in "$DEVELOPMENT_ANN" "$OFFICIAL_CKPT" "$REPVL_CKPT" \
                "$TESSERA_CKPT" "$REPVL_CONFIG" "$TESSERA_CONFIG"; do
    test -f "$required"
done
test -x "$PYTHON_BIN"

run_python() {
    "$PYTHON_BIN" "$@"
}

wait_for_gpu() {
    local free_mib
    case "$GPU_INDEX" in
        ''|*[!0-9]*)
            echo "GPU_INDEX must be a physical numeric GPU index: $GPU_INDEX" >&2
            exit 2
            ;;
    esac
    while true; do
        free_mib="$(nvidia-smi -i "$GPU_INDEX" --query-gpu=memory.free \
            --format=csv,noheader,nounits | awk 'NR == 1 {print $1}')"
        case "$free_mib" in
            ''|*[!0-9]*) ;;
            *)
                if test "$free_mib" -ge "$GPU_MIN_FREE_MIB"; then
                    return
                fi
                ;;
        esac
        echo "GPU $GPU_INDEX has ${free_mib:-unknown} MiB free; waiting for ${GPU_MIN_FREE_MIB} MiB." >&2
        sleep "$GPU_WAIT_SECONDS"
    done
}

evaluate() {
    local config="$1"
    local checkpoint="$2"
    local work_dir="$3"
    wait_for_gpu
    run_python tools/test.py "$config" "$checkpoint" --work-dir "$work_dir" \
        --evidence-provenance \
        --cfg-options \
        "test_dataloader.dataset.dataset.ann_file=$DEVELOPMENT_ANN" \
        "test_evaluator.ann_file=$DEVELOPMENT_ANN"
}

cd "$REPO_ROOT"

# Fail before GPU work if metric parsing or diagnostic provenance validation
# is inconsistent with the report that will authorize the final protocol.
run_python -m pytest -q \
    tests/test_tessera_pan_contracts.py \
    tests/test_tessera_replacement_diagnostics.py \
    tests/test_tessera_smoke_metrics.py

# GPU work is serial by construction. This diagnostic is reusable because it
# uses development2 only; audit3 remains reserved for the final fixed protocol.
evaluate "$REPVL_CONFIG" "$OFFICIAL_CKPT" "$OUT_ROOT/development2_initial_repvl"
evaluate "$REPVL_CONFIG" "$REPVL_CKPT" "$OUT_ROOT/development2_repvl_4k"
evaluate "$TESSERA_CONFIG" "$TESSERA_CKPT" "$OUT_ROOT/development2_tessera_4k"
run_python tools/audit_tessera_replacement_diagnostics.py \
    --initial "$OUT_ROOT/development2_initial_repvl" \
    --repvl-4k "$OUT_ROOT/development2_repvl_4k" \
    --tessera-4k "$OUT_ROOT/development2_tessera_4k" \
    --expected-annotation "$DEVELOPMENT_ANN" \
    --initial-checkpoint "$OFFICIAL_CKPT" \
    --repvl-checkpoint "$REPVL_CKPT" \
    --tessera-checkpoint "$TESSERA_CKPT" \
    --repvl-config "$REPVL_CONFIG" \
    --tessera-config "$TESSERA_CONFIG" \
    --output "$OUT_ROOT/diagnostic_development2.json"

echo "development2 diagnostic complete: $OUT_ROOT"
