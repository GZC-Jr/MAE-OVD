#!/usr/bin/env bash
# Execute the pre-registered multi-seed Objects365/LVIS TesseraPAN protocol.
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

MAX_ITERS=10000
SEEDS=(3407 3408 3409)
OUT_ROOT="${OUT_ROOT:-$REPO_ROOT/work_dirs/tessera_pan_replacement_final}"
MANIFEST="$OUT_ROOT/protocol_manifest.json"
FINAL_AUDIT_LOCK="$OUT_ROOT/final_audits_consumed.lock"
DIAGNOSTIC_REPORT="$REPO_ROOT/work_dirs/tessera_pan_replacement_diagnostics/diagnostic_development2.json"
OFFICIAL_CKPT="$YOLOW_ROOT/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth"

DEVELOPMENT2_ANN="$REPO_ROOT/data/tessera_pan_replacement_v1val/development2_annotations.json"
AUDIT3_ANN="$REPO_ROOT/data/tessera_pan_replacement_v1val/audit3_annotations.json"
AUDIT3_CONSUMED_MARKER="$REPO_ROOT/data/tessera_pan_replacement_v1val/audit3_consumed.json"
OBJ365_REPVL_CONFIG="$REPO_ROOT/configs/tessera_pan/repvl_pan_obj365_replacement_frozen_10k.py"
OBJ365_TESSERA_CONFIG="$REPO_ROOT/configs/tessera_pan/tessera_pan_obj365_replacement_frozen_10k.py"

LVIS_ROOT="/mnt/sdd/DuskDataSet/Train_dataset/LVIS"
LVIS_TRAIN_ANN="$LVIS_ROOT/annotations/lvis_v1_train.json"
LVIS_MINIVAL_ANN="$LVIS_ROOT/lvis_v1_minival_inserted_image_name.json"
LVIS_CLASS_TEXT="$YOLOW_ROOT/data/texts/lvis_v1_class_texts.json"
LVIS_REPVL_CONFIG="$REPO_ROOT/configs/tessera_pan/repvl_pan_lvis_replacement_frozen_10k.py"
LVIS_TESSERA_CONFIG="$REPO_ROOT/configs/tessera_pan/tessera_pan_lvis_replacement_frozen_10k.py"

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

train_arm() {
    local config="$1"
    local work_dir="$2"
    local checkpoint="$3"
    local seed="$4"
    if test -f "$checkpoint"; then
        return
    fi
    wait_for_gpu
    if test -f "$work_dir/last_checkpoint"; then
        run_python tools/train.py "$config" --work-dir "$work_dir" --resume auto \
            --cfg-options "randomness.seed=$seed"
    else
        run_python tools/train.py "$config" --work-dir "$work_dir" \
            --cfg-options "randomness.seed=$seed"
    fi
    test -f "$checkpoint"
}

audit_checkpoint() {
    local seed_root="$1"
    local repvl_checkpoint="$2"
    local tessera_checkpoint="$3"
    run_python tools/audit_tessera_checkpoints.py \
        --reference "$OFFICIAL_CKPT" \
        --repvl "$repvl_checkpoint" \
        --tessera "$tessera_checkpoint" \
        --output "$seed_root/checkpoint_audit.json"
}

evaluate_objects365_audit3() {
    local config="$1"
    local checkpoint="$2"
    local work_dir="$3"
    wait_for_gpu
    run_python tools/test.py "$config" "$checkpoint" --work-dir "$work_dir" \
        --evidence-provenance \
        --cfg-options \
        "test_dataloader.dataset.dataset.ann_file=$AUDIT3_ANN" \
        "test_evaluator.ann_file=$AUDIT3_ANN"
}

evaluate_lvis_minival() {
    local config="$1"
    local checkpoint="$2"
    local work_dir="$3"
    wait_for_gpu
    run_python tools/test.py "$config" "$checkpoint" --work-dir "$work_dir" \
        --evidence-provenance \
        --cfg-options \
        "test_dataloader.dataset.dataset.ann_file=$LVIS_MINIVAL_ANN" \
        "test_evaluator.ann_file=$LVIS_MINIVAL_ANN"
}

cd "$REPO_ROOT"
for required in \
    "$DEVELOPMENT2_ANN" "$AUDIT3_ANN" \
    "$LVIS_TRAIN_ANN" "$LVIS_MINIVAL_ANN" "$LVIS_CLASS_TEXT" \
    "$OFFICIAL_CKPT" "$OBJ365_REPVL_CONFIG" "$OBJ365_TESSERA_CONFIG" \
    "$LVIS_REPVL_CONFIG" "$LVIS_TESSERA_CONFIG"; do
    test -f "$required"
done
if test -f "$AUDIT3_CONSUMED_MARKER"; then
    echo "Objects365 audit3 has already been consumed; register a fresh held-out split before launching the final protocol." >&2
    exit 2
fi
test -x "$PYTHON_BIN"
test -f "$DIAGNOSTIC_REPORT"
if test -e "$FINAL_AUDIT_LOCK"; then
    echo "final audits are already marked consumed: $FINAL_AUDIT_LOCK" >&2
    exit 2
fi

assert_final_outputs_absent() {
    local path
    local seed
    for path in \
        "$OUT_ROOT/objects365/eval_audit3_initial_repvl" \
        "$OUT_ROOT/lvis/eval_minival_initial_repvl" \
        "$OUT_ROOT/metric_objects365_audit3_final.json" \
        "$OUT_ROOT/metric_lvis_minival_final.json" \
        "$OUT_ROOT/final_replacement_evidence.json"; do
        if test -e "$path"; then
            echo "refusing to mix an existing final-audit output: $path" >&2
            exit 2
        fi
    done
    for seed in "${SEEDS[@]}"; do
        for path in \
            "$OUT_ROOT/objects365/eval_audit3_seed_${seed}_repvl" \
            "$OUT_ROOT/objects365/eval_audit3_seed_${seed}_tessera" \
            "$OUT_ROOT/lvis/eval_minival_seed_${seed}_repvl" \
            "$OUT_ROOT/lvis/eval_minival_seed_${seed}_tessera"; do
            if test -e "$path"; then
                echo "refusing to mix an existing final-audit output: $path" >&2
                exit 2
            fi
        done
    done
}
assert_final_outputs_absent

# These checks may validate annotation structure, but never run model inference
# or compute a metric on either final audit split.
run_python -m pytest -q \
    tests/test_freeze_batch_norm.py \
    tests/test_tessera_pan_contracts.py \
    tests/test_tessera_pan_trainability.py \
    tests/test_tessera_replacement_data.py \
    tests/test_tessera_replacement_diagnostics.py \
    tests/test_tessera_replacement_manifest.py \
    tests/test_tessera_replacement_protocol.py \
    tests/test_tessera_replacement_final.py \
    tests/test_tessera_smoke_metrics.py \
    tests/test_tessera_checkpoint_audit.py
run_python tests/validate_tessera_pan.py
run_python tools/validate_tessera_replacement_protocol.py
run_python tools/audit_tessera_replacement_diagnostics.py \
    --validate-report "$DIAGNOSTIC_REPORT"

if test -f "$MANIFEST"; then
    run_python tools/pre_register_tessera_replacement.py \
        --output "$MANIFEST" --verify
else
    run_python tools/pre_register_tessera_replacement.py \
        --output "$MANIFEST" --output-root "$OUT_ROOT" \
        --diagnostic-report "$DIAGNOSTIC_REPORT" \
        --seeds "${SEEDS[@]}" --max-iters "$MAX_ITERS"
fi

# GPU use remains serial. Existing jobs are never signalled or terminated.
for seed in "${SEEDS[@]}"; do
    seed_root="$OUT_ROOT/objects365/seed_$seed"
    repvl_dir="$seed_root/repvl_pan"
    tessera_dir="$seed_root/tessera_pan"
    repvl_checkpoint="$repvl_dir/iter_$MAX_ITERS.pth"
    tessera_checkpoint="$tessera_dir/iter_$MAX_ITERS.pth"

    train_arm "$OBJ365_REPVL_CONFIG" "$repvl_dir" "$repvl_checkpoint" "$seed"
    train_arm "$OBJ365_TESSERA_CONFIG" "$tessera_dir" "$tessera_checkpoint" "$seed"
    test -f "$repvl_dir/batch_norm_freeze.json"
    test -f "$tessera_dir/batch_norm_freeze.json"
    test -f "$tessera_dir/tessera_trainability.json"
    audit_checkpoint "$seed_root" "$repvl_checkpoint" "$tessera_checkpoint"
done

for seed in "${SEEDS[@]}"; do
    seed_root="$OUT_ROOT/lvis/seed_$seed"
    repvl_dir="$seed_root/repvl_pan"
    tessera_dir="$seed_root/tessera_pan"
    repvl_checkpoint="$repvl_dir/iter_$MAX_ITERS.pth"
    tessera_checkpoint="$tessera_dir/iter_$MAX_ITERS.pth"

    train_arm "$LVIS_REPVL_CONFIG" "$repvl_dir" "$repvl_checkpoint" "$seed"
    train_arm "$LVIS_TESSERA_CONFIG" "$tessera_dir" "$tessera_checkpoint" "$seed"
    test -f "$repvl_dir/batch_norm_freeze.json"
    test -f "$tessera_dir/batch_norm_freeze.json"
    test -f "$tessera_dir/tessera_trainability.json"
    audit_checkpoint "$seed_root" "$repvl_checkpoint" "$tessera_checkpoint"
done

run_python tools/pre_register_tessera_replacement.py \
    --output "$MANIFEST" --verify --require-checkpoints
run_python tools/audit_tessera_replacement_final.py \
    --manifest "$MANIFEST" --validate-training-only

# Both benchmarks use final configs and the first registered seed, but neither
# can load a final evaluation annotation before the irreversible audit lock.
BENCHMARK_SEED="${SEEDS[0]}"
wait_for_gpu
run_python tools/benchmark_tessera_pan_forward.py \
    --repvl-config "$OBJ365_REPVL_CONFIG" \
    --repvl-checkpoint "$OUT_ROOT/objects365/seed_$BENCHMARK_SEED/repvl_pan/iter_$MAX_ITERS.pth" \
    --tessera-config "$OBJ365_TESSERA_CONFIG" \
    --tessera-checkpoint "$OUT_ROOT/objects365/seed_$BENCHMARK_SEED/tessera_pan/iter_$MAX_ITERS.pth" \
    --annotation "$DEVELOPMENT2_ANN" \
    --forbidden-annotation "$AUDIT3_ANN" \
    --output "$OUT_ROOT/forward_benchmark_objects365_development2.json"
wait_for_gpu
run_python tools/benchmark_tessera_pan_forward.py \
    --repvl-config "$LVIS_REPVL_CONFIG" \
    --repvl-checkpoint "$OUT_ROOT/lvis/seed_$BENCHMARK_SEED/repvl_pan/iter_$MAX_ITERS.pth" \
    --tessera-config "$LVIS_TESSERA_CONFIG" \
    --tessera-checkpoint "$OUT_ROOT/lvis/seed_$BENCHMARK_SEED/tessera_pan/iter_$MAX_ITERS.pth" \
    --annotation "$LVIS_TRAIN_ANN" \
    --forbidden-annotation "$LVIS_MINIVAL_ANN" \
    --output "$OUT_ROOT/forward_benchmark_lvis_train.json"

# The shared lock is the irreversible boundary for both final audits. Never
# remove it or rerun either evaluation phase after a partial failure.
assert_final_outputs_absent
if ! mkdir "$FINAL_AUDIT_LOCK"; then
    echo "final audits are already marked consumed: $FINAL_AUDIT_LOCK" >&2
    exit 2
fi

evaluate_objects365_audit3 "$OBJ365_REPVL_CONFIG" "$OFFICIAL_CKPT" \
    "$OUT_ROOT/objects365/eval_audit3_initial_repvl"
for seed in "${SEEDS[@]}"; do
    evaluate_objects365_audit3 "$OBJ365_REPVL_CONFIG" \
        "$OUT_ROOT/objects365/seed_$seed/repvl_pan/iter_$MAX_ITERS.pth" \
        "$OUT_ROOT/objects365/eval_audit3_seed_${seed}_repvl"
    evaluate_objects365_audit3 "$OBJ365_TESSERA_CONFIG" \
        "$OUT_ROOT/objects365/seed_$seed/tessera_pan/iter_$MAX_ITERS.pth" \
        "$OUT_ROOT/objects365/eval_audit3_seed_${seed}_tessera"
done

evaluate_lvis_minival "$LVIS_REPVL_CONFIG" "$OFFICIAL_CKPT" \
    "$OUT_ROOT/lvis/eval_minival_initial_repvl"
for seed in "${SEEDS[@]}"; do
    evaluate_lvis_minival "$LVIS_REPVL_CONFIG" \
        "$OUT_ROOT/lvis/seed_$seed/repvl_pan/iter_$MAX_ITERS.pth" \
        "$OUT_ROOT/lvis/eval_minival_seed_${seed}_repvl"
    evaluate_lvis_minival "$LVIS_TESSERA_CONFIG" \
        "$OUT_ROOT/lvis/seed_$seed/tessera_pan/iter_$MAX_ITERS.pth" \
        "$OUT_ROOT/lvis/eval_minival_seed_${seed}_tessera"
done

objects365_metric_args=(
    --metric-profile coco
    --initial "$OUT_ROOT/objects365/eval_audit3_initial_repvl"
    --output "$OUT_ROOT/metric_objects365_audit3_final.json"
)
lvis_metric_args=(
    --metric-profile lvis
    --initial "$OUT_ROOT/lvis/eval_minival_initial_repvl"
    --output "$OUT_ROOT/metric_lvis_minival_final.json"
)
for seed in "${SEEDS[@]}"; do
    objects365_metric_args+=(
        --seed-run "$seed"
        "$OUT_ROOT/objects365/eval_audit3_seed_${seed}_repvl"
        "$OUT_ROOT/objects365/eval_audit3_seed_${seed}_tessera"
    )
    lvis_metric_args+=(
        --seed-run "$seed"
        "$OUT_ROOT/lvis/eval_minival_seed_${seed}_repvl"
        "$OUT_ROOT/lvis/eval_minival_seed_${seed}_tessera"
    )
done
run_python tools/audit_tessera_smoke_metrics.py "${objects365_metric_args[@]}"
run_python tools/audit_tessera_smoke_metrics.py "${lvis_metric_args[@]}"

run_python tools/audit_tessera_replacement_final.py \
    --manifest "$MANIFEST" \
    --objects365-metrics "$OUT_ROOT/metric_objects365_audit3_final.json" \
    --lvis-metrics "$OUT_ROOT/metric_lvis_minival_final.json" \
    --objects365-forward "$OUT_ROOT/forward_benchmark_objects365_development2.json" \
    --lvis-forward "$OUT_ROOT/forward_benchmark_lvis_train.json" \
    --output "$OUT_ROOT/final_replacement_evidence.json" \
    --fail-on-rejection

echo "Final Objects365/LVIS TesseraPAN replacement protocol complete: $OUT_ROOT"
