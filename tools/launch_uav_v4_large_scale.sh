#!/usr/bin/env bash
set -u

# 获取 GZC_ROOT：优先环境变量，否则从脚本位置推断
if [[ -z "${GZC_ROOT:-}" ]]; then
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    GZC_ROOT="$(cd "${SCRIPT_DIR}/../../../../" && pwd)"
    export GZC_ROOT
fi

WORKSPACE_CODE="${GZC_ROOT}/workspace/code"
MAE_ROOT="${WORKSPACE_CODE}/MAE-OVD"
PYTHON_BIN="${PYTHON_BIN:-/home/user/.conda/envs/ptt/bin/python}"
PYTHONPATH_VALUE="${MAE_ROOT}:${WORKSPACE_CODE}/YOLO-World:${WORKSPACE_CODE}/YOLO-World/third_party/mmyolo:${WORKSPACE_CODE}/YOLO-World/third_party/mmdet"
export MAE_ROOT PYTHON_BIN PYTHONPATH_VALUE

WEB_ROOT="${MAE_ROOT}/work_dirs/uav_ovd/webuav_large_scale_tessera_pan_lvis_v4"
WEB_TRAIN_ROOT="${WEB_ROOT}/debug_start"
WEB_SNAPSHOT_ROOT="${WEB_ROOT}/checkpoint_snapshots"
WEB_EVAL_ROOT="${WEB_ROOT}/checkpoint_evals"
WEB_TEST_CONFIG="${MAE_ROOT}/configs/tessera_pan/tessera_pan_webuav_detection_high_entity_test_v4.py"

ANTI_ROOT="${MAE_ROOT}/work_dirs/uav_ovd/anti_uav_large_scale_tessera_pan_lvis_v4"
ANTI_TRAIN_ROOT="${ANTI_ROOT}/finetune"
ANTI_SNAPSHOT_ROOT="${ANTI_ROOT}/checkpoint_snapshots"
ANTI_EVAL_ROOT="${ANTI_ROOT}/checkpoint_evals"
ANTI_TEST_CONFIG="${MAE_ROOT}/configs/tessera_pan/tessera_pan_anti_uav_detection_v4.py"
ANTI_TRAIN_CONFIG="${MAE_ROOT}/configs/tessera_pan/tessera_pan_anti_uav_detection_full_adapt_v4.py"
ANTI_BASELINE_ROOT="${ANTI_ROOT}/baseline_2048"
export ANTI_TRAIN_CONFIG

launch_snapshot_monitor() {
    local name="$1"
    local train_root="$2"
    local snapshot_root="$3"
    local last_iter="$4"
    local log_path="$5"
    local process_log="${log_path%.log}_process.log"
    mkdir -p "${snapshot_root}"
    nohup bash -c '
        set -u
        train_root="$1"
        snapshot_root="$2"
        last_iter="$3"
        log_path="$4"
        for n in $(seq 10000 10000 "$last_iter"); do
            src="${train_root}/iter_${n}.pth"
            dst="${snapshot_root}/iter_${n}.pth"
            while [ ! -f "$src" ]; do sleep 30; done
            while [ ! -f "${train_root}/last_checkpoint" ] || ! grep -q "iter_${n}\\.pth" "${train_root}/last_checkpoint"; do sleep 10; done
            previous=-1
            while :; do
                current=$(stat -c %s "$src" 2>/dev/null || printf 0)
                if [ "$current" -gt 0 ] && [ "$current" = "$previous" ]; then break; fi
                previous="$current"
                sleep 10
            done
            temporary="${dst}.tmp.$$"
            cp -p "$src" "$temporary" && mv -f "$temporary" "$dst"
            printf "%s snapshot iter_%s.pth size=%s\\n" "$(date -Is)" "$n" "$current" >> "$log_path"
        done
    ' "$name" "$train_root" "$snapshot_root" "$last_iter" "$log_path" >"${process_log}" 2>&1 < /dev/null &
    printf '%s\n' "$!"
}

launch_eval_monitor() {
    local name="$1"
    local snapshot_root="$2"
    local eval_root="$3"
    local test_config="$4"
    local last_iter="$5"
    local gpu="$6"
    local log_path="$7"
    local process_log="${log_path%.log}_process.log"
    mkdir -p "${eval_root}"
    nohup bash -c '
        set -u
        snapshot_root="$1"
        eval_root="$2"
        test_config="$3"
        last_iter="$4"
        gpu="$5"
        log_path="$6"
        for n in $(seq 10000 10000 "$last_iter"); do
            src="${snapshot_root}/iter_${n}.pth"
            output_root="${eval_root}/iter_${n}"
            while [ ! -f "$src" ]; do sleep 30; done
            metrics_path="${output_root}/metrics.json"
            if [ -f "$metrics_path" ]; then continue; fi
            mkdir -p "$output_root"
            printf "%s evaluating iter_%s.pth\\n" "$(date -Is)" "$n" >> "$log_path"
            PYTHONPATH="$PYTHONPATH_VALUE" CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" \
                "${MAE_ROOT}/tools/test.py" "$test_config" "$src" \
                --work-dir "$output_root" --evidence-provenance >> "$log_path" 2>&1
            status=$?
            metric=$(find "$output_root" -type f -name "*.json" -printf "%T@ %p\\n" 2>/dev/null | sort -nr | awk "NR==1 {print \\$2}")
            if [ "$status" -eq 0 ] && [ -n "$metric" ] && [ -f "$metric" ]; then
                cp -p "$metric" "$metrics_path"
            fi
            printf "%s iter_%s status=%s metrics=%s\\n" "$(date -Is)" "$n" "$status" "${metric:-missing}" >> "$log_path"
        done
    ' "$name" "$snapshot_root" "$eval_root" "$test_config" "$last_iter" "$gpu" "$log_path" >"${process_log}" 2>&1 < /dev/null &
    printf '%s\n' "$!"
}

launch_anti_train_gate() {
    local process_log="${ANTI_ROOT}/baseline_gate_process.log"
    mkdir -p "${ANTI_ROOT}"
    nohup bash -c '
        set -u
        baseline_root="$1"
        train_root="$2"
        log_path="$3"
        while :; do
            baseline=$(find "$baseline_root" -type f -name "*.json" -print 2>/dev/null | sort | tail -n 1)
            if [ -n "$baseline" ]; then
                if result=$("$PYTHON_BIN" -c '\''import json, sys; p=json.load(open(sys.argv[1])); m=float(p.get("coco/bbox_mAP", -1)); a=float(p.get("coco/bbox_mAP_50", -1)); print(m, a, int(m >= 0.05 and a >= 0.08))'\'' "$baseline" 2>/dev/null); then
                    set -- $result
                    map_value="$1"
                    ap50_value="$2"
                    gate="$3"
                    printf "%s baseline=%s mAP=%s AP50=%s gate=%s\\n" "$(date -Is)" "$baseline" "$map_value" "$ap50_value" "$gate" >> "$log_path"
                    if [ "$gate" = 1 ]; then break; fi
                    printf "%s baseline gate failed; training not launched\\n" "$(date -Is)" >> "$log_path"
                    exit 20
                fi
            fi
            sleep 30
        done
        mkdir -p "$train_root"
        cd "$MAE_ROOT"
        printf "%s launching Anti-UAV v4 training\\n" "$(date -Is)" >> "$log_path"
        CUDA_VISIBLE_DEVICES=2 PYTHONPATH="$PYTHONPATH_VALUE" "$PYTHON_BIN" \
            tools/train.py "$ANTI_TRAIN_CONFIG" --work-dir "$train_root" --amp >> "$log_path" 2>&1
        status=$?
        printf "%s Anti-UAV v4 training exit=%s\\n" "$(date -Is)" "$status" >> "$log_path"
    ' anti-v4-baseline-gate "$ANTI_BASELINE_ROOT" "$ANTI_TRAIN_ROOT" "${ANTI_ROOT}/launch_v4.log" >"${process_log}" 2>&1 < /dev/null &
    printf '%s\n' "$!"
}

mkdir -p "$WEB_ROOT" "$ANTI_ROOT"
web_snapshot_pid=$(launch_snapshot_monitor web-v4 "$WEB_TRAIN_ROOT" "$WEB_SNAPSHOT_ROOT" 240000 "${WEB_ROOT}/checkpoint_snapshot_monitor.log")
web_eval_pid=$(launch_eval_monitor web-v4 "$WEB_SNAPSHOT_ROOT" "$WEB_EVAL_ROOT" "$WEB_TEST_CONFIG" 240000 0 "${WEB_ROOT}/eval_monitor.log")
anti_snapshot_pid=$(launch_snapshot_monitor anti-v4 "$ANTI_TRAIN_ROOT" "$ANTI_SNAPSHOT_ROOT" 160000 "${ANTI_ROOT}/checkpoint_snapshot_monitor.log")
anti_eval_pid=$(launch_eval_monitor anti-v4 "$ANTI_SNAPSHOT_ROOT" "$ANTI_EVAL_ROOT" "$ANTI_TEST_CONFIG" 160000 2 "${ANTI_ROOT}/eval_monitor.log")
anti_train_gate_pid=$(launch_anti_train_gate)

printf 'web_snapshot_pid=%s\n' "$web_snapshot_pid"
printf 'web_eval_pid=%s\n' "$web_eval_pid"
printf 'anti_snapshot_pid=%s\n' "$anti_snapshot_pid"
printf 'anti_eval_pid=%s\n' "$anti_eval_pid"
printf 'anti_train_gate_pid=%s\n' "$anti_train_gate_pid"
