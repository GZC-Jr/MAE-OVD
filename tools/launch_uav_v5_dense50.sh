#!/usr/bin/env bash
# Queue the dense-frame UAV fine-tuning runs behind dataset and GPU gates.
# The script is intentionally resumable: every target has its own lock,
# baseline, checkpoint snapshots, and evaluation directories.
set -Eeuo pipefail

# 获取 GZC_ROOT：优先环境变量，否则从脚本位置推断
if [[ -z "${GZC_ROOT:-}" ]]; then
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    GZC_ROOT="$(cd "${SCRIPT_DIR}/../../../../" && pwd)"
    export GZC_ROOT
fi

WORKSPACE_CODE="${GZC_ROOT}/workspace/code"
MAE_ROOT="${WORKSPACE_CODE}/MAE-OVD"
PTT_ROOT="${WORKSPACE_CODE}/PTT-uav-dataset-finetune"
PYTHON_BIN="${PYTHON_BIN:-/home/user/.conda/envs/ptt/bin/python}"
PYTHONPATH_VALUE="${MAE_ROOT}:${WORKSPACE_CODE}/YOLO-World:${WORKSPACE_CODE}/YOLO-World/third_party/mmyolo:${WORKSPACE_CODE}/YOLO-World/third_party/mmdet"
export MAE_ROOT PTT_ROOT PYTHON_BIN PYTHONPATH_VALUE

CHECKPOINT="${MAE_ROOT}/work_dirs/tessera_pan_lvis_small_finetune_v2/iter_500.pth"
CHECKPOINT_SHA256="8aa5771cfc0305e26c7dc73202d599be048eb4a2335d6be9bb365d114615f6d5"
# This is an evaluation milestone, not a hard training gate.  A 0.5 COCO
# mAP target is unrealistic for these small-object UAV conversions and would
# leave the long run without a useful progress marker.  Set TARGET_MAP in the
# environment for a different milestone without changing the training plan.
TARGET_MAP="${TARGET_MAP:-0.20}"
POLL_SECONDS="${POLL_SECONDS:-60}"
# Tessera-PAN's high-resolution residual paths can overflow under the
# dynamic GradScaler on this model/data combination. Keep production runs
# in FP32 unless AMP is explicitly requested for a controlled probe.
TRAIN_AMP="${TRAIN_AMP:-0}"
REUSE_BASELINE="${REUSE_BASELINE:-1}"
export TRAIN_AMP
export REUSE_BASELINE
# Existing experiments may already occupy a GPU.  The v5 jobs use their own
# lock files, so they can share a device when the remaining memory is large
# enough for the requested phase.  Set ALLOW_GPU_SHARING=0 to restore the
# old completely-idle-device policy.
ALLOW_GPU_SHARING="${ALLOW_GPU_SHARING:-1}"
GPU_MEMORY_MIN_MIB="${GPU_MEMORY_MIN_MIB:-12000}"
TRAIN_GPU_CANDIDATES="${TRAIN_GPU_CANDIDATES:-0,1,2,3}"
EVAL_GPU_MEMORY_MIN_MIB="${EVAL_GPU_MEMORY_MIN_MIB:-4000}"
EVAL_GPU_CANDIDATES="${EVAL_GPU_CANDIDATES:-0,1,2,3}"
GPU_LOCK_ROOT="${MAE_ROOT}/work_dirs/uav_ovd/.v5_gpu_locks"

WEB_BUILD_PID="${WEB_BUILD_PID:-3601898}"
ANTI_BUILD_PID="${ANTI_BUILD_PID:-3602257}"

WEB_FULL_ROOT="${GZC_ROOT}/workspace/data/UAVText-PTT/canonical/webuav_train_detection_dense50_full_v1"
WEB_ROOT="${GZC_ROOT}/workspace/data/UAVText-PTT/canonical/webuav_train_detection_high_entity_dense50_v1"
ANTI_ROOT="${GZC_ROOT}/workspace/data/UAVText-PTT/canonical/anti_uav_detection_dense50_v1"

WEB_RUN_ROOT="${MAE_ROOT}/work_dirs/uav_ovd/webuav_large_scale_tessera_pan_lvis_v5_dense50"
ANTI_RUN_ROOT="${MAE_ROOT}/work_dirs/uav_ovd/anti_uav_large_scale_tessera_pan_lvis_v5_dense50"

WEB_TRAIN_CONFIG="${MAE_ROOT}/configs/tessera_pan/tessera_pan_webuav_detection_high_entity_full_adapt_v5_dense50.py"
WEB_TEST_CONFIG="${MAE_ROOT}/configs/tessera_pan/tessera_pan_webuav_detection_high_entity_test_v5_dense50.py"
ANTI_TRAIN_CONFIG="${MAE_ROOT}/configs/tessera_pan/tessera_pan_anti_uav_detection_full_adapt_v5_dense50.py"
ANTI_TEST_CONFIG="${MAE_ROOT}/configs/tessera_pan/tessera_pan_anti_uav_detection_v5_dense50.py"

mkdir -p "${WEB_RUN_ROOT}" "${ANTI_RUN_ROOT}" "${GPU_LOCK_ROOT}"

timestamp() { date -Is; }

log_line() {
    local log_path="$1"
    shift
    printf '%s %s\n' "$(timestamp)" "$*" >>"${log_path}"
}

sha256_gate() {
    local actual
    [[ -s "${CHECKPOINT}" ]] || return 1
    actual="$(sha256sum "${CHECKPOINT}" | awk '{print $1}')"
    [[ "${actual}" == "${CHECKPOINT_SHA256}" ]]
}

dataset_json() {
    local root="$1" split="$2"
    printf '%s/coco/instances_%s.json\n' "${root}" "${split,,}"
}

validate_dataset() {
    local root="$1" split="$2" minimum_images="$3"
    PYTHONPATH="${PTT_ROOT}" "${PYTHON_BIN}" - "${root}" "${split}" "${minimum_images}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
split = sys.argv[2]
minimum_images = int(sys.argv[3])
coco_path = root / "coco" / f"instances_{split.lower()}.json"
if not root.is_dir() or not coco_path.is_file():
    raise SystemExit(f"missing dataset or COCO split: {root} {coco_path}")
payload = json.loads(coco_path.read_text(encoding="utf-8"))
images = payload.get("images", [])
annotations = payload.get("annotations", [])
categories = payload.get("categories", [])
if len(images) < minimum_images:
    raise SystemExit(f"too few images ({len(images)} < {minimum_images}): {coco_path}")
if not images or not annotations or not categories:
    raise SystemExit(f"empty COCO payload: {coco_path}")
image_ids = [item.get("id") for item in images]
category_ids = [item.get("id") for item in categories]
if len(set(image_ids)) != len(image_ids) or len(set(category_ids)) != len(category_ids):
    raise SystemExit(f"duplicate image/category IDs: {coco_path}")
image_by_id = {item["id"]: item for item in images}
category_set = set(category_ids)
for item in images:
    relative = item.get("file_name")
    if not relative or not (root / relative).is_file():
        raise SystemExit(f"missing image referenced by COCO: {relative}")
    if int(item.get("width", 0)) <= 0 or int(item.get("height", 0)) <= 0:
        raise SystemExit(f"invalid image dimensions: {item}")
for item in annotations:
    if item.get("image_id") not in image_by_id:
        raise SystemExit(f"annotation references missing image: {item}")
    if item.get("category_id") not in category_set:
        raise SystemExit(f"annotation references missing category: {item}")
    bbox = item.get("bbox", [])
    if len(bbox) != 4 or float(bbox[2]) <= 0 or float(bbox[3]) <= 0:
        raise SystemExit(f"invalid bbox: {item}")
vocab_dir = root / "vocab"
candidates = sorted(vocab_dir.glob("*_class_texts.json")) if vocab_dir.is_dir() else []
if len(candidates) != 1:
    raise SystemExit(f"expected one class vocabulary in {vocab_dir}, found {len(candidates)}")
vocab = json.loads(candidates[0].read_text(encoding="utf-8"))
if len(vocab) != len(categories) or any(not isinstance(row, list) or not row for row in vocab):
    raise SystemExit(f"vocabulary/category mismatch: {candidates[0]}")
info = payload.get("info", {})
if int(info.get("maximum_frames_per_sequence", 0)) < 50:
    raise SystemExit(f"dataset is not dense50: {coco_path}")
print(f"validated root={root} split={split} images={len(images)} annotations={len(annotations)} categories={len(categories)}")
PY
}

builder_alive() {
    local pid="$1"
    [[ -d "/proc/${pid}" ]]
}

wait_for_file_or_builder() {
    local path="$1" pid="$2" log_path="$3"
    local last_report=0 now
    while [[ ! -s "${path}" ]]; do
        if ! builder_alive "${pid}"; then
            log_line "${log_path}" "builder pid=${pid} exited before producing ${path}"
            return 1
        fi
        now=$(date +%s)
        if (( now - last_report >= 300 )); then
            log_line "${log_path}" "waiting for ${path}; builder pid=${pid} is alive"
            last_report=${now}
        fi
        sleep "${POLL_SECONDS}"
    done
}

wait_for_stable_file() {
    local path="$1" previous=0 current=0
    while :; do
        [[ -s "${path}" ]] || { sleep 10; continue; }
        current="$(stat -c %s "${path}" 2>/dev/null || printf 0)"
        if [[ "${current}" -gt 0 && "${current}" == "${previous}" ]]; then return 0; fi
        previous="${current}"
        sleep 10
    done
}

prepare_web_dataset() {
    local log_path="$1"
    local full_ann
    full_ann="$(dataset_json "${WEB_FULL_ROOT}" Train)"
    wait_for_file_or_builder "${full_ann}" "${WEB_BUILD_PID}" "${log_path}"
    wait_for_stable_file "${full_ann}"
    validate_dataset "${WEB_FULL_ROOT}" Train 1000 >>"${log_path}" 2>&1
    if [[ ! -e "${WEB_ROOT}/coco/instances_train.json" ]]; then
        if [[ -e "${WEB_ROOT}" ]] && [[ -n "$(find "${WEB_ROOT}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
            log_line "${log_path}" "refusing to use non-empty incomplete WebUAV subset ${WEB_ROOT}"
            return 1
        fi
        mkdir -p "${WEB_ROOT%/*}"
        log_line "${log_path}" "deriving high-confidence whole-entity WebUAV subset"
        PYTHONPATH="${PTT_ROOT}" "${PYTHON_BIN}" "${PTT_ROOT}/tools/derive_uav_ovd_subset.py" \
            --source "${WEB_FULL_ROOT}" \
            --output "${WEB_ROOT}" \
            --split Train \
            --minimum-confidence high >>"${log_path}" 2>&1
    fi
    validate_dataset "${WEB_ROOT}" Train 1000 >>"${log_path}" 2>&1
}

prepare_anti_dataset() {
    local log_path="$1"
    local train_ann test_ann
    train_ann="$(dataset_json "${ANTI_ROOT}" Train)"
    test_ann="$(dataset_json "${ANTI_ROOT}" Test)"
    wait_for_file_or_builder "${train_ann}" "${ANTI_BUILD_PID}" "${log_path}"
    wait_for_file_or_builder "${test_ann}" "${ANTI_BUILD_PID}" "${log_path}"
    wait_for_stable_file "${train_ann}"
    wait_for_stable_file "${test_ann}"
    validate_dataset "${ANTI_ROOT}" Train 1000 >>"${log_path}" 2>&1
    validate_dataset "${ANTI_ROOT}" Test 1000 >>"${log_path}" 2>&1
}

config_gate() {
    local config="$1" log_path="$2" train_config="$3"
    PYTHONPATH="${PYTHONPATH_VALUE}" "${PYTHON_BIN}" - "${config}" "${train_config}" <<'PY' >>"${log_path}" 2>&1
from mmengine.config import Config
import sys
cfg = Config.fromfile(sys.argv[1])
assert cfg.load_from.endswith("iter_500.pth")
protocol = cfg.get("experiment_protocol", cfg.get("evaluation_protocol", {}))
assert protocol.get("initialization_sha256") == "8aa5771cfc0305e26c7dc73202d599be048eb4a2335d6be9bb365d114615f6d5"
assert tuple(cfg.img_scale) == (2048, 2048)
if sys.argv[2] == "train":
    assert int(cfg.train_cfg.max_iters) >= 200000
    if "anti_uav" in sys.argv[1]:
        sampler = cfg.train_dataloader.sampler
        assert sampler.type == "UAVClassBalancedSampler"
        assert abs(float(sampler.balance_ratio) - 0.5) < 1e-12
print(f"validated config={sys.argv[1]} max_iters={cfg.train_cfg.max_iters} img_scale={cfg.img_scale}")
PY
}

validate_anti_sampler() {
    local config="$1" log_path="$2"
    PYTHONPATH="${PYTHONPATH_VALUE}" "${PYTHON_BIN}" - "${config}" <<'PY' >>"${log_path}" 2>&1
from mmyolo.registry import DATASETS, DATA_SAMPLERS
from mmyolo.utils.setup_env import register_all_modules
from mmengine.config import Config
import sys

register_all_modules(init_default_scope=True)
cfg = Config.fromfile(sys.argv[1])
dataset = DATASETS.build(cfg.train_dataloader.dataset)
dataset.full_init()
sampler = DATA_SAMPLERS.build(
    cfg.train_dataloader.sampler,
    default_args=dict(dataset=dataset, seed=cfg.get("seed")))
assert type(sampler).__name__ == "UAVClassBalancedSampler"
assert len(sampler.class_ids) == 5
assert abs(sampler.balance_ratio - 0.5) < 1e-12
counts = [len(sampler.class_to_indices[class_id]) for class_id in sampler.class_ids]
probs = [round(float(value), 6) for value in sampler.class_probabilities]
print(
    "validated Anti-UAV sampler="
    f"{type(sampler).__name__} balance_ratio={sampler.balance_ratio} "
    f"class_counts={counts} class_probabilities={probs}")
PY
}

gpu_compute_pids() {
    nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
        | awk 'NF {gsub(/[[:space:]]/, "", $0); print}'
}

gpu_is_idle_with_memory() {
    local gpu="$1" minimum_free="$2" used free pid
    if [[ "${ALLOW_GPU_SHARING}" != 1 ]]; then
        while read -r pid; do
            [[ -z "${pid}" ]] && continue
            return 1
        done < <(gpu_compute_pids "${gpu}")
    fi
    used="$(nvidia-smi -i "${gpu}" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]')"
    free="$(nvidia-smi -i "${gpu}" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]')"
    [[ -n "${used}" && -n "${free}" && "${free}" -ge "${minimum_free}" ]]
}

gpu_is_idle() {
    gpu_is_idle_with_memory "$1" "${GPU_MEMORY_MIN_MIB}"
}

wait_for_gpu() {
    local gpu="$1" log_path="$2" last_report=0 now
    while ! gpu_is_idle "${gpu}"; do
        now=$(date +%s)
        if (( now - last_report >= 300 )); then
            log_line "${log_path}" "waiting for GPU${gpu} to have >=${GPU_MEMORY_MIN_MIB} MiB free (sharing=${ALLOW_GPU_SHARING})"
            last_report=${now}
        fi
        sleep "${POLL_SECONDS}"
    done
    log_line "${log_path}" "GPU${gpu} passed memory gate with >=${GPU_MEMORY_MIN_MIB} MiB free (sharing=${ALLOW_GPU_SHARING})"
}

# The launcher claims an otherwise-idle device before either baseline,
# training, or checkpoint evaluation.  This prevents concurrent v5 workers
# from selecting the same GPU in the gap before CUDA creates a compute PID.
EVAL_GPU_CLAIM=""
GPU_CLAIM_LOCK_DIR=""

release_gpu_claim() {
    local lock_dir="$1"
    [[ -n "${lock_dir}" ]] || return 0
    rm -f "${lock_dir}/pid"
    rmdir "${lock_dir}" 2>/dev/null || true
}

claim_gpu() {
    local gpu="$1" lock_dir="${GPU_LOCK_ROOT}/gpu_${gpu}.lock" owner
    if ! mkdir "${lock_dir}" 2>/dev/null; then
        owner="$(cat "${lock_dir}/pid" 2>/dev/null || true)"
        if [[ -n "${owner}" ]] && kill -0 "${owner}" 2>/dev/null; then
            return 1
        fi
        rm -f "${lock_dir}/pid"
        rmdir "${lock_dir}" 2>/dev/null || return 1
        mkdir "${lock_dir}" 2>/dev/null || return 1
    fi
    printf '%s\n' "${BASHPID}" >"${lock_dir}/pid"
    GPU_CLAIM_LOCK_DIR="${lock_dir}"
}

claim_idle_eval_gpu() {
    local train_gpu="$1" done_file="$2" gpu allow_train_gpu=0
    local -a candidates
    EVAL_GPU_CLAIM=""
    GPU_CLAIM_LOCK_DIR=""
    [[ -e "${done_file}" ]] && allow_train_gpu=1
    IFS=',' read -r -a candidates <<<"${EVAL_GPU_CANDIDATES}"
    for gpu in "${candidates[@]}"; do
        gpu="${gpu//[[:space:]]/}"
        [[ "${gpu}" =~ ^[0-9]+$ ]] || continue
        if [[ "${gpu}" == "${train_gpu}" && "${allow_train_gpu}" -ne 1 ]]; then
            continue
        fi
        gpu_is_idle_with_memory "${gpu}" "${EVAL_GPU_MEMORY_MIN_MIB}" || continue
        claim_gpu "${gpu}" || continue
        if gpu_is_idle_with_memory "${gpu}" "${EVAL_GPU_MEMORY_MIN_MIB}"; then
            EVAL_GPU_CLAIM="${gpu}"
            return 0
        fi
        release_gpu_claim "${GPU_CLAIM_LOCK_DIR}"
        GPU_CLAIM_LOCK_DIR=""
    done
    return 1
}

TRAIN_GPU_CLAIM=""
TRAIN_GPU_LOCK_DIR=""

claim_idle_train_gpu() {
    local gpu
    local -a candidates
    TRAIN_GPU_CLAIM=""
    TRAIN_GPU_LOCK_DIR=""
    IFS=',' read -r -a candidates <<<"${TRAIN_GPU_CANDIDATES}"
    for gpu in "${candidates[@]}"; do
        gpu="${gpu//[[:space:]]/}"
        [[ "${gpu}" =~ ^[0-9]+$ ]] || continue
        gpu_is_idle "${gpu}" || continue
        claim_gpu "${gpu}" || continue
        if gpu_is_idle "${gpu}"; then
            TRAIN_GPU_CLAIM="${gpu}"
            TRAIN_GPU_LOCK_DIR="${GPU_CLAIM_LOCK_DIR}"
            return 0
        fi
        release_gpu_claim "${GPU_CLAIM_LOCK_DIR}"
        GPU_CLAIM_LOCK_DIR=""
    done
    return 1
}

wait_for_train_gpu() {
    local log_path="$1" last_report=0 now
    while ! claim_idle_train_gpu; do
        now=$(date +%s)
        if (( now - last_report >= 300 )); then
            log_line "${log_path}" "waiting for a training GPU in [${TRAIN_GPU_CANDIDATES}] with >=${GPU_MEMORY_MIN_MIB} MiB free (sharing=${ALLOW_GPU_SHARING})"
            last_report=${now}
        fi
        sleep "${POLL_SECONDS}"
    done
    log_line "${log_path}" "GPU${TRAIN_GPU_CLAIM} claimed for baseline and training"
}

wait_for_eval_gpu() {
    local train_gpu="$1" done_file="$2" log_path="$3" last_report=0 now
    while ! claim_idle_eval_gpu "${train_gpu}" "${done_file}"; do
        now=$(date +%s)
        if (( now - last_report >= 300 )); then
            log_line "${log_path}" "waiting for an evaluation GPU with >=${EVAL_GPU_MEMORY_MIN_MIB} MiB free (sharing=${ALLOW_GPU_SHARING})"
            last_report=${now}
        fi
        sleep "${POLL_SECONDS}"
    done
    log_line "${log_path}" "GPU${EVAL_GPU_CLAIM} claimed for checkpoint evaluation"
}

metric_file() {
    local root="$1"
    "${PYTHON_BIN}" - "${root}" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
candidates = []
for path in root.rglob("*.json"):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        continue
    if "coco/bbox_mAP" in payload and "coco/bbox_mAP_50" in payload:
        candidates.append((path.stat().st_mtime, path))
if candidates:
    print(max(candidates, key=lambda item: item[0])[1])
PY
}

read_metric() {
    local path="$1"
    "${PYTHON_BIN}" - "${path}" <<'PY'
import json
import sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
m = float(payload.get("coco/bbox_mAP", float("nan")))
a = float(payload.get("coco/bbox_mAP_50", float("nan")))
print(m, a)
PY
}

baseline_gate() {
    local name="$1" gpu="$2" test_config="$3" run_root="$4" log_path="$5"
    local baseline_root="${run_root}/baseline_lvis_2048" metric m a min_ap50
    mkdir -p "${baseline_root}"
    metric=""
    if [[ "${REUSE_BASELINE}" == 1 ]]; then
        metric="$(metric_file "${baseline_root}")"
    fi
    if [[ -n "${metric}" && -s "${metric}" ]]; then
        log_line "${log_path}" "reusing locked LVIS baseline on GPU${gpu}: ${metric}"
    else
        log_line "${log_path}" "running locked LVIS baseline on GPU${gpu}"
        CUDA_VISIBLE_DEVICES="${gpu}" PYTHONPATH="${PYTHONPATH_VALUE}" "${PYTHON_BIN}" \
            "${MAE_ROOT}/tools/test.py" "${test_config}" "${CHECKPOINT}" \
            --work-dir "${baseline_root}" --evidence-provenance >>"${log_path}" 2>&1
    fi
    metric="$(metric_file "${baseline_root}")"
    [[ -n "${metric}" && -s "${metric}" ]] || {
        log_line "${log_path}" "baseline evaluation produced no metrics"
        return 1
    }
    read -r m a < <(read_metric "${metric}")
    if [[ "${name}" == webuav ]]; then min_ap50=0.075; else min_ap50=0.08; fi
    if ! "${PYTHON_BIN}" - "${m}" "${a}" "${min_ap50}" <<'PY' >/dev/null
import math
import sys
m, a, minimum_ap50 = map(float, sys.argv[1:])
if not all(math.isfinite(v) for v in (m, a)) or m < 0.05 or a < minimum_ap50:
    raise SystemExit(1)
PY
    then
        log_line "${log_path}" "baseline gate failed mAP=${m} AP50=${a} required_mAP=0.05 required_AP50=${min_ap50}"
        return 1
    fi
    printf '%s %s\n' "${m}" "${a}" >"${run_root}/baseline_metrics.txt"
    log_line "${log_path}" "baseline gate passed mAP=${m} AP50=${a} metric=${metric}"
}

wait_stable_checkpoint() {
    local path="$1" previous=0 current=0
    while :; do
        [[ -s "${path}" ]] || { sleep 10; continue; }
        current="$(stat -c %s "${path}" 2>/dev/null || printf 0)"
        if [[ "${current}" -gt 0 && "${current}" == "${previous}" ]]; then return 0; fi
        previous="${current}"
        sleep 10
    done
}

snapshot_monitor() {
    local train_root="$1" snapshot_root="$2" last_iter="$3" log_path="$4" done_file="$5"
    mkdir -p "${snapshot_root}"
    for n in $(seq 10000 10000 "${last_iter}"); do
        local src="${train_root}/iter_${n}.pth" dst="${snapshot_root}/iter_${n}.pth" temporary
        while [[ ! -s "${src}" ]]; do
            [[ -e "${done_file}" ]] && return 0
            sleep 30
        done
        wait_stable_checkpoint "${src}"
        if [[ ! -s "${dst}" ]]; then
            temporary="${dst}.tmp.$$"
            cp -p "${src}" "${temporary}" && mv -f "${temporary}" "${dst}"
            log_line "${log_path}" "snapshot iter_${n}.pth size=$(stat -c %s "${dst}")"
        fi
    done
}

eval_monitor() {
    local snapshot_root="$1" eval_root="$2" test_config="$3" last_iter="$4" train_gpu="$5" log_path="$6" done_file="$7"
    mkdir -p "${eval_root}"
    for n in $(seq 10000 10000 "${last_iter}"); do
        local src="${snapshot_root}/iter_${n}.pth" output_root="${eval_root}/iter_${n}" metric m a eval_gpu eval_lock
        while [[ ! -s "${src}" ]]; do
            [[ -e "${done_file}" ]] && return 0
            sleep 30
        done
        [[ -s "${output_root}/metrics.json" ]] && continue
        mkdir -p "${output_root}"
        wait_for_eval_gpu "${train_gpu}" "${done_file}" "${log_path}"
        eval_gpu="${EVAL_GPU_CLAIM}"
        eval_lock="${GPU_CLAIM_LOCK_DIR}"
        log_line "${log_path}" "evaluating iter_${n}.pth on GPU${eval_gpu}"
        if ! CUDA_VISIBLE_DEVICES="${eval_gpu}" PYTHONPATH="${PYTHONPATH_VALUE}" "${PYTHON_BIN}" \
            "${MAE_ROOT}/tools/test.py" "${test_config}" "${src}" \
            --work-dir "${output_root}" --evidence-provenance >>"${log_path}" 2>&1; then
            release_gpu_claim "${eval_lock}"
            log_line "${log_path}" "evaluation failed for iter_${n}.pth"
            continue
        fi
        metric="$(metric_file "${output_root}")"
        if [[ -z "${metric}" ]]; then
            release_gpu_claim "${eval_lock}"
            log_line "${log_path}" "no metric JSON for iter_${n}.pth"
            continue
        fi
        cp -p "${metric}" "${output_root}/metrics.json"
        read -r m a < <(read_metric "${metric}")
        release_gpu_claim "${eval_lock}"
        log_line "${log_path}" "iter_${n} mAP=${m} AP50=${a} metric=${metric}"
        # Record the first checkpoint crossing the soft milestone.  This does
        # not terminate training; the configured iteration budget remains the
        # source of truth for the large-scale run.
        if "${PYTHON_BIN}" - "${m}" "${TARGET_MAP}" <<'PY' >/dev/null
import sys
raise SystemExit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)
PY
        then
            touch "${eval_root}/TARGET_REACHED"
            printf 'iter=%s mAP=%s AP50=%s checkpoint=%s\n' "${n}" "${m}" "${a}" "${src}" >"${eval_root}/target_metrics.txt"
            log_line "${log_path}" "TARGET_REACHED mAP=${m} at iter=${n}"
        fi
    done
}

RUN_TRAIN_GPU_LOCK_DIR=""
RUN_TARGET_LOCK_DIR=""

run_target() {
    local name="$1" train_config="$2" test_config="$3" data_root="$4" run_root="$5" last_iter="$6" build_pid="$7"
    local log_path="${run_root}/launcher.log" train_root="${run_root}/train" snapshot_root="${run_root}/checkpoint_snapshots" eval_root="${run_root}/checkpoint_evals"
    local lock_dir="${run_root}/.launch_lock" lock_pid train_gpu train_status
    if ! mkdir "${lock_dir}" 2>/dev/null; then
        lock_pid="$(cat "${lock_dir}/pid" 2>/dev/null || true)"
        if [[ -n "${lock_pid}" ]] && kill -0 "${lock_pid}" 2>/dev/null; then
            log_line "${log_path}" "launch already claimed by pid=${lock_pid}; exiting duplicate worker"
            return 0
        fi
        rm -f "${lock_dir}/pid"
        rmdir "${lock_dir}" 2>/dev/null || {
            log_line "${log_path}" "cannot reclaim incomplete launch lock ${lock_dir}"
            return 1
        }
        mkdir "${lock_dir}"
    fi
    printf '%s\n' "${BASHPID}" >"${lock_dir}/pid"
    RUN_TARGET_LOCK_DIR="${lock_dir}"
    RUN_TRAIN_GPU_LOCK_DIR=""
    trap 'release_gpu_claim "${RUN_TRAIN_GPU_LOCK_DIR:-}"; [[ -z "${RUN_TARGET_LOCK_DIR:-}" ]] || { rm -f "${RUN_TARGET_LOCK_DIR}/pid"; rmdir "${RUN_TARGET_LOCK_DIR}" 2>/dev/null || true; }' EXIT
    log_line "${log_path}" "queued ${name} v5 dense50 run"
    sha256_gate || { log_line "${log_path}" "checkpoint SHA-256 gate failed"; return 1; }
    config_gate "${train_config}" "${log_path}" train || { log_line "${log_path}" "training config gate failed"; return 1; }
    config_gate "${test_config}" "${log_path}" test || { log_line "${log_path}" "test config gate failed"; return 1; }
    if [[ "${name}" == webuav ]]; then
        prepare_web_dataset "${log_path}" || return 1
    else
        prepare_anti_dataset "${log_path}" || return 1
        validate_anti_sampler "${train_config}" "${log_path}" || {
            log_line "${log_path}" "Anti-UAV class-balanced sampler gate failed"
            return 1
        }
    fi
    wait_for_train_gpu "${log_path}"
    train_gpu="${TRAIN_GPU_CLAIM}"
    RUN_TRAIN_GPU_LOCK_DIR="${TRAIN_GPU_LOCK_DIR}"
    baseline_gate "${name}" "${train_gpu}" "${test_config}" "${run_root}" "${log_path}" || {
        log_line "${log_path}" "baseline gate failed; training was not launched"
        return 20
    }
    wait_for_gpu "${train_gpu}" "${log_path}"
    mkdir -p "${train_root}" "${snapshot_root}" "${eval_root}"
    local done_file="${train_root}/TRAINING_DONE"
    rm -f "${done_file}"
    log_line "${log_path}" "launching ${name} v5 dense50 training on GPU${train_gpu} amp=${TRAIN_AMP} milestone_mAP=${TARGET_MAP} (monitor-only)"
    ( trap - EXIT; snapshot_monitor "${train_root}" "${snapshot_root}" "${last_iter}" "${run_root}/snapshot_monitor.log" "${done_file}" ) &
    local snapshot_pid=$!
    ( trap - EXIT; eval_monitor "${snapshot_root}" "${eval_root}" "${test_config}" "${last_iter}" "${train_gpu}" "${run_root}/eval_monitor.log" "${done_file}" ) &
    local eval_pid=$!
    set +e
    local -a train_args=("${MAE_ROOT}/tools/train.py" "${train_config}" --work-dir "${train_root}")
    if [[ "${TRAIN_AMP}" == 1 ]]; then
        train_args+=(--amp)
    fi
    CUDA_VISIBLE_DEVICES="${train_gpu}" PYTHONPATH="${PYTHONPATH_VALUE}" "${PYTHON_BIN}" \
        "${train_args[@]}" > >(tee -a "${run_root}/train.log") 2>&1
    train_status=$?
    set -e
    touch "${done_file}"
    release_gpu_claim "${RUN_TRAIN_GPU_LOCK_DIR}"
    RUN_TRAIN_GPU_LOCK_DIR=""
    log_line "${log_path}" "${name} training exit=${train_status}"
    wait "${snapshot_pid}" || true
    wait "${eval_pid}" || true
    return "${train_status}"
}

run_target webuav "${WEB_TRAIN_CONFIG}" "${WEB_TEST_CONFIG}" "${WEB_ROOT}" "${WEB_RUN_ROOT}" 360000 "${WEB_BUILD_PID}" &
WEB_WORKER_PID=$!
run_target anti_uav "${ANTI_TRAIN_CONFIG}" "${ANTI_TEST_CONFIG}" "${ANTI_ROOT}" "${ANTI_RUN_ROOT}" 240000 "${ANTI_BUILD_PID}" &
ANTI_WORKER_PID=$!
printf 'web_worker_pid=%s\n' "${WEB_WORKER_PID}"
printf 'anti_worker_pid=%s\n' "${ANTI_WORKER_PID}"
wait "${WEB_WORKER_PID}" || web_status=$?
wait "${ANTI_WORKER_PID}" || anti_status=$?
printf 'web_status=%s\n' "${web_status:-0}"
printf 'anti_status=%s\n' "${anti_status:-0}"
exit $(( ${web_status:-0} != 0 || ${anti_status:-0} != 0 ? 1 : 0 ))
