#!/usr/bin/env bash
# Generate Tessera predictions only after the label contract and semantic gate pass.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
YOLOW_ROOT="$(dirname "$REPO_ROOT")/YOLO-World"
CONDA_ENV="${CONDA_ENV:-maeovd-ostrack}"
PYTHON_BIN="${PYTHON_BIN:-/home/user/.conda/envs/$CONDA_ENV/bin/python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export CUDA_VISIBLE_DEVICES
export PYTHONPATH="$REPO_ROOT:$YOLOW_ROOT:$YOLOW_ROOT/third_party/mmyolo:$YOLOW_ROOT/third_party/mmdet:$REPO_ROOT/third_party/mmyolo${PYTHONPATH:+:$PYTHONPATH}"

CONFIG="$REPO_ROOT/configs/tessera_pan/tessera_pan_obj365_visualization.py"
RELEASE_ROOT="$REPO_ROOT/work_dirs/tessera_pan_finetune_recovery/release"
DEFAULT_CHECKPOINT="$RELEASE_ROOT/tessera_pan_obj365_new_params_iter100_residual0p25.pth"
DEFAULT_CHECKPOINT_SHA256="785a421d7292eb8905ad8a769453097b1a13f8d6a7355e43bb25c4465d903f62"
CHECKPOINT="${1:-${CHECKPOINT:-$DEFAULT_CHECKPOINT}}"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_ROOT="${2:-${OUT_ROOT:-$REPO_ROOT/work_dirs/tessera_pan_visualization/$RUN_STAMP}}"
case "$CHECKPOINT" in
    /*) ;;
    *) CHECKPOINT="$REPO_ROOT/$CHECKPOINT" ;;
esac
case "$OUT_ROOT" in
    /*) ;;
    *) OUT_ROOT="$REPO_ROOT/$OUT_ROOT" ;;
esac
mkdir -p "$OUT_ROOT"
OUT_ROOT="$(cd "$OUT_ROOT" && pwd)"
PREDICTIONS="$OUT_ROOT/predictions.pkl"
HEALTH_REPORT="$OUT_ROOT/semantic_health.json"
IMAGE_DIR="$OUT_ROOT/images"
CONTACT_SHEET="$OUT_ROOT/tessera_pan_predictions_contact_sheet.jpg"

test -x "$PYTHON_BIN"
test -f "$CONFIG"
test -f "$CHECKPOINT"
if [[ "$CHECKPOINT" == "$DEFAULT_CHECKPOINT" ]]; then
    ACTUAL_CHECKPOINT_SHA256="$(sha256sum "$CHECKPOINT" | cut -d ' ' -f 1)"
    if [[ "$ACTUAL_CHECKPOINT_SHA256" != "$DEFAULT_CHECKPOINT_SHA256" ]]; then
        echo "default Tessera-PAN checkpoint checksum mismatch" >&2
        exit 1
    fi
fi

cd "$REPO_ROOT"
"$PYTHON_BIN" -m pytest -q tests/test_tessera_visualization.py

# First pass writes no images. A broken checkpoint therefore cannot produce a
# plausible-looking artifact before its matched-box semantics are audited.
"$PYTHON_BIN" tools/test.py "$CONFIG" "$CHECKPOINT" \
    --work-dir "$OUT_ROOT/preflight" \
    --out "$PREDICTIONS"

"$PYTHON_BIN" tools/diagnose_tessera_predictions.py "$PREDICTIONS" \
    --score-threshold 0.3 \
    --iou-threshold 0.5 \
    --min-geometric-matches 30 \
    --min-semantic-accuracy 0.75 \
    --output "$HEALTH_REPORT" \
    --quiet

# Rendering is deliberately a second pass and is reachable only after the
# semantic gate above succeeds.
"$PYTHON_BIN" tools/test.py "$CONFIG" "$CHECKPOINT" \
    --work-dir "$OUT_ROOT/render" \
    --show-dir "$IMAGE_DIR"

"$PYTHON_BIN" tools/build_tessera_contact_sheet.py \
    "$IMAGE_DIR" "$CONTACT_SHEET"

echo "Tessera visualization passed semantic audit: $OUT_ROOT"
