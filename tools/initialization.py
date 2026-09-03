#!/usr/bin/env python3
"""MAE-OVD Initialization Script.

This script uses MAE-OVD to detect objects in the first frame of each sequence
across multiple UAV tracking datasets, and saves the initialization results
for downstream trackers.

Supported datasets (auto-discovered, see ``data/comparison/``):
    - anti_uav
    - uav123
    - uavdark135
    - uavtrack112
    - web_uav_3m

Usage:
    # Process all sequences of a single dataset
    python tools/initialization.py \
        --config configs/test/v2_l_lvis_minival_bitlpan_test.py \
        --checkpoint work_dirs/mae_ovd_v2l_50k_50ep_2gpu/epoch_20.pth \
        --dataset web_uav_3m --split Test

    # Process only specific sequences
    python tools/initialization.py \
        --config configs/test/v2_l_lvis_minival_bitlpan_test.py \
        --checkpoint work_dirs/mae_ovd_v2l_50k_50ep_2gpu/epoch_20.pth \
        --dataset uav123 --split test \
        --seqs bike1,bird1_1

    # Process all datasets (iterate each)
    python tools/initialization.py \
        --config configs/test/v2_l_lvis_minival_bitlpan_test.py \
        --checkpoint work_dirs/mae_ovd_v2l_50k_50ep_2gpu/epoch_20.pth \
        --dataset all
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Make Trackers comparison module importable so the loader wrappers can use the
# upstream Trackers implementations.

from pathlib import Path
import os

def get_gzc_root():
    """获取 GZC 根目录"""
    if 'GZC_ROOT' in os.environ:
        return Path(os.environ['GZC_ROOT'])
    # 从当前文件推断 (向上 4 层)
    return Path(__file__).resolve().parents[4]

GZC_ROOT = get_gzc_root()
WORKSPACE_CODE = GZC_ROOT / "workspace" / "code"

for _p in (str(WORKSPACE_CODE / "Trackers"), str(WORKSPACE_CODE / "Trackers/comparison/data")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Make MAE-OVD itself importable so `data.comparison.*` is found as a package.
_MAE_OVD_ROOT = str(WORKSPACE_CODE / "MAE-OVD")
if _MAE_OVD_ROOT not in sys.path:
    sys.path.insert(0, _MAE_OVD_ROOT)

import torch
from mmengine.config import Config, DictAction
from mmengine.runner.amp import autocast
from mmengine.dataset import Compose
from mmdet.apis import init_detector
from mmdet.utils import get_test_pipeline_cfg
import numpy as np
try:
    import cv2
    _HAS_CV2 = True
except ImportError:  # pragma: no cover - visualization is optional
    cv2 = None
    _HAS_CV2 = False


# Default paths
DEFAULT_CONFIG = str(WORKSPACE_CODE / "MAE-OVD/configs/test/v2_l_obj365v1_bitlpan_test.py")
DEFAULT_CHECKPOINT = str(WORKSPACE_CODE / "MAE-OVD/work_dirs/mae_ovd_v2l_50k_50ep_2gpu/epoch_20.pth")
DEFAULT_DATASET_ROOT = "workspace/data/WebUAV-3M/Dataset"
DEFAULT_OUTPUT_DIR = str(WORKSPACE_CODE / "MAE-OVD/data/comparison/init_results")

# Default splits per dataset (uppercase / lowercase depends on the loader)
DEFAULT_SPLITS = {
    "anti_uav": "test",
    "uav123": "test",
    "uavdark135": "test",
    "uavtrack112": "test",
    "web_uav_3m": "Test",
}


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="MAE-OVD Initialization: Detect objects in first frames for tracking initialization"
    )
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG, help="Path to the model config file")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT, help="Path to the model checkpoint file")
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        help="Dataset name (e.g. web_uav_3m, uav123, anti_uav, ...) or 'all' (default: all)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Dataset split (auto-selected from DEFAULT_SPLITS when omitted)",
    )
    parser.add_argument("--seqs", type=str, default=None, help="Comma-separated list of sequence names to process")
    parser.add_argument("--topk", type=int, default=100, help="Maximum number of detections to keep")
    parser.add_argument("--threshold", type=float, default=0.1, help="Confidence score threshold for detections")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device for inference")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for initialization results",
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=DEFAULT_DATASET_ROOT,
        help=(
            "Dataset root passed to loaders (default: "
            f"{DEFAULT_DATASET_ROOT})"
        ),
    )
    parser.add_argument("--amp", action="store_true", help="Use mixed precision for inference")
    parser.add_argument("--cfg-options", nargs="+", action=DictAction, help="Override some settings in the used config")
    parser.add_argument(
        "--class-prompt",
        type=str,
        default=None,
        help="Custom class prompt to use for all sequences (overrides dataset class names)",
    )
    parser.add_argument(
        "--save-viz",
        action="store_true",
        help="Save a visualization PNG of each first frame with the picked bbox drawn.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip sequences whose init txt already exists in the output directory.",
    )
    return parser.parse_args()


def discover_datasets() -> List[str]:
    """Discover available datasets under data/comparison/."""
    from data.comparison._base import dataset_path

    candidates = []
    comparison_root = str(WORKSPACE_CODE / "MAE-OVD/data/comparison")
    if not os.path.isdir(comparison_root):
        return candidates
    for entry in sorted(os.listdir(comparison_root)):
        full = os.path.join(comparison_root, entry)
        if entry.startswith("_") or entry.startswith("."):
            continue
        if entry == "datasets":
            continue
        if not os.path.isdir(full):
            continue
        init_file = os.path.join(full, "__init__.py")
        if not os.path.isfile(init_file):
            continue
        # dataset symlink must exist
        if not os.path.exists(dataset_path(entry)):
            continue
        candidates.append(entry)
    return candidates


def load_loader(dataset_name: str):
    """Load the unified loader class for a dataset.

    Returns:
        Tuple of (loader_class, default_split).
    """
    mod_name = f"data.comparison.{dataset_name}"
    __import__(mod_name)  # ensure parent package is registered
    import importlib
    mod = importlib.import_module(mod_name)
    # Find the MAE-OVD loader class: subclass of BaseMAEOVDLoader
    from data.comparison._base import BaseMAEOVDLoader
    loader_cls = None
    for name in dir(mod):
        v = getattr(mod, name)
        if isinstance(v, type) and issubclass(v, BaseMAEOVDLoader) and v is not BaseMAEOVDLoader:
            loader_cls = v
            break
    if loader_cls is None:
        raise ValueError(f"No MAE-OVD loader class found in {mod_name}")
    default_split = DEFAULT_SPLITS.get(dataset_name, "test")
    return loader_cls, default_split


def detect_object(
    model,
    test_pipeline: Compose,
    image_path: str,
    texts: List[List[str]],
    topk: int,
    score_thr: float,
    use_amp: bool,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Detect objects in a single image using MAE-OVD.

    Returns:
        Tuple of (bboxes_xyxy, scores, labels). Any element may be None when
        no detection passes the threshold.
    """
    data_info = dict(img_id=0, img_path=image_path, texts=texts)
    data_info = test_pipeline(data_info)
    data_batch = dict(
        inputs=data_info["inputs"].unsqueeze(0),
        data_samples=[data_info["data_samples"]],
    )

    with autocast(enabled=use_amp), torch.no_grad():
        output = model.test_step(data_batch)[0]
        pred_instances = output.pred_instances

    # Always get top detections regardless of threshold, then filter
    if len(pred_instances.scores) > topk:
        indices = pred_instances.scores.float().topk(topk)[1]
        pred_instances = pred_instances[indices]

    pred_instances = pred_instances.cpu().numpy()
    if len(pred_instances) == 0:
        return None, None, None

    bboxes = pred_instances.get("bboxes")
    scores = pred_instances.get("scores")
    labels = pred_instances.get("labels")
    if bboxes is None or len(bboxes) == 0:
        return None, None, None

    # Filter by threshold; fall back to highest scoring detection if none pass
    valid_mask = scores >= score_thr
    if not valid_mask.any():
        best_idx = int(np.argmax(scores))
        print(f"  [INFO] No detections above threshold {score_thr}, using best detection (score={scores[best_idx]:.4f})")
        return bboxes[best_idx:best_idx + 1], scores[best_idx:best_idx + 1], labels[best_idx:best_idx + 1]

    return bboxes[valid_mask], scores[valid_mask], labels[valid_mask]


def select_best_detection(
    bboxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    target_class: str,
    class_names: List[str],
) -> Optional[Dict]:
    """Pick the most confident detection that matches the target class.

    Falls back to the highest-scoring detection if no class match exists.
    """
    # Normalize target class to a search token (drop spaces / underscores)
    target_token = target_class.lower().replace("_", " ").replace("-", " ").strip()
    target_label = None
    # Prefer exact match first, then substring matches ordered by length
    # (shortest first). This avoids "car" matching "carpet" before "car".
    candidates: List[Tuple[int, str]] = []
    for idx, name in enumerate(class_names):
        n = name.lower().replace("_", " ").replace("-", " ").strip()
        if not n or not target_token:
            continue
        if n == target_token:
            target_label = idx
            break
        if target_token in n or n in target_token:
            candidates.append((idx, n))
    if target_label is None and candidates:
        # shortest name is the most specific (e.g. "car" before "carpet")
        candidates.sort(key=lambda kv: len(kv[1]))
        target_label = candidates[0][0]

    if target_label is not None:
        matching = np.where(labels == target_label)[0]
        if matching.size > 0:
            best = matching[np.argmax(scores[matching])]
            return {
                "bbox": bboxes[best].tolist(),
                "score": float(scores[best]),
                "class": class_names[target_label] if target_label < len(class_names) else target_class,
                "label": int(target_label),
            }

    best_idx = int(np.argmax(scores))
    # Prefer the user-specified target class name when known: the bbox label
    # is open-vocab noise and frequently lands on a default-index class
    # (e.g. LVIS idx 0 "aerosol can", O365 idx 0 "person") even when the
    # target token exists in the vocab.
    if target_label is not None and target_label < len(class_names):
        cls_name = class_names[target_label]
    else:
        cls_name = class_names[labels[best_idx]] if labels[best_idx] < len(class_names) else "unknown"
    return {
        "bbox": bboxes[best_idx].tolist(),
        "score": float(scores[best_idx]),
        "class": cls_name,
        "label": int(labels[best_idx]),
    }


def save_initialization_result(
    output_path: str,
    sequence_name: str,
    detection_result: Optional[Dict],
    prompt: str,
) -> None:
    """Save ``x,y,w,h`` for the chosen detection into ``<seq_name>.txt``."""
    os.makedirs(output_path, exist_ok=True)
    output_file = os.path.join(output_path, f"{sequence_name}.txt")

    if detection_result is None:
        with open(output_file, "w") as f:
            f.write("# No detection found\n")
            f.write(f"# Prompt: {prompt}\n")
            f.write("0,0,0,0\n")
        print(f"  [WARN] No detection for {sequence_name}, wrote placeholder")
        return None

    x1, y1, x2, y2 = detection_result["bbox"]
    w = x2 - x1
    h = y2 - y1

    with open(output_file, "w") as f:
        f.write("# MAE-OVD Initialization Result\n")
        f.write(f"# Sequence: {sequence_name}\n")
        f.write(f"# Prompt: {prompt}\n")
        f.write(f"# Score: {detection_result['score']:.4f}\n")
        f.write(f"# Class: {detection_result['class']}\n")
        f.write(f"{x1:.1f},{y1:.1f},{w:.1f},{h:.1f}\n")

    print(f"  Saved: {output_file} (score={detection_result['score']:.4f})")
    return detection_result



def save_visualization(
    output_path: str,
    sequence_name: str,
    image_path: str,
    detection_results,
) -> "Optional[str]":
    """Draw top-N detections on the first frame and write ``<seq>_viz.png``.

    The first detection is drawn in green; others in red. Each box is
    labeled with ``class:score``. Returns the saved path or ``None`` when
    the image cannot be read or cv2 is unavailable.
    """
    if not _HAS_CV2:
        print("  [WARN] opencv-python not installed; skipping visualization")
        return None
    img = cv2.imread(image_path)
    if img is None:
        print(f"  [WARN] Could not read image for viz: {image_path}")
        return None
    os.makedirs(output_path, exist_ok=True)
    viz_path = os.path.join(output_path, f"{sequence_name}_viz.png")
    for rank, det in enumerate(detection_results):
        bbox = det["bbox"]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        color = (0, 255, 0) if rank == 0 else (0, 0, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{det.get('class', 'unknown')}:{float(det.get('score', 0.0)):.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(y1 - 4, th + 4)
        cv2.rectangle(img, (x1, ty - th - baseline), (x1 + tw, ty), color, -1)
        cv2.putText(
            img, label, (x1, ty - baseline),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
        )
    cv2.imwrite(viz_path, img)
    return viz_path



def get_class_names_from_config(config: Config) -> List[str]:
    """Extract class names from the model config's class_text_path."""
    dataset_cfgs = []
    for key in ("val_dataloader", "test_dataloader", "train_dataloader"):
        if hasattr(config, key):
            ds = getattr(config, key)
            if isinstance(ds, dict):
                d = ds.get("dataset")
                if isinstance(d, dict):
                    dataset_cfgs.append(d)
                    while isinstance(d, dict) and "dataset" in d:
                        d = d["dataset"]
                        if isinstance(d, dict):
                            dataset_cfgs.append(d)

    import json
    for ds in dataset_cfgs:
        if isinstance(ds, dict):
            class_text_path = ds.get("class_text_path")
            if class_text_path and os.path.exists(class_text_path):
                with open(class_text_path, "r") as f:
                    class_texts = json.load(f)
                if isinstance(class_texts, list):
                    return [t[0] if isinstance(t, list) else t for t in class_texts]

    return [f"class_{i}" for i in range(365)]


def process_dataset(
    args,
    dataset_name: str,
    split: str,
    model,
    test_pipeline: Compose,
    class_names: List[str],
    seq_filter: Optional[List[str]],
) -> Tuple[int, int]:
    """Process a single dataset; returns (success_count, fail_count)."""
    print(f"\n{'=' * 60}")
    print(f"Dataset: {dataset_name} (split={split})")
    print(f"{'=' * 60}")

    LoaderCls, default_split = load_loader(dataset_name)
    dataset_root = getattr(args, "dataset_root", None)
    try:
        loader = LoaderCls(root=dataset_root) if dataset_root else LoaderCls()
    except TypeError:
        # Loader subclasses without root= are fine; use default behaviour
        loader = LoaderCls()
    active_split = split or default_split

    sequences = list(loader.iter_sequences(split=active_split, seqs=seq_filter))
    print(f"Found {len(sequences)} sequences")
    if not sequences:
        return 0, 0

    output_dir = os.path.join(args.output_dir, dataset_name)
    os.makedirs(output_dir, exist_ok=True)

    success = 0
    fail = 0
    for i, seq in enumerate(sequences):
        out_txt = os.path.join(output_dir, f"{seq.name}.txt")
        if args.resume and os.path.exists(out_txt):
            print(f"\n[{i + 1}/{len(sequences)}] {seq.name} (skipping - already exists)")
            continue

        print(f"\n[{i + 1}/{len(sequences)}] {seq.name}")
        first_frame = seq.get_first_frame()
        prompt = args.class_prompt if args.class_prompt else seq.get_prompt()
        print(f"  Frame: {first_frame}")
        print(f"  Prompt: {prompt}")

        texts = [[prompt], [" "]]
        model.reparameterize(texts)

        bboxes, scores, labels = detect_object(
            model=model,
            test_pipeline=test_pipeline,
            image_path=first_frame,
            texts=texts,
            topk=args.topk,
            score_thr=args.threshold,
            use_amp=args.amp,
        )

        if bboxes is not None and len(bboxes) > 0:
            detection = select_best_detection(bboxes, scores, labels, prompt, class_names)
        else:
            detection = None

        saved_detection = save_initialization_result(output_dir, seq.name, detection, prompt)
        if args.save_viz and saved_detection is not None:
            viz_path = save_visualization(output_dir, seq.name, first_frame, [saved_detection])
            if viz_path:
                print(f"  Viz: {viz_path}")
        if detection is not None:
            success += 1
        else:
            fail += 1

    return success, fail


def main() -> None:
    """Main entry point."""
    args = parse_args()

    print("=" * 60)
    print("MAE-OVD Initialization Script")
    print("=" * 60)
    print(f"Config: {args.config}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Dataset: {args.dataset}")
    print(f"Threshold: {args.threshold}")
    print(f"TopK: {args.topk}")
    print(f"Device: {args.device}")
    print("=" * 60)

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    print("\n[1/4] Initializing MAE-OVD model...")
    model = init_detector(cfg, checkpoint=args.checkpoint, device=args.device)
    model.eval()

    print("[2/4] Setting up test pipeline...")
    test_pipeline_cfg = get_test_pipeline_cfg(cfg=cfg)
    test_pipeline = Compose(test_pipeline_cfg)

    print("[3/4] Loading class names...")
    class_names = get_class_names_from_config(cfg)
    print(f"  Class names available: {len(class_names)}")

    print("[4/4] Discovering datasets...")
    available = discover_datasets()
    print(f"  Available: {available}")

    if args.dataset == "all":
        targets = available
    elif args.dataset in available:
        targets = [args.dataset]
    else:
        print(f"[ERROR] Unknown dataset: {args.dataset}. Available: {available}")
        sys.exit(1)

    if not targets:
        print("[ERROR] No datasets to process.")
        sys.exit(1)

    seq_filter = [s.strip() for s in args.seqs.split(",")] if args.seqs else None

    total_success = 0
    total_fail = 0
    for ds in targets:
        # Try user-supplied split first, otherwise fall back to default per-dataset
        s, f = process_dataset(
            args=args,
            dataset_name=ds,
            split=args.split,
            model=model,
            test_pipeline=test_pipeline,
            class_names=class_names,
            seq_filter=seq_filter,
        )
        total_success += s
        total_fail += f

    print("\n" + "=" * 60)
    print("Initialization Complete!")
    print(f"  Datasets processed: {len(targets)}")
    print(f"  Successful detections: {total_success}")
    print(f"  Failed detections:    {total_fail}")
    print(f"  Total sequences:      {total_success + total_fail}")
    print("=" * 60)


if __name__ == "__main__":
    main()
