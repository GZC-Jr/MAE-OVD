#!/usr/bin/env python3
"""Standalone Tessera-PAN MAE-OVD detector for a single image.

This script is fully self-contained under
``${GZC_ROOT}/workspace/scratch/MAE-OVD_TesseraVersion``. It does not
import the original MAE-OVD package, does not depend on the project layout,
and does not require any external YOLO-World checkout. All required source
files are vendored inside the bundle.

File layout shipped with this script:

    MAE-OVD_TesseraVersion/
        scripts/
            detect_tessera_pan.py       # this file
        maeovd/                         # vendored subset of MAE-OVD
            models/
                necks/tessera_pan.py    # registers TesseraPAN with MODELS
                necks/__init__.py
                detectors/__init__.py
                __init__.py
            engine_hooks/
                freeze_batch_norm.py    # imported by some configs
                tessera_trainability.py # imported by some configs
                __init__.py
        yolo_world/                     # vendored subset of YOLO-World
            __init__.py
            models/
                backbones/mm_backbone.py        # HuggingCLIPLanguageBackbone, MultiModalYOLOBackbone
                dense_heads/yolo_world_head.py  # YOLOWorldHead, cls_contrasts
                detectors/yolo_world.py        # YOLOWorldDetector, forward_text
                layers/yolo_bricks.py           # MaxSigmoidCSPLayerWithTwoConv
                utils/patch_mask_utils.py       # used by MAE Pretrain detector
            datasets/
                transformers/mm_transforms.py   # LoadText, RandomLoadText
        configs/
            tessera_pan_lvis_small_finetune.py   # architecture dump
        weights/
            iter_500.pth                # full detector state_dict
        docs/
            README.md                   # user-facing documentation

External packages required (already installed in the maeovd-ostrack conda
environment):
    torch, mmengine, mmdet, mmyolo, transformers, opencv-python, numpy

Usage:
    python3 detect_tessera_pan.py \
        --image /path/to/image.jpg \
        --prompts "person" \
        --threshold 0.3 \
        --top-k 1 \
        --output /path/to/output.jpg
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Sequence

import cv2
import numpy as np
import torch


PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _paths_to_insert() -> List[str]:
    """Build the path list required for TesseraPAN + YOLOWorld + mmyolo.

    Order matters:
      1. Vendored ``maeovd`` and ``yolo_world`` must come first so their
         custom modules register ahead of any other copy on the path.
      2. ``mmyolo`` is not a conda package in this environment; it lives as
         a source checkout in either the original YOLO-World tree or MAE-OVD
         tree. We try both, falling back to the conda env's ``mmyolo.egg-link``
         target if it points to a real path.
    """
    candidates = [
        os.path.join(PACKAGE_ROOT, 'maeovd'),
        os.path.join(PACKAGE_ROOT, 'yolo_world'),
        PACKAGE_ROOT,
    ]
    # External source checkouts needed for mmyolo / mmdet.  Paths come from
    # ``GZC_ROOT`` so the bundle stays portable; the package falls back to
    # the historic absolute path only when the env var is unset (so older
    # one-off invocations keep working).
    gzc_root = os.environ.get("GZC_ROOT", "${GZC_ROOT}")
    external = [
        os.path.join(gzc_root, "workspace/code/YOLO-World/third_party/mmyolo"),
        os.path.join(gzc_root, "workspace/code/MAE-OVD/third_party/mmyolo"),
    ]
    for path in external:
        if os.path.isdir(path):
            candidates.append(path)
    return [entry for entry in candidates if os.path.isdir(entry)]


def _insert_paths() -> None:
    for entry in _paths_to_insert():
        if entry not in sys.path:
            sys.path.insert(0, entry)


def _register_modules() -> None:
    """Register all custom modules so MODELS.build can resolve TesseraPAN."""
    from mmengine.registry import init_default_scope
    import mmyolo.models.data_preprocessors  # noqa: F401 - registers YOLOWDetDataPreprocessor
    from mmyolo.utils import register_all_modules

    register_all_modules()

    import yolo_world  # noqa: F401  - registers YOLOWorldDetector, YOLOWorldHead
    from maeovd.models.necks import tessera_pan  # noqa: F401
    from maeovd.engine_hooks import (  # noqa: F401
        freeze_batch_norm,
        tessera_trainability,
    )

    init_default_scope('mmyolo')


def _build_texts(prompts: Sequence[str]) -> List[List[str]]:
    """Convert a flat prompt list into YOLO-World's nested text format."""
    nested: List[List[str]] = [[prompt] for prompt in prompts]
    if not nested or nested[-1] != [' ']:
        nested.append([' '])
    return nested


def _load_model(config_path: str, checkpoint_path: str, device: str,
               text_model_path: str = None):
    """Build the detector and load weights from ``checkpoint_path``.

    ``text_model_path`` overrides any absolute ``model_name`` path inside the
    loaded config so the bundle does not depend on a fixed location for the
    CLIP-ViT-B/32 checkpoint on disk.
    """
    from mmengine.config import Config
    from mmengine.dataset import Compose
    from mmengine.model import revert_sync_batchnorm
    from mmengine.runner import load_checkpoint
    from mmdet.utils import get_test_pipeline_cfg
    from mmyolo.registry import MODELS

    cfg = Config.fromfile(config_path)

    if text_model_path:
        # Rewrite the absolute CLIP-ViT-B/32 path the dumped config carries
        # so the bundle is decoupled from the upstream MAE-OVD checkout.
        cfg.model.backbone.text_model.model_name = text_model_path

    model = MODELS.build(cfg.model)
    load_checkpoint(model, checkpoint_path, map_location='cpu')
    model = revert_sync_batchnorm(model)
    model.cfg = cfg
    model.to(device)
    model.eval()

    test_pipeline = Compose(get_test_pipeline_cfg(cfg=cfg))
    return model, test_pipeline


def _run_inference(
    model,
    test_pipeline,
    image_path: str,
    score_thr: float,
    max_dets: int,
    device: str,
    nested_texts: Sequence[Sequence[str]],
) -> dict:
    """Execute a single ``test_step`` and threshold the predictions."""
    data_info = dict(
        img_id=0,
        img_path=image_path,
        texts=[list(item) for item in nested_texts],
    )
    data_info = test_pipeline(data_info)
    data_batch = dict(
        inputs=data_info['inputs'].unsqueeze(0).to(device),
        data_samples=[data_info['data_samples']],
    )

    with torch.no_grad():
        output = model.test_step(data_batch)[0]
        pred = output.pred_instances
        scores = pred.scores.float()
        keep = scores > score_thr
        pred = pred[keep]

    if len(pred) > max_dets:
        order = scores[keep].topk(max_dets)[1]
        pred = pred[order]

    return {
        'bboxes': pred.bboxes.cpu().numpy() if len(pred) else np.zeros((0, 4), np.float32),
        'scores': pred.scores.cpu().numpy() if len(pred) else np.zeros((0,), np.float32),
        'labels': pred.labels.cpu().numpy() if len(pred) else np.zeros((0,), np.int64),
    }


def _draw_boxes(
    image: np.ndarray,
    bboxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    threshold: float,
) -> np.ndarray:
    """Render the kept detections on a copy of the original image."""
    canvas = image.copy()
    for bbox, score, label in zip(bboxes, scores, labels):
        if score < threshold:
            continue
        x1, y1, x2, y2 = bbox.astype(int).tolist()
        name = class_names[int(label)] if int(label) < len(class_names) else f'cls{int(label)}'
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
        caption = f'{name} {score:.2f}'
        (tw, th), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(canvas, (x1, max(0, y1 - th - baseline - 4)), (x1 + tw, y1), (0, 255, 0), -1)
        cv2.putText(
            canvas, caption,
            (x1, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA,
        )
    return canvas


def parse_args() -> argparse.Namespace:
    default_config = os.path.join(
        PACKAGE_ROOT, 'configs', 'tessera_pan_lvis_small_finetune.py')
    default_checkpoint = os.path.join(
        PACKAGE_ROOT, 'weights', 'iter_500.pth')

    parser = argparse.ArgumentParser(
        description='Run Tessera-PAN MAE-OVD inference (standalone).')
    parser.add_argument('--image', required=True, help='Path to the input image.')
    parser.add_argument(
        '--prompts', required=True,
        help='Comma-separated prompt vocabulary. Example: "person,car,dog".')
    parser.add_argument(
        '--threshold', type=float, default=0.3,
        help='Score threshold; detections below this are dropped (default 0.3).')
    parser.add_argument(
        '--top-k', type=int, default=50,
        help='Maximum number of detections to return after NMS (default 50).')
    parser.add_argument(
        '--output', default=None,
        help='Optional path to write the annotated image.')
    parser.add_argument(
        '--config', default=default_config,
        help=f'Config file (default: {default_config}).')
    parser.add_argument(
        '--checkpoint', default=default_checkpoint,
        help=f'Checkpoint file (default: {default_checkpoint}).')
    parser.add_argument(
        '--device',
        default='cuda:0' if torch.cuda.is_available() else 'cpu',
        help='Inference device.')
    parser.add_argument(
        '--text-model-path',
        default=os.environ.get(
            'TESSERA_TEXT_MODEL',
            os.path.join(
                os.environ.get('GZC_ROOT', '${GZC_ROOT}'),
                'workspace/code/MAE-OVD/'
                'third_party/openai/clip-vit-base-patch32')),
        help=(
            'Path to the CLIP-ViT-B/32 weights folder. Overrides any '
            'absolute path baked into the config. The env var '
            'TESSERA_TEXT_MODEL takes precedence if set.'
        ))
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not os.path.isfile(args.image):
        raise FileNotFoundError(f'Image not found: {args.image}')
    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')
    if not os.path.isfile(args.config):
        raise FileNotFoundError(f'Config not found: {args.config}')

    _insert_paths()
    _register_modules()

    prompts: List[str] = [p.strip() for p in args.prompts.split(',') if p.strip()]
    if not prompts:
        raise ValueError('--prompts must contain at least one non-empty entry.')
    texts = _build_texts(prompts)

    model, test_pipeline = _load_model(
        args.config, args.checkpoint, args.device,
        text_model_path=args.text_model_path,
    )
    result = _run_inference(
        model,
        test_pipeline,
        args.image,
        args.threshold,
        args.top_k,
        args.device,
        texts,
    )

    class_names = prompts

    print(f'\nDetections (threshold={args.threshold}, top_k={args.top_k}):')
    print('-' * 70)
    if result['scores'].shape[0] == 0:
        print('No detections above threshold.')
    else:
        for i, (bbox, score, label) in enumerate(
            zip(result['bboxes'], result['scores'], result['labels'])
        ):
            x1, y1, x2, y2 = bbox.tolist()
            name = class_names[int(label)] if int(label) < len(class_names) else f'cls{int(label)}'
            print(
                f'{i + 1:>3}. {name:<24} '
                f'score={float(score):.4f} '
                f'box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})'
            )

    if args.output:
        image = cv2.imread(args.image)
        if image is None:
            raise RuntimeError(f'Failed to load image: {args.image}')
        annotated = _draw_boxes(
            image, result['bboxes'], result['scores'], result['labels'],
            class_names, args.threshold,
        )
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        cv2.imwrite(args.output, annotated)
        print(f'\nAnnotated image saved to: {args.output}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
