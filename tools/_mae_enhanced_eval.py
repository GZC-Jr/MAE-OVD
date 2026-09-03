#!/usr/bin/env python3
"""Proper LVIS mAP evaluation using YOLO-World's official inference pattern.

This script:
1. Loads YOLO-World config and checkpoint with local CLIP
2. Builds the proper test pipeline (with LoadText)
3. Uses model.test_step() (full mmengine pattern)
4. For MAE-enhanced model: replaces neck with TesseraPAN and loads combined ckpt
"""
import sys
import os
import json
import torch
import numpy as np
from collections import defaultdict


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

sys.path.insert(0, '.')
sys.path.insert(0, 'third_party/mmyolo')

from mmyolo.utils.setup_env import register_all_modules
register_all_modules(init_default_scope=True)

import yolo_world
import maeovd.models.necks.tessera_pan  # noqa: F401 - register TesseraPAN

from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmyolo.registry import MODELS
from mmengine.dataset import Compose
from yolo_world.utils.runner_safe_log_env import apply_safe_log_env_patch
from tqdm import tqdm

os.environ.setdefault('RANK', '0')
os.environ.setdefault('WORLD_SIZE', '1')
os.environ.setdefault('LOCAL_RANK', '0')

LOCAL_CLIP = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'
YOLOW_CKPT = str(WORKSPACE_CODE / 'YOLO-World'/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'
YOLOW_CONFIG = (
    str(WORKSPACE_CODE / 'YOLO-World'/configs/pretrain/'
    'yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py'
)


def build_model_and_texts(neck_override=None, ckpt_path=YOLOW_CKPT, label='YOLO-World'):
    """Build model with optional neck override, load checkpoint, return model+texts.

    Following YOLO-World's official inference pattern from yolo_world/utils/inference.py:
    - Use Config.fromfile
    - Override text_model.model_name to local CLIP
    - Build model via MODELS.build
    - load_checkpoint via state_dict with strict=False
    - reparameterize with class texts
    """
    print(f"\n{'='*60}")
    print(f"Building {label}...")
    print(f"{'='*60}")

    cfg = Config.fromfile(YOLOW_CONFIG)
    cfg.model.backbone.text_model.model_name = LOCAL_CLIP
    cfg.model.backbone.text_model.frozen_modules = ['all']

    if neck_override is not None:
        cfg.model.neck = neck_override

    init_default_scope('mmyolo')
    model = MODELS.build(cfg.model)

    print(f"  Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = ckpt.get('state_dict', ckpt)
    result = model.load_state_dict(sd, strict=False)
    print(f"  Loaded: missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)}")
    if result.unexpected_keys and len(result.unexpected_keys) > 0:
        print(f"  First few unexpected: {result.unexpected_keys[:3]}")

    model = model.cuda().eval()

    # Load LVIS class texts (1203 classes)
    with open(str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json') as f:
        class_texts = json.load(f)
    texts = [[c[0] if isinstance(c, list) else c for c in class_texts]]

    model.reparameterize(texts)
    print(f"  Text feats shape: {model.text_feats.shape}")

    # Build test pipeline (matches official YOLO-World test pipeline)
    pipeline = Compose([
        dict(type='LoadImageFromFile'),
        dict(type='YOLOv5KeepRatioResize', scale=(1280, 1280)),
        dict(type='LetterResize', scale=(1280, 1280),
             pad_val=dict(img=114), allow_scale_up=False),
        dict(type='LoadText'),
        dict(type='mmdet.PackDetInputs',
             meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                        'scale_factor', 'pad_param', 'texts'))
    ])

    return model, pipeline, texts


def compute_iou(box1, box2):
    """Compute IoU between two boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / (union + 1e-6)


def compute_ap_from_pr(recalls, precisions):
    """Compute AP from precision-recall curve (COCO-style 101-pt interpolation)."""
    # Add sentinel values
    recalls = np.concatenate([[0.0], recalls, [1.0]])
    precisions = np.concatenate([[1.0], precisions, [0.0]])
    # Make precision monotonically non-increasing
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    # Compute area
    indices = np.where(recalls[1:] != recalls[:-1])[0]
    ap = np.sum((recalls[indices + 1] - recalls[indices]) * precisions[indices + 1])
    return ap


def run_inference(model, pipeline, texts, image_path):
    """Run single image inference using model.test_step pattern (official YOLO-World).

    This goes through mmengine's full data pipeline including the data preprocessor,
    which normalizes input correctly. Returns (bboxes, scores, labels) numpy arrays
    in original image coordinates.
    """
    data_info = dict(img_id=0, img_path=image_path, texts=texts)
    data_info = pipeline(data_info)
    data_batch = dict(
        inputs=data_info['inputs'].unsqueeze(0),
        data_samples=[data_info['data_samples']],
    )
    with torch.no_grad():
        output = model.test_step(data_batch)[0]
    inst = output.pred_instances
    return inst.bboxes.cpu().numpy(), inst.scores.cpu().numpy(), inst.labels.cpu().numpy()


def evaluate(model, pipeline, texts, num_images=500, score_thresh=0.001):
    """Run LVIS evaluation on num_images and compute mAP@0.5."""
    print(f"\n  Evaluating on {num_images} images...")

    # Load annotations
    ann_path = 'workspace/data/Train_dataset/LVIS/lvis_v1_minival_inserted_image_name.json'
    with open(ann_path) as f:
        ann_data = json.load(f)
    img_root = 'workspace/data/Train_dataset/LVIS'

    img_infos = {img['id']: os.path.join(img_root, img['file_name'])
                 for img in ann_data['images']}

    # Group GT by (image_id, category_id)
    gt_by_img_cat = defaultdict(list)
    for ann in ann_data['annotations']:
        if ann.get('iscrowd', 0) == 0:
            gt_by_img_cat[(ann['image_id'], ann['category_id'])].append(ann)

    img_ids = sorted(img_infos.keys())[:num_images]

    all_predictions = []
    total_dets = 0

    for img_id in tqdm(img_ids, desc="  Inference"):
        img_path = img_infos[img_id]
        if not os.path.exists(img_path):
            continue

        try:
            bboxes, scores, labels = run_inference(model, pipeline, texts, img_path)

            # Filter by score threshold
            mask = scores >= score_thresh
            bboxes = bboxes[mask]
            scores = scores[mask]
            labels = labels[mask]

            for i in range(len(bboxes)):
                x1, y1, x2, y2 = bboxes[i]
                all_predictions.append({
                    'image_id': img_id,
                    'category_id': int(labels[i]) + 1,  # +1: LVIS is 1-indexed
                    'bbox': [float(x1), float(y1),
                             float(x2 - x1), float(y2 - y1)],
                    'score': float(scores[i])
                })
            total_dets += len(bboxes)
        except Exception as e:
            continue

    print(f"  Total predictions (score>={score_thresh}): {total_dets}")

    # Compute mAP per category
    cat_ids = set(p['category_id'] for p in all_predictions) | \
              set(gt[0] for gt in gt_by_img_cat.keys())
    aps = []
    n_with_gt = 0
    n_with_pred = 0
    for cat_id in sorted(cat_ids):
        cat_preds = sorted(
            [p for p in all_predictions if p['category_id'] == cat_id],
            key=lambda x: -x['score'])
        if not cat_preds:
            continue
        n_with_pred += 1

        cat_gts = []
        for (img_id, c), gts in gt_by_img_cat.items():
            if c == cat_id:
                cat_gts.extend([(img_id, g) for g in gts])

        if not cat_gts:
            continue
        n_with_gt += 1

        # Track which GT are matched
        gt_matched = {(img_id, id(g)): False for img_id, g in cat_gts}

        tp = np.zeros(len(cat_preds))
        fp = np.zeros(len(cat_preds))
        for i, pred in enumerate(cat_preds):
            best_iou = 0.0
            best_idx = None
            for img_id, gt in cat_gts:
                if gt_matched[(img_id, id(gt))]:
                    continue
                if img_id != pred['image_id']:
                    continue
                px1, py1, pw, ph = pred['bbox']
                gx1, gy1, gw, gh = gt['bbox']
                iou = compute_iou(
                    [px1, py1, px1 + pw, py1 + ph],
                    [gx1, gy1, gx1 + gw, gy1 + gh]
                )
                if iou > best_iou:
                    best_iou = iou
                    best_idx = (img_id, id(gt))

            if best_iou >= 0.5 and best_idx is not None:
                tp[i] = 1
                gt_matched[best_idx] = True
            else:
                fp[i] = 1

        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        recalls = tp_cumsum / len(cat_gts)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-9)
        ap = compute_ap_from_pr(recalls, precisions)
        aps.append(ap)

    print(f"  Categories with GT: {n_with_gt}, with predictions: {n_with_pred}")
    if aps:
        mAP = float(np.mean(aps))
        print(f"  APs computed: {len(aps)}")
        return mAP, total_dets
    return 0.0, total_dets


def build_mae_enhanced():
    """Build MAE-enhanced model: YOLO-World config + TesseraPAN neck + TesseraPAN-trained ckpt.

    Uses the fully-trained TesseraPAN checkpoint from
    work_dirs/mae_ovd_v2l_tessera_50k_50ep_2gpu_v7/epoch_34.pth which has
    trained weights for ALL modules including the new TesseraPAN-specific
    ones (txt_in, txt_blocks, CMB, TIA, etc).
    """
    tessera_trained_ckpt = (
        str(WORKSPACE_CODE / 'MAE-OVD'/work_dirs/'
        'mae_ovd_v2l_tessera_50k_50ep_2gpu_v7/epoch_34.pth'
    )
    tessera_neck = dict(
        type='TesseraPAN',
        in_channels=[256, 512, 512],
        out_channels=[256, 512, 512],
        guide_channels=512,
        embed_channels=[128, 256, 256],
        num_heads=[4, 8, 8],
        deepen_factor=1.0,
        widen_factor=1.0,
        num_csp_blocks=3,
        num_anchors=8,
        pool_sizes=(5, 3, 2),
        tia_embed=256,
        tia_num_heads=8,
        num_text_layers=1,
        txt_num_heads=4,
        block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv'),
        norm_cfg=dict(type='BN', eps=0.001, momentum=0.03),
        act_cfg=dict(type='SiLU', inplace=True),
    )
    return build_model_and_texts(
        neck_override=tessera_neck,
        ckpt_path=tessera_trained_ckpt,
        label='MAE-Enhanced (TesseraPAN, epoch_34)'
    )


def main():
    apply_safe_log_env_patch()

    num_test = 500

    # 1. YOLO-World baseline
    model_base, pipeline_base, texts_base = build_model_and_texts(label='YOLO-World Baseline')
    base_map, base_dets = evaluate(model_base, pipeline_base, texts_base, num_images=num_test)
    del model_base
    torch.cuda.empty_cache()

    # 2. MAE-Enhanced
    model_mae, pipeline_mae, texts_mae = build_mae_enhanced()
    mae_map, mae_dets = evaluate(model_mae, pipeline_mae, texts_mae, num_images=num_test)
    del model_mae
    torch.cuda.empty_cache()

    # Summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"{'Model':<30} {'mAP@0.5':>10} {'Dets':>10}")
    print("-" * 55)
    print(f"{'YOLO-World Baseline':<30} {base_map:>10.4f} {base_dets:>10}")
    print(f"{'MAE-Enhanced (TesseraPAN)':<30} {mae_map:>10.4f} {mae_dets:>10}")
    print("=" * 60)

    if mae_map > base_map and base_map > 0:
        print(f"MAE-Enhanced improves mAP by {100 * (mae_map - base_map) / base_map:.1f}%")
    elif base_map > 0:
        print(f"Baseline is better by {100 * (base_map - mae_map) / base_map:.1f}%")
    else:
        print("Both models have mAP = 0. Check evaluation setup.")


if __name__ == "__main__":
    main()