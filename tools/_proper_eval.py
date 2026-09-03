#!/usr/bin/env python3
"""Proper LVIS evaluation with correct setup."""
import sys, os, json
import numpy as np
import torch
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
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmyolo.registry import MODELS
from mmengine.dataset import Compose
from tqdm import tqdm

torch.cuda.empty_cache()

# Load class texts (use LVIS official format)
with open(str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json') as f:
    class_texts = json.load(f)

# Format: each class has list of synonyms, take first
num_classes = len(class_texts)
class_names = [c[0] if isinstance(c, list) and len(c) > 0 else str(c) for c in class_texts]
print(f"Total classes: {num_classes}")

# Build model from YOLO-World's official config
cfg = Config.fromfile(
    str(WORKSPACE_CODE / 'YOLO-World'/configs/pretrain/'
    'yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py')
cfg.model.backbone.text_model.model_name = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'
cfg.model.backbone.text_model.frozen_modules = ['all']

init_default_scope('mmyolo')
model = MODELS.build(cfg.model)

# Load checkpoint
ckpt_path = str(WORKSPACE_CODE / 'YOLO-World'/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'
ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
sd = ckpt.get('state_dict', ckpt)
result = model.load_state_dict(sd, strict=False)
print(f"Loaded: missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)}")

model = model.to('cuda').eval()

# Reparameterize
texts_flat = class_names  # List of class names
model.reparameterize([texts_flat])
print(f"Reparameterized with {len(texts_flat)} classes")

# Pipeline
pipeline = Compose([
    dict(type='LoadImageFromFile'),
    dict(type='YOLOv5KeepRatioResize', scale=(640, 640)),
    dict(type='LetterResize', scale=(640, 640),
         pad_val=dict(img=114), allow_scale_up=False),
    dict(type='LoadText'),
    dict(type='mmdet.PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor', 'pad_param', 'texts'))
])

# Load annotations
ann_path = 'workspace/data/Train_dataset/LVIS/lvis_v1_minival_inserted_image_name.json'
with open(ann_path) as f:
    ann_data = json.load(f)
img_root = 'workspace/data/Train_dataset/LVIS'

img_infos = {}
for img in ann_data['images']:
    img_infos[img['id']] = {
        'path': os.path.join(img_root, img['file_name']),
        'width': img['width'],
        'height': img['height']
    }

# Simple IoU computation
def bbox_iou(box1, box2):
    """Compute IoU between two boxes [x1,y1,x2,y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    
    return inter / union if union > 0 else 0

# Evaluate
num_images = 50
img_ids = sorted(img_infos.keys())[:num_images]
img_ids_set = set(img_ids)

# Get GT for these images
gt_by_img = defaultdict(list)
for gt in ann_data['annotations']:
    if gt['image_id'] in img_ids_set:
        gt_by_img[gt['image_id']].append(gt)

print(f"\nEvaluating on {num_images} images...")
print(f"Total GT: {sum(len(v) for v in gt_by_img.values())}")

# Collect predictions
all_predictions = []
total_dets = 0

for img_id in tqdm(img_ids, desc="Processing"):
    info = img_infos[img_id]
    if not os.path.exists(info['path']):
        continue
    
    try:
        data = pipeline(dict(img_path=info['path'], texts=[texts_flat]))
        inputs = data['inputs'].unsqueeze(0).cuda().float()
        inputs = inputs[:, [2, 1, 0], :, :] - 114.0
        data_samples = [data['data_samples']]
        
        with torch.no_grad():
            results = model.predict(inputs, data_samples, rescale=True)
        
        if results and len(results) > 0:
            result = results[0]
            if hasattr(result, 'pred_instances') and len(result.pred_instances.bboxes) > 0:
                bboxes = result.pred_instances.bboxes.cpu().numpy()
                scores = result.pred_instances.scores.cpu().numpy()
                labels = result.pred_instances.labels.cpu().numpy()
                
                # Filter by score
                score_thresh = 0.05
                mask = scores >= score_thresh
                bboxes = bboxes[mask]
                scores = scores[mask]
                labels = labels[mask]
                
                for i in range(len(bboxes)):
                    all_predictions.append({
                        'image_id': img_id,
                        'category_id': int(labels[i]) + 1,  # LVIS is 1-indexed
                        'bbox': bboxes[i].tolist(),
                        'score': float(scores[i])
                    })
                total_dets += len(bboxes)
    except Exception as e:
        continue

print(f"\nTotal predictions: {total_dets}")

# Compute AP
def compute_ap(preds, gts, iou_thresh=0.5):
    """Compute AP for all categories."""
    # Group predictions by category
    cat_preds = defaultdict(list)
    for p in preds:
        cat_preds[p['category_id']].append(p)
    
    # Group GT by category
    cat_gts = defaultdict(list)
    for g in gts:
        cat_gts[g['category_id']].append(g)
    
    aps = {}
    for cat_id, cat_gt_list in cat_gts.items():
        if len(cat_gt_list) == 0:
            continue
        
        cat_pred_list = sorted(cat_preds.get(cat_id, []), key=lambda x: -x['score'])
        
        # Track which GT is matched
        gt_matched = [False] * len(cat_gt_list)
        
        tp = []
        fp = []
        
        for pred in cat_pred_list:
            img_id = pred['image_id']
            pred_box = pred['bbox']
            
            # Find GT for this image
            img_gt = [g for g in cat_gt_list if g['image_id'] == img_id]
            if not img_gt:
                fp.append(1)
                tp.append(0)
                continue
            
            # Find best matching GT
            best_iou = 0
            best_gt_idx = -1
            for gt_idx, gt in enumerate(img_gt):
                if gt_matched[gt_idx]:
                    continue
                iou = bbox_iou(pred_box, gt['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            
            if best_iou >= iou_thresh and best_gt_idx >= 0:
                gt_matched[best_gt_idx] = True
                tp.append(1)
                fp.append(0)
            else:
                fp.append(1)
                tp.append(0)
        
        # Compute precision-recall
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        
        recalls = tp_cumsum / len(cat_gt_list)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum)
        
        # AP (area under PR curve)
        ap = 0
        for i in range(len(recalls) - 1):
            ap += (recalls[i+1] - recalls[i]) * precisions[i+1]
        
        aps[cat_id] = ap
    
    return aps

# Get all GT
all_gt = [gt for gt in ann_data['annotations'] if gt['image_id'] in img_ids_set]

# Compute AP
print("\nComputing AP...")
aps = compute_ap(all_predictions, all_gt, iou_thresh=0.5)

# Print results
print(f"\n=== Results (IoU=0.5) ===")
print(f"Categories with GT: {len([gt['category_id'] for gt in all_gt])}")
print(f"Categories with predictions: {len(set(p['category_id'] for p in all_predictions))}")

valid_aps = [ap for cat_id, ap in aps.items() if ap > 0]
print(f"Categories with AP > 0: {len(valid_aps)}")

if valid_aps:
    mAP = np.mean(valid_aps)
    print(f"mAP: {mAP:.4f}")
else:
    print("mAP: 0.0 (no valid predictions)")

# Show some stats
print(f"\nPrediction stats:")
pred_by_cat = defaultdict(int)
for p in all_predictions:
    pred_by_cat[p['category_id']] += 1

print(f"Categories with predictions: {len(pred_by_cat)}")
print(f"Top 10 predicted categories:")
for cat_id, cnt in sorted(pred_by_cat.items(), key=lambda x: -x[1])[:10]:
    cat_name = class_names[cat_id - 1] if cat_id <= len(class_names) else "unknown"
    print(f"  {cat_id} ({cat_name[:20]}): {cnt}")
