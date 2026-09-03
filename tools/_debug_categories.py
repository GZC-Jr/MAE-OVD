#!/usr/bin/env python3
"""Debug predictions category distribution."""
import sys, os, json
import numpy as np
import torch
from PIL import Image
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

# Load LVIS class names
with open(str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json') as f:
    class_texts = json.load(f)

num_classes = len(class_texts)
class_names = [c[0] if isinstance(c, list) else c for c in class_texts]
print(f"Total LVIS categories: {num_classes}")

# Build model
cfg = Config.fromfile(
    str(WORKSPACE_CODE / 'YOLO-World'/configs/pretrain/'
    'yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py')
cfg.model.backbone.text_model.model_name = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'
cfg.model.backbone.text_model.frozen_modules = ['all']

init_default_scope('mmyolo')
model = MODELS.build(cfg.model)

# Load checkpoint
ckpt_path = str(WORKSPACE_CODE / 'YOLO-World'/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'
print(f"\nLoading checkpoint...")
ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
sd = ckpt.get('state_dict', ckpt)
result = model.load_state_dict(sd, strict=False)
print(f"Loaded: missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)}")

model = model.to('cuda').eval()

# Prepare texts
texts = [c[0] if isinstance(c, list) else c for c in class_texts]
print(f"\nUsing {len(texts)} classes")

# Reparameterize
model.reparameterize([texts])
print(f"Model reparameterized: {model.reparameterized}")

# Pipeline
pipeline = Compose([
    dict(type='LoadImageFromFile'),
    dict(type='YOLOv5KeepRatioResize', scale=(1280, 1280)),
    dict(type='LetterResize', scale=(1280, 1280),
         pad_val=dict(img=114), allow_scale_up=False),
    dict(type='LoadAnnotations', with_bbox=True, _scope_='mmdet'),
    dict(type='LoadText'),
    dict(type='mmdet.PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor', 'pad_param', 'texts'))
])

# Load LVIS images
ann_path = 'workspace/data/Train_dataset/LVIS/lvis_v1_minival_inserted_image_name.json'
with open(ann_path) as f:
    ann_data = json.load(f)
img_root = 'workspace/data/Train_dataset/LVIS'

# Build image info
img_infos = {}
for img in ann_data['images']:
    img_infos[img['id']] = {
        'path': os.path.join(img_root, img['file_name']),
        'width': img['width'],
        'height': img['height']
    }

num_images = 20
img_ids = sorted(img_infos.keys())[:num_images]

# Collect predictions with category info
all_predictions = []
label_counts = defaultdict(int)
total_dets = 0

print(f"\nEvaluating on {num_images} images...")

for img_id in tqdm(img_ids):
    info = img_infos[img_id]
    if not os.path.exists(info['path']):
        continue
    
    try:
        data = pipeline(dict(img_path=info['path'], texts=[texts]))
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
                
                score_thresh = 0.05
                mask = scores >= score_thresh
                bboxes = bboxes[mask]
                scores = scores[mask]
                labels = labels[mask]
                
                for i in range(len(bboxes)):
                    x1, y1, x2, y2 = bboxes[i]
                    cat_id = int(labels[i]) + 1  # Convert to LVIS 1-indexed
                    all_predictions.append({
                        'image_id': img_id,
                        'category_id': cat_id,
                        'bbox': [float(x1), float(y1), float(x2-x1), float(y2-y1)],
                        'score': float(scores[i])
                    })
                    label_counts[labels[i]] += 1
                total_dets += len(bboxes)
    except Exception as e:
        print(f"Error on img {img_id}: {e}")
        continue

print(f"\nTotal predictions: {total_dets}")
print(f"\nCategory distribution (top 20):")
for label, cnt in sorted(label_counts.items(), key=lambda x: -x[1])[:20]:
    cat_id = label + 1
    name = class_names[label] if label < len(class_names) else f"unknown({label})"
    print(f"  class {label} (LVIS id={cat_id}, '{name[:30]}'): {cnt} detections")

# Now check GT categories
print("\n" + "="*60)
print("Ground Truth Categories in these images:")
print("="*60)

all_gt_anns = ann_data['annotations']
img_ids_set = set(img_ids)
gt_anns = [gt for gt in all_gt_anns if gt['image_id'] in img_ids_set]

gt_cat_counts = defaultdict(int)
for gt in gt_anns:
    gt_cat_counts[gt['category_id']] += 1

print(f"Total GT: {len(gt_anns)}")
print(f"\nGT category distribution (top 20):")
for cat_id, cnt in sorted(gt_cat_counts.items(), key=lambda x: -x[1])[:20]:
    name = class_names[cat_id - 1] if (cat_id - 1) < len(class_names) else f"unknown({cat_id})"
    print(f"  LVIS id={cat_id} ('{name[:30]}'): {cnt} GT boxes")

# Check overlap
print("\n" + "="*60)
print("Checking overlap between predictions and GT:")
print("="*60)

pred_cats = set(label_counts.keys())
gt_cats = set(cat_id - 1 for cat_id in gt_cat_counts.keys())  # Convert GT to 0-indexed

overlap = pred_cats & gt_cats
print(f"Predicted categories: {len(pred_cats)}")
print(f"GT categories: {len(gt_cats)}")
print(f"Overlapping categories: {len(overlap)}")

if overlap:
    print(f"\nOverlapping categories: {sorted(overlap)[:20]}...")
