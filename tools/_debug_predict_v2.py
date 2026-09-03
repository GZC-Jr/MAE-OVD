#!/usr/bin/env python3
"""Debug prediction with proper memory cleanup."""
import sys, os, json, gc
import numpy as np
import torch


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

# Clear GPU memory
torch.cuda.empty_cache()
gc.collect()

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
ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
sd = ckpt.get('state_dict', ckpt)
result = model.load_state_dict(sd, strict=False)
print(f"Loaded: missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)}")

model = model.to('cuda').eval()

# Prepare texts: List[List[str]] format
texts = [[c[0] if isinstance(c, list) else c] for c in class_texts]  # Each class in its own list
texts_flat = [c[0] if isinstance(c, list) else c for c in class_texts]  # Flat for convenience

# Reparameterize
print("\nReparameterizing model...")
model.reparameterize([texts_flat])
print(f"  model.reparameterized: {model.reparameterized}")
print(f"  model.text_feats.shape: {model.text_feats.shape}")

# Pipeline
pipeline = Compose([
    dict(type='LoadImageFromFile'),
    dict(type='YOLOv5KeepRatioResize', scale=(640, 640)),  # Smaller for memory
    dict(type='LetterResize', scale=(640, 640),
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

img_infos = {}
for img in ann_data['images']:
    img_infos[img['id']] = {
        'path': os.path.join(img_root, img['file_name']),
        'width': img['width'],
        'height': img['height']
    }

# Test on a few images
num_images = 5
img_ids = sorted(img_infos.keys())[:num_images]

print(f"\nProcessing {num_images} images...")

# Collect predictions
all_predictions = []
label_counts = {}

for img_id in tqdm(img_ids, desc="Processing"):
    info = img_infos[img_id]
    if not os.path.exists(info['path']):
        continue
    
    try:
        # Process image
        data = pipeline(dict(img_path=info['path'], texts=texts))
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
                    cat_id = int(labels[i]) + 1
                    all_predictions.append({
                        'image_id': img_id,
                        'category_id': cat_id,
                        'bbox': [float(x1), float(y1), float(x2-x1), float(y2-y1)],
                        'score': float(scores[i])
                    })
                    label = int(labels[i])
                    label_counts[label] = label_counts.get(label, 0) + 1
                
                # Free memory
                del inputs, results
                torch.cuda.empty_cache()
    except Exception as e:
        print(f"Error on img {img_id}: {e}")
        continue

print(f"\nTotal predictions: {len(all_predictions)}")

# Show class distribution
print(f"\nTop 20 predicted classes:")
sorted_labels = sorted(label_counts.items(), key=lambda x: -x[1])[:20]
for label, cnt in sorted_labels:
    name = class_names[label] if label < len(class_names) else f"unknown({label})"
    print(f"  class {label} (LVIS id={label+1}, '{name[:30]}'): {cnt} detections")

# Check GT for these images
print("\n" + "="*60)
all_gt_anns = ann_data['annotations']
img_ids_set = set(img_ids)
gt_anns = [gt for gt in all_gt_anns if gt['image_id'] in img_ids_set]

print(f"Ground Truth in these images:")
gt_cat_counts = {}
for gt in gt_anns:
    cat_id = gt['category_id']  # LVIS is 1-indexed
    gt_label = cat_id - 1  # Convert to 0-indexed
    gt_cat_counts[gt_label] = gt_cat_counts.get(gt_label, 0) + 1

print(f"Total GT: {len(gt_anns)}")
sorted_gt = sorted(gt_cat_counts.items(), key=lambda x: -x[1])[:20]
for label, cnt in sorted_gt:
    name = class_names[label] if label < len(class_names) else f"unknown({label})"
    print(f"  class {label} (LVIS id={label+1}, '{name[:30]}'): {cnt} GT boxes")

# Check overlap
pred_labels = set(label_counts.keys())
gt_labels = set(gt_cat_counts.keys())
overlap = pred_labels & gt_labels
print(f"\nOverlap: {len(overlap)} classes")
if overlap:
    for label in sorted(overlap)[:10]:
        name = class_names[label] if label < len(class_names) else f"unknown"
        print(f"  class {label} ('{name[:30]}'): pred={label_counts.get(label, 0)}, GT={gt_cat_counts.get(label, 0)}")
