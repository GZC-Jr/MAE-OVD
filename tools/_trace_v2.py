#!/usr/bin/env python3
"""Trace prediction with proper preprocessing."""
import sys, os, json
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

torch.cuda.empty_cache()

# Build model
cfg = Config.fromfile(
    str(WORKSPACE_CODE / 'YOLO-World'/configs/pretrain/'
    'yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py')
cfg.model.backbone.text_model.model_name = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'
cfg.model.backbone.text_model.frozen_modules = ['all']

init_default_scope('mmyolo')
model = MODELS.build(cfg.model)

ckpt_path = str(WORKSPACE_CODE / 'YOLO-World'/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'
ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
sd = ckpt.get('state_dict', ckpt)
result = model.load_state_dict(sd, strict=False)
model = model.to('cuda').eval()

# Load texts
with open(str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json') as f:
    class_texts = json.load(f)
texts_flat = [c[0] if isinstance(c, list) else c for c in class_texts]

model.reparameterize([texts_flat])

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

img_path = 'workspace/data/Train_dataset/LVIS/val2017/000000397133.jpg'

# Process image
data = pipeline(dict(img_path=img_path, texts=[texts_flat]))
inputs = data['inputs'].unsqueeze(0).cuda().float()
inputs = inputs[:, [2, 1, 0], :, :] - 114.0
data_samples = [data['data_samples']]

print(f"Input shape: {inputs.shape}")
print(f"Image meta: {data_samples[0].metainfo}")

# Get features
print("\n=== Feature Extraction ===")
with torch.no_grad():
    img_feats, txt_feats = model.extract_feat(inputs, data_samples)
    print(f"Image features: {[f.shape for f in img_feats]}")
    print(f"Text features: {txt_feats.shape}")

# Head forward
head = model.bbox_head
head_module = head.head_module

print("\n=== Head Forward ===")
cls_scores_list, bbox_preds_list = head(img_feats, txt_feats)

for i, (cls_s, bbox_p) in enumerate(zip(cls_scores_list, bbox_preds_list)):
    print(f"Level {i}: cls_scores={cls_s.shape}, bbox_preds={bbox_p.shape}")
    print(f"  cls_scores range: [{cls_s.min().item():.2f}, {cls_s.max().item():.2f}]")

# Check classes
print("\n=== Predicted Classes per Level ===")
for i, cls_s in enumerate(cls_scores_list):
    max_cls = cls_s.argmax(dim=1)
    unique, counts = torch.unique(max_cls, return_counts=True)
    top5 = sorted(zip(unique.tolist(), counts.tolist()), key=lambda x: -x[1])[:5]
    print(f"Level {i}:")
    for cls, cnt in top5:
        print(f"  class {cls} ('{texts_flat[cls][:20]}'): {cnt}")

# Full prediction
print("\n=== Full Prediction ===")
with torch.no_grad():
    results = model.predict(inputs, data_samples, rescale=True)

result = results[0]
print(f"Num detections: {len(result.pred_instances.bboxes)}")
if len(result.pred_instances.bboxes) > 0:
    scores = result.pred_instances.scores.cpu().numpy()
    labels = result.pred_instances.labels.cpu().numpy()
    
    print(f"Score range: [{scores.min():.4f}, {scores.max():.4f}]")
    
    top10 = np.argsort(-scores)[:10]
    print("\nTop 10:")
    for i in top10:
        print(f"  class {labels[i]} ('{texts_flat[labels[i]][:20]}'), score={scores[i]:.4f}")

# Check GT for this image
print("\n=== GT for this image ===")
with open('workspace/data/Train_dataset/LVIS/lvis_v1_minival_inserted_image_name.json') as f:
    ann_data = json.load(f)

img_id = 397133
gt = [g for g in ann_data['annotations'] if g['image_id'] == img_id]
gt_cats = set(g['category_id'] for g in gt)
print(f"GT categories: {sorted(gt_cats)}")
print("GT names:")
for cat_id in sorted(gt_cats):
    name = class_texts[cat_id - 1][0] if cat_id <= len(class_texts) else "unknown"
    print(f"  {cat_id}: {name}")
