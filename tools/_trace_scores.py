#!/usr/bin/env python3
"""Trace score computation step by step."""
import sys, os, json, gc
import numpy as np
import torch
import copy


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
from mmdet.structures import SampleList

torch.cuda.empty_cache()
gc.collect()

# Load LVIS class names
with open(str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json') as f:
    class_texts = json.load(f)
num_classes = len(class_texts)
class_names = [c[0] if isinstance(c, list) else c for c in class_texts]
texts_flat = [c[0] if isinstance(c, list) else c for c in class_texts]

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

model.reparameterize([texts_flat])
print(f"Reparameterized: {model.reparameterized}")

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
texts_input = [[c[0] if isinstance(c, list) else c] for c in class_texts]

data = pipeline(dict(img_path=img_path, texts=texts_input))
inputs = data['inputs'].unsqueeze(0).cuda().float()
inputs = inputs[:, [2, 1, 0], :, :] - 114.0
data_samples = [data['data_samples']]

# Manually trace the prediction
print("\n=== Manual Prediction Trace ===")

# Step 1: Extract features
img_feats, txt_feats = model.extract_feat(inputs, data_samples)
print(f"1. img_feats: {[f.shape for f in img_feats]}")
print(f"   txt_feats: {txt_feats.shape if txt_feats is not None else 'None'}")

# Step 2: Forward through head
head = model.bbox_head
print(f"\n2. Head config:")
print(f"   head.num_classes: {head.num_classes}")
print(f"   head.test_cfg: {head.test_cfg}")
print(f"   multi_label: {head.test_cfg.multi_label}")

# Step 3: Get head outputs
cls_scores_list, bbox_preds_list = head(img_feats, txt_feats)
print(f"\n3. Head outputs:")
for i, (cls_s, bbox_p) in enumerate(zip(cls_scores_list, bbox_preds_list)):
    print(f"   Level {i}: cls_scores={cls_s.shape}, bbox_preds={bbox_p.shape}")

# Step 4: Check raw cls_scores
cls_scores_raw = cls_scores_list[0]  # Level 0
print(f"\n4. Raw cls_scores (Level 0):")
print(f"   shape: {cls_scores_raw.shape}")
print(f"   min/max before sigmoid: {cls_scores_raw.min().item():.4f} / {cls_scores_raw.max().item():.4f}")

# Apply sigmoid like predict_by_feat does
cls_scores_sigmoid = cls_scores_raw.sigmoid()
print(f"   min/max after sigmoid: {cls_scores_sigmoid.min().item():.4f} / {cls_scores_sigmoid.max().item():.4f}")

# Step 5: Compare with actual prediction
print("\n5. Calling predict_by_feat directly...")

# Prepare batch_img_metas
batch_img_metas = [data_samples[0].metainfo]
print(f"   batch_img_metas: {batch_img_metas[0].keys()}")

# Call predict_by_feat
predictions = head.predict_by_feat(
    cls_scores_list,
    bbox_preds_list,
    batch_img_metas=batch_img_metas,
    rescale=True,
    with_nms=True
)

print(f"\n6. Prediction result:")
pred = predictions[0]
print(f"   num bboxes: {len(pred.bboxes)}")
if len(pred.bboxes) > 0:
    print(f"   scores range: {pred.scores.min().item():.4f} / {pred.scores.max().item():.4f}")
    print(f"   labels unique: {len(torch.unique(pred.labels))}")
    
    # Check top predictions
    top_k = 10
    scores_sorted, idx = pred.scores.sort(descending=True)
    labels_sorted = pred.labels[idx]
    
    print(f"\n   Top {top_k} predictions:")
    for i in range(min(top_k, len(pred.scores))):
        score = scores_sorted[i].item()
        label = labels_sorted[i].item()
        name = class_names[label] if label < len(class_names) else "unknown"
        print(f"     [{i}] label={label} ('{name[:20]}'), score={score:.4f}")

# Step 7: Test without NMS
print("\n7. Testing without NMS...")
pred_no_nms = head.predict_by_feat(
    cls_scores_list,
    bbox_preds_list,
    batch_img_metas=batch_img_metas,
    rescale=True,
    with_nms=False
)

pred_nn = pred_no_nms[0]
print(f"   num bboxes (no NMS): {len(pred_nn.bboxes)}")
if len(pred_nn.bboxes) > 0:
    print(f"   scores range: {pred_nn.scores.min().item():.4f} / {pred_nn.scores.max().item():.4f}")
