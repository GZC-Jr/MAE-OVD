#!/usr/bin/env python3
"""Compare baseline and MAE-OVD."""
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

def build_model(ckpt_path, label):
    cfg = Config.fromfile(
        str(WORKSPACE_CODE / 'YOLO-World'/configs/pretrain/'
        'yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py')
    cfg.model.backbone.text_model.model_name = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'
    cfg.model.backbone.text_model.frozen_modules = ['all']
    
    init_default_scope('mmyolo')
    model = MODELS.build(cfg.model)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = ckpt.get('state_dict', ckpt)
    result = model.load_state_dict(sd, strict=False)
    print(f"  Loaded: missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)}")
    model = model.to('cuda').eval()
    return model

# Load texts
with open(str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json') as f:
    class_texts = json.load(f)
texts_flat = [c[0] if isinstance(c, list) else c for c in class_texts]

# Build baseline
print("\n=== Baseline YOLO-World ===")
baseline_path = str(WORKSPACE_CODE / 'YOLO-World'/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'
baseline = build_model(baseline_path, "Baseline")
baseline.reparameterize([texts_flat])

# Build MAE-OVD
print("\n=== MAE-OVD ===")
mae_path = 'work_dirs/mae_pretrain_v2l_obj365/backbone_extracted/iter_245000.pth'
mae_model = build_model(mae_path, "MAE-OVD")
mae_model.reparameterize([texts_flat])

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

# Load one image
img_path = 'workspace/data/Train_dataset/LVIS/val2017/000000397133.jpg'
data = pipeline(dict(img_path=img_path, texts=[texts_flat]))
inputs = data['inputs'].unsqueeze(0).cuda().float()
inputs = inputs[:, [2, 1, 0], :, :] - 114.0
data_samples = [data['data_samples']]

# Get predictions from both
print("\n=== Testing on one image ===")

# Baseline
with torch.no_grad():
    results_base = baseline.predict(inputs, data_samples, rescale=True)

if len(results_base) > 0:
    result = results_base[0]
    if hasattr(result, 'pred_instances') and len(result.pred_instances.bboxes) > 0:
        scores = result.pred_instances.scores.cpu().numpy()
        labels = result.pred_instances.labels.cpu().numpy()
        
        # Filter by score
        mask = scores >= 0.05
        scores = scores[mask]
        labels = labels[mask]
        
        print(f"\nBaseline predictions: {len(scores)}")
        top10 = np.argsort(-scores)[:10]
        for i in top10:
            name = texts_flat[labels[i]]
            print(f"  class {labels[i]} ('{name[:30]}'), score={scores[i]:.4f}")

# MAE-OVD
with torch.no_grad():
    results_mae = mae_model.predict(inputs, data_samples, rescale=True)

if len(results_mae) > 0:
    result = results_mae[0]
    if hasattr(result, 'pred_instances') and len(result.pred_instances.bboxes) > 0:
        scores = result.pred_instances.scores.cpu().numpy()
        labels = result.pred_instances.labels.cpu().numpy()
        
        # Filter by score
        mask = scores >= 0.05
        scores = scores[mask]
        labels = labels[mask]
        
        print(f"\nMAE-OVD predictions: {len(scores)}")
        top10 = np.argsort(-scores)[:10]
        for i in top10:
            name = texts_flat[labels[i]]
            print(f"  class {labels[i]} ('{name[:30]}'), score={scores[i]:.4f}")

# GT for this image
print("\nGT for this image:")
with open('workspace/data/Train_dataset/LVIS/lvis_v1_minival_inserted_image_name.json') as f:
    ann_data = json.load(f)
gt = [g for g in ann_data['annotations'] if g['image_id'] == 397133]
gt_cats = sorted(set(g['category_id'] for g in gt))
for cat_id in gt_cats:
    name = class_texts[cat_id - 1][0] if cat_id <= len(class_texts) else "unknown"
    print(f"  {cat_id}: {name}")
