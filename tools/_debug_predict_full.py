#!/usr/bin/env python3
"""Debug the full prediction pipeline."""
import sys, os, json, gc
import numpy as np
import torch
import torch.nn.functional as F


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
print(f"Loaded: missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)}")

model = model.to('cuda').eval()

# Reparameterize
model.reparameterize([texts_flat])
print(f"Reparameterized: {model.reparameterized}")
print(f"model.texts[0][:5]: {model.texts[0][:5]}")
print(f"model.text_feats.shape: {model.text_feats.shape}")

# Check the model.predict path
print("\n--- Testing model.predict() ---")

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

# Check data_samples
print(f"data_samples[0].texts[:5]: {data_samples[0].texts[:5]}")
print(f"len(data_samples[0].texts): {len(data_samples[0].texts)}")

# Run prediction
with torch.no_grad():
    results = model.predict(inputs, data_samples, rescale=True)

print(f"\nResults: {len(results)}")
if results:
    result = results[0]
    print(f"result type: {type(result)}")
    if hasattr(result, 'pred_instances'):
        inst = result.pred_instances
        print(f"Num bboxes: {len(inst.bboxes)}")
        if len(inst.bboxes) > 0:
            scores = inst.scores.cpu().numpy()
            labels = inst.labels.cpu().numpy()
            
            print(f"\nScore statistics:")
            print(f"  min: {scores.min():.4f}")
            print(f"  max: {scores.max():.4f}")
            print(f"  mean: {scores.mean():.4f}")
            print(f"  >0.05: {(scores > 0.05).sum()}")
            print(f"  >0.1: {(scores > 0.1).sum()}")
            print(f"  >0.3: {(scores > 0.3).sum()}")
            
            print(f"\nTop 20 by score:")
            sorted_idx = np.argsort(-scores)[:20]
            for i in sorted_idx:
                label = int(labels[i])
                score = float(scores[i])
                name = class_names[label] if label < len(class_names) else "unknown"
                print(f"  [{i}] class {label} ('{name[:25]}'), score={score:.3f}")
            
            # Check GT for this image
            print("\n--- GT for this image ---")
            ann_path = 'workspace/data/Train_dataset/LVIS/lvis_v1_minival_inserted_image_name.json'
            with open(ann_path) as f:
                ann_data = json.load(f)
            
            img_id = 397133
            img_gt = [gt for gt in ann_data['annotations'] if gt['image_id'] == img_id]
            gt_cat_ids = sorted(set(gt['category_id'] for gt in img_gt))
            gt_labels = [cat_id - 1 for cat_id in gt_cat_ids]
            gt_names = [class_names[l] for l in gt_labels if l < len(class_names)]
            print(f"GT categories: {gt_cat_ids}")
            print(f"GT names: {gt_names}")
            
            # Check if any GT class is predicted
            print("\nGT class predictions:")
            for cat_id, name in zip(gt_cat_ids, gt_names):
                label = cat_id - 1
                mask = (labels == label)
                if mask.any():
                    gt_scores = scores[mask]
                    print(f"  '{name}': {mask.sum()} predictions, max_score={gt_scores.max():.3f}")
                else:
                    print(f"  '{name}': NOT predicted")
