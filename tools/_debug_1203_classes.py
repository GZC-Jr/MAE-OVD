#!/usr/bin/env python3
"""Debug with 1203 classes."""
import sys, os, json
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

# Load LVIS class names
with open(str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json') as f:
    class_texts = json.load(f)

num_classes = len(class_texts)
class_names = [c[0] if isinstance(c, list) else c for c in class_texts]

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

# Test with full classes
texts = [class_names]
print(f"Testing with {len(texts[0])} classes")

# Check num_test_classes before reparameterize
print(f"\nBefore reparameterize:")
print(f"  model.num_test_classes: {model.num_test_classes}")
print(f"  model.bbox_head.num_classes: {model.bbox_head.num_classes}")

# Encode texts
model.reparameterize(texts)
print(f"\nAfter reparameterize:")
print(f"  model.num_test_classes: {model.num_test_classes}")
print(f"  model.bbox_head.num_classes: {model.bbox_head.num_classes}")

txt_feats = model.text_feats
print(f"txt_feats shape: {txt_feats.shape if hasattr(txt_feats, 'shape') else type(txt_feats)}")

# Random image features
batch, channel, height, width = 1, 512, 80, 80
img_feat = torch.randn(batch, channel, height, width).cuda()
img_feat_norm = F.normalize(img_feat, dim=1, p=2)
txt_feats_norm = F.normalize(txt_feats, dim=-1, p=2)

# Compute similarity
print("\n--- Computing similarity ---")
similarity = torch.einsum('bchw,bkc->bkhw', img_feat_norm, txt_feats_norm)
print(f"Similarity shape: {similarity.shape}")

# Get max
max_sim, max_cls = similarity.max(dim=1)
print(f"max_cls shape: {max_cls.shape}")

# Check class distribution
unique, counts = torch.unique(max_cls, return_counts=True)
print(f"\nUnique classes predicted: {len(unique)}")

# Count how many positions predict each class
print(f"\nClass prediction counts (all classes with count > 100):")
large_counts = [(cls, cnt) for cls, cnt in zip(unique.tolist(), counts.tolist()) if cnt > 100]
for cls, cnt in sorted(large_counts, key=lambda x: -x[1])[:20]:
    print(f"  class {cls} ('{class_names[cls]}'): {cnt} positions")

# Check similarity for class 0 specifically
print(f"\n--- Checking class 0 specifically ---")
cls0_sim = similarity[0, 0, :, :]
print(f"Class 0 similarity: min={cls0_sim.min().item():.3f}, max={cls0_sim.max().item():.3f}, mean={cls0_sim.mean().item():.3f}")

# Compare with a few other classes
for cls in [0, 1, 2, 10, 100, 1000]:
    cls_sim = similarity[0, cls, :, :]
    print(f"Class {cls}: min={cls_sim.min().item():.3f}, max={cls_sim.max().item():.3f}, mean={cls_sim.mean().item():.3f}")

# Check if class 0 dominates
print(f"\n--- Checking dominance ---")
# Count how many times each class is the max
cls_counts = torch.zeros(num_classes)
for cls in range(num_classes):
    cls_counts[cls] = (max_cls == cls).sum().item()

top_classes = torch.argsort(cls_counts, descending=True)[:20]
print("Top 20 classes by frequency:")
for cls in top_classes:
    cnt = cls_counts[cls].item()
    print(f"  class {cls.item()} ('{class_names[cls.item()]}'): {int(cnt)} positions ({100*cnt/num_classes:.1f}% of positions)")
