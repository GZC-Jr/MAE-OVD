#!/usr/bin/env python3
"""Debug similarity computation."""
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

torch.cuda.empty_cache()
gc.collect()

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

ckpt_path = str(WORKSPACE_CODE / 'YOLO-World'/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'
ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
sd = ckpt.get('state_dict', ckpt)
result = model.load_state_dict(sd, strict=False)
print(f"Loaded: missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)}")

model = model.to('cuda').eval()

texts_flat = [c[0] if isinstance(c, list) else c for c in class_texts]
model.reparameterize([texts_flat])
print(f"Reparameterized: {model.reparameterized}")

# Get text features
txt_feats = model.text_feats  # Shape: (1, 1203, 512)
if isinstance(txt_feats, tuple):
    txt_feats = txt_feats[0]
print(f"Text features shape: {txt_feats.shape}")  # Should be (1, 1203, 512)

# Test with a real image
print("\n--- Testing with real image ---")
from PIL import Image

img_path = 'workspace/data/Train_dataset/LVIS/val2017/000000397133.jpg'
img = Image.open(img_path).convert('RGB')
img_np = np.array(img)
print(f"Image shape: {img_np.shape}")

# Preprocess
mean = np.array([114.0, 114.0, 114.0], dtype=np.float32)
img_f = img_np.astype(np.float32) / 255.0
img_f = img_f[..., ::-1]  # RGB to BGR
img_f = img_f - mean
img_t = torch.from_numpy(img_f).permute(2, 0, 1).float().unsqueeze(0).cuda()

# Get image features
with torch.no_grad():
    img_feats = model.backbone.forward_image(img_t)
    print(f"Image features: {[f.shape for f in img_feats]}")

# Use P3 features (level 0)
feat_p3 = img_feats[0]  # Shape: (B, C, H, W)
print(f"P3 features shape: {feat_p3.shape}")

# Normalize features like ContrastiveHead does
feat_norm = F.normalize(feat_p3, dim=1, p=2)  # (B, C, H, W)
txt_norm = F.normalize(txt_feats, dim=-1, p=2)  # (B, K, C)

print(f"Normalized img shape: {feat_norm.shape}")
print(f"Normalized txt shape: {txt_norm.shape}")

# Compute similarity: (B, C, H, W) x (B, K, C) -> (B, K, H, W)
# Using einsum: 'bchw,bkc->bkhw'
sim = torch.einsum('bchw,bkc->bkhw', feat_norm, txt_norm)
print(f"\nSimilarity shape: {sim.shape}")  # (1, 1203, H, W)
print(f"Similarity range: [{sim.min().item():.3f}, {sim.max().item():.3f}]")

# Get max class per position
max_sim, max_cls = sim.max(dim=1)  # (B, H, W)
print(f"max_cls shape: {max_cls.shape}")

# Count predictions
unique, counts = torch.unique(max_cls, return_counts=True)
print(f"\nUnique classes: {len(unique)}")
top_classes = torch.argsort(counts, descending=True)[:15]
print("Top 15 predicted classes (by position count):")
for idx in top_classes:
    cls = unique[idx].item()
    cnt = counts[idx].item()
    name = class_names[cls] if cls < len(class_names) else "unknown"
    pct = 100 * cnt / (max_cls.numel())
    print(f"  class {cls} ('{name[:25]}'): {cnt} positions ({pct:.1f}%)")

# Check similarity scores for top predictions
print("\n--- Checking similarity scores ---")
for idx in top_classes[:5]:
    cls = unique[idx].item()
    name = class_names[cls] if cls < len(class_names) else "unknown"
    mask = (max_cls == cls)
    cls_sims = max_sim[mask]
    print(f"  class {cls} ('{name}'): max_sim={cls_sims.max().item():.3f}, mean={cls_sims.mean().item():.3f}")

# Check similarity for GT classes
print("\n--- Checking GT classes ---")
# Get GT for this image
ann_path = 'workspace/data/Train_dataset/LVIS/lvis_v1_minival_inserted_image_name.json'
with open(ann_path) as f:
    ann_data = json.load(f)

img_id = 397133  # This image's ID
img_gt = [gt for gt in ann_data['annotations'] if gt['image_id'] == img_id]
gt_cat_ids = set(gt['category_id'] for gt in img_gt)
print(f"GT categories: {gt_cat_ids}")

# Convert to 0-indexed labels
gt_labels = [cat_id - 1 for cat_id in gt_cat_ids]
gt_names = [class_names[l] for l in gt_labels if l < len(class_names)]
print(f"GT class names: {gt_names}")

# Check similarity for GT classes
for label, name in zip(gt_labels, gt_names):
    if label < num_classes:
        cls_sim = sim[0, label, :, :]
        print(f"  '{name}' (idx={label}): max={cls_sim.max().item():.3f}, mean={cls_sim.mean().item():.3f}")
