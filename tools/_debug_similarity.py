#!/usr/bin/env python3
"""Debug similarity computation."""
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

# Test text embeddings
print("\n--- Testing text embedding computation ---")
test_classes = 10
texts = [[class_names[i] for i in range(test_classes)]]
print(f"Testing with {test_classes} classes: {texts[0]}")

# Encode texts
model.reparameterize(texts)
txt_feats = model.text_feats
print(f"txt_feats type: {type(txt_feats)}")
print(f"txt_feats shape: {txt_feats.shape}")

# The issue: text_feats is a tuple or list of tensors!
if isinstance(txt_feats, (list, tuple)):
    print(f"\nIt's a {type(txt_feats)} with {len(txt_feats)} elements")
    for i, t in enumerate(txt_feats):
        print(f"  txt_feats[{i}].shape = {t.shape}")
    # Use the first element
    txt_feats = txt_feats[0]

print(f"\nUsing txt_feats shape: {txt_feats.shape}")

# Normalize like ContrastiveHead does
txt_feats_norm = F.normalize(txt_feats, dim=-1, p=2)
print(f"txt_feats_norm shape: {txt_feats_norm.shape}")

# Test with random image features
print("\n--- Testing similarity computation ---")
# Simulate image features from different levels
batch, channel, height, width = 1, 512, 80, 80
img_feat = torch.randn(batch, channel, height, width).cuda()
img_feat_norm = F.normalize(img_feat, dim=1, p=2)
print(f"img_feat shape: {img_feat.shape}")

# Compute similarity using einsum (like ContrastiveHead)
similarity = torch.einsum('bchw,bkc->bkhw', img_feat_norm, txt_feats_norm)
print(f"Similarity shape (cls, h, w): {similarity.shape}")

# Get max similarity per position
max_sim, max_cls = similarity.max(dim=1)
print(f"max_sim shape: {max_sim.shape}")
print(f"max_cls shape: {max_cls.shape}")

# Check what class is predicted most
unique, counts = torch.unique(max_cls, return_counts=True)
print(f"\nPredicted classes in first feature map:")
for cls, cnt in zip(unique.tolist(), counts.tolist()):
    print(f"  class {cls} ('{class_names[cls]}'): {cnt} positions")

# Check the first few positions
print(f"\nFirst 10 positions:")
for i in range(10):
    h, w = i // 8, i % 8
    if h < max_sim.shape[1] and w < max_sim.shape[2]:
        print(f"  pos ({h},{w}): max_cls={max_cls[0,h,w].item()}, max_sim={max_sim[0,h,w].item():.3f}")

# Check similarity for specific classes
print(f"\nSimilarity values for different classes at position (0,0):")
for cls in range(min(5, test_classes)):
    sim_val = similarity[0, cls, 0, 0].item()
    print(f"  class {cls} ('{class_names[cls]}'): {sim_val:.3f}")

# Now test with actual model output
print("\n--- Testing with real image ---")
from PIL import Image
import numpy as np

img = Image.open(str(WORKSPACE_CODE / 'MAE-OVD'/data/coco/val2017/000000397133.jpg').convert('RGB')
img_np = np.array(img)
mean = np.array([114.0, 114.0, 114.0], dtype=np.float32)
img_f = img_np.astype(np.float32) / 255.0
img_f = img_f[..., ::-1]  # RGB to BGR
img_f = img_f - mean
img_t = torch.from_numpy(img_f).permute(2, 0, 1).float().unsqueeze(0).cuda()

with torch.no_grad():
    # Get image features
    img_feats = model.extract_feat(img_t)
    print(f"Image features:")
    for i, f in enumerate(img_feats):
        print(f"  level {i}: {f.shape}")

# Test the head's contrastive computation
print("\n--- Testing head forward ---")
head = model.bbox_head
print(f"head.num_classes: {head.num_classes}")

# Get head module
head_module = head.head_module
print(f"head_module type: {type(head_module)}")

# Get cls_contrasts
cls_contrast = head_module.cls_contrasts[0]
print(f"cls_contrast type: {type(cls_contrast)}")

# Test forward_single
with torch.no_grad():
    img_feat_level = img_feats[0]  # P3 level
    print(f"\nUsing level 0 features: {img_feat_level.shape}")
    
    # Apply cls_pred
    cls_pred = head_module.cls_preds[0]
    cls_embed = cls_pred(img_feat_level)
    print(f"cls_embed shape: {cls_embed.shape}")
    
    # Apply cls_contrast
    cls_contrast = head_module.cls_contrasts[0]
    print(f"Using txt_feats: {txt_feats.shape}")
    cls_logit = cls_contrast(cls_embed, txt_feats)
    print(f"cls_logit shape: {cls_logit.shape}")

# Check cls_logit values
print(f"\ncls_logit statistics:")
print(f"  min: {cls_logit.min().item():.3f}")
print(f"  max: {cls_logit.max().item():.3f}")
print(f"  mean: {cls_logit.mean().item():.3f}")

# Get predicted class for each position
max_cls_head, max_score_head = cls_logit.max(dim=1)
print(f"\nPredicted classes from head:")
unique, counts = torch.unique(max_cls_head, return_counts=True)
for cls, cnt in sorted(zip(unique.tolist(), counts.tolist()), key=lambda x: -x[1])[:10]:
    print(f"  class {cls} ('{class_names[cls]}'): {cnt} positions")
