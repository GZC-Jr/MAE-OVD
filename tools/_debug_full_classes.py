#!/usr/bin/env python3
"""Debug similarity with full classes."""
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
texts = [class_names[:100]]  # Test with first 100 classes
print(f"Testing with {len(texts[0])} classes")

# Encode texts
model.reparameterize(texts)
txt_feats = model.text_feats
print(f"txt_feats shape before check: {txt_feats.shape if hasattr(txt_feats, 'shape') else type(txt_feats)}")

# Check if text_feats is a tuple
if isinstance(txt_feats, tuple):
    txt_feats = txt_feats[0]
    print(f"After tuple extract: {txt_feats.shape}")
    
print(f"\ntxt_feats final shape: {txt_feats.shape}")

# Random image features for testing
batch, channel, height, width = 1, 512, 80, 80
img_feat = torch.randn(batch, channel, height, width).cuda()
img_feat_norm = F.normalize(img_feat, dim=1, p=2)
txt_feats_norm = F.normalize(txt_feats, dim=-1, p=2)

print(f"img_feat_norm shape: {img_feat_norm.shape}")
print(f"txt_feats_norm shape: {txt_feats_norm.shape}")

# Compute similarity
similarity = torch.einsum('bchw,bkc->bkhw', img_feat_norm, txt_feats_norm)
print(f"Similarity shape: {similarity.shape}")

# Get max similarity per position
max_sim, max_cls = similarity.max(dim=1)
print(f"max_sim shape: {max_sim.shape}")
print(f"max_cls shape: {max_cls.shape}")

# Check class distribution
unique, counts = torch.unique(max_cls, return_counts=True)
print(f"\nUnique classes predicted: {len(unique)}")
print(f"Top 10 classes:")
for cls, cnt in sorted(zip(unique.tolist(), counts.tolist()), key=lambda x: -x[1])[:10]:
    print(f"  class {cls} ('{class_names[cls]}'): {cnt} positions")

# Check similarity values
print(f"\nSimilarity statistics:")
print(f"  min: {similarity.min().item():.3f}")
print(f"  max: {similarity.max().item():.3f}")
print(f"  mean: {similarity.mean().item():.3f}")

# Now test with actual head
print("\n" + "="*60)
print("Testing with head forward:")
print("="*60)

head = model.bbox_head
print(f"head.num_classes: {head.num_classes}")

# Test head forward
with torch.no_grad():
    img_feats = (img_feat, torch.randn(1, 512, 40, 40).cuda(), torch.randn(1, 512, 20, 20).cuda(), torch.randn(1, 512, 10, 10).cuda())
    
    # Head expects txt_feats to be the raw embeddings
    print(f"Calling head forward with txt_feats shape: {txt_feats.shape}")
    
    try:
        outs = head(img_feats, txt_feats)
        print(f"Head output shapes: {[o.shape for o in outs]}")
        
        # Check cls_logit
        cls_logit = outs[0]
        print(f"\ncls_logit shape: {cls_logit.shape}")
        print(f"cls_logit min/max/mean: {cls_logit.min().item():.3f} / {cls_logit.max().item():.3f} / {cls_logit.mean().item():.3f}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
