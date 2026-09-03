#!/usr/bin/env python3
"""Test cls_contrast with correct input."""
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

# Load text
with open(str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json') as f:
    class_texts = json.load(f)
texts_flat = [c[0] if isinstance(c, list) else c for c in class_texts]

model.reparameterize([texts_flat])

# Get head modules
head = model.bbox_head
head_module = head.head_module

# Test cls_contrast with CORRECT input (512 channels)
cls_pred = head_module.cls_preds[0]  # Level 0 cls_pred
cls_contrast = head_module.cls_contrasts[0]

print("=== Testing cls_contrast forward ===")

# Create 256-channel input (like backbone output for level 0)
img_feat_256 = torch.randn(1, 256, 80, 80).cuda()
txt_feat = model.text_feats
if isinstance(txt_feat, tuple):
    txt_feat = txt_feat[0]

# First pass through cls_pred to get 512 channels
cls_embed = cls_pred(img_feat_256)
print(f"cls_embed shape: {cls_embed.shape}")

# Now pass through cls_contrast
cls_logit = cls_contrast(cls_embed, txt_feat)
print(f"cls_logit shape: {cls_logit.shape}")
print(f"cls_logit range: [{cls_logit.min().item():.4f}, {cls_logit.max().item():.4f}]")

# Apply sigmoid
cls_prob = cls_logit.sigmoid()
print(f"cls_prob range: [{cls_prob.min().item():.4f}, {cls_prob.max().item():.4f}]")

# Compare with real model output
print("\n=== Comparing with real model ===")
from PIL import Image
img_path = 'workspace/data/Train_dataset/LVIS/val2017/000000397133.jpg'
img = Image.open(img_path).convert('RGB')
img_np = np.array(img)
mean = np.array([114.0, 114.0, 114.0], dtype=np.float32)
img_f = img_np.astype(np.float32) / 255.0
img_f = img_f[..., ::-1]
img_f = img_f - mean
img_t = torch.from_numpy(img_f).permute(2, 0, 1).float().unsqueeze(0).cuda()

# Get backbone features
with torch.no_grad():
    backbone_feats = model.backbone.forward_image(img_t)
    print(f"Backbone features: {[f.shape for f in backbone_feats]}")

# Get cls_embed from backbone features
cls_embed_real = cls_pred(backbone_feats[0])
print(f"Real cls_embed shape: {cls_embed_real.shape}")

# Forward through cls_contrast
cls_logit_real = cls_contrast(cls_embed_real, txt_feat)
print(f"Real cls_logit range: [{cls_logit_real.min().item():.4f}, {cls_logit_real.max().item():.4f}]")

# Check sigmoid
cls_prob_real = cls_logit_real.sigmoid()
print(f"Real cls_prob range: [{cls_prob_real.min().item():.4f}, {cls_prob_real.max().item():.4f}]")

# Check stats per class
print(f"\ncls_logit_real statistics:")
for cls_idx in [0, 1, 2, 100, 664, 848]:
    cls_sims = cls_logit_real[0, cls_idx, :, :]
    print(f"  class {cls_idx}: mean={cls_sims.mean().item():.2f}, max={cls_sims.max().item():.2f}")
