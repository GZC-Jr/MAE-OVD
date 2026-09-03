#!/usr/bin/env python3
"""Check logit_scale and score computation."""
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

torch.cuda.empty_cache()
gc.collect()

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

# Check ContrastiveHead
head = model.bbox_head
head_module = head.head_module

print("=== Contrastive Head Check ===")
for i, cls_contrast in enumerate(head_module.cls_contrasts):
    print(f"\nLevel {i} cls_contrast:")
    print(f"  Type: {type(cls_contrast)}")
    if hasattr(cls_contrast, 'logit_scale'):
        ls = cls_contrast.logit_scale.data.item()
        print(f"  logit_scale: {ls:.4f} (exp={np.exp(ls):.4f})")
    if hasattr(cls_contrast, 'bias'):
        bias = cls_contrast.bias.data
        print(f"  bias: min={bias.min().item():.4f}, max={bias.max().item():.4f}")

# Check if the head uses sigmoid or softmax
print("\n=== Checking predict_by_feat ===")
import inspect
predict_by_feat_source = inspect.getsource(head.predict_by_feat)
# Look for sigmoid/softmax
if 'sigmoid' in predict_by_feat_source:
    print("predict_by_feat uses sigmoid!")
if 'softmax' in predict_by_feat_source:
    print("predict_by_feat uses softmax!")

# Check bbox_head predict_by_feat method
print("\n=== bbox_head.predict_by_feat ===")
if hasattr(head, 'predict_by_feat'):
    print(f"predict_by_feat from: {head.predict_by_feat}")
    
# Check YOLOv8Head's predict_by_feat
from mmyolo.models.dense_heads import YOLOv8Head
if hasattr(YOLOv8Head, 'predict_by_feat'):
    print(f"YOLOv8Head.predict_by_feat from: {YOLOv8Head.predict_by_feat}")

# Check bbox_head type
print(f"\nbbox_head type: {type(head)}")
print(f"head_module type: {type(head_module)}")

# Try to trace what happens with scores
print("\n=== Testing raw cls_logit values ===")

# Load class texts
with open(str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json') as f:
    class_texts = json.load(f)
texts_flat = [c[0] if isinstance(c, list) else c for c in class_texts]

model.reparameterize([texts_flat])

# Get text features
txt_feats = model.text_feats
if isinstance(txt_feats, tuple):
    txt_feats = txt_feats[0]
print(f"txt_feats shape: {txt_feats.shape}")

# Create random image features
img_feat = torch.randn(1, 256, 80, 80).cuda()

# Forward through head
with torch.no_grad():
    # Get cls_pred
    cls_pred = head_module.cls_preds[0]
    cls_embed = cls_pred(img_feat)
    print(f"cls_embed shape: {cls_embed.shape}")
    
    # Get cls_contrast
    cls_contrast = head_module.cls_contrasts[0]
    print(f"cls_contrast type: {type(cls_contrast)}")
    
    # Check logit_scale
    logit_scale = cls_contrast.logit_scale.data.item()
    print(f"logit_scale: {logit_scale:.4f}")
    
    # Forward through contrastive head
    cls_logit = cls_contrast(cls_embed, txt_feats)
    print(f"cls_logit shape: {cls_logit.shape}")
    print(f"cls_logit before exp: min={cls_logit.min().item():.4f}, max={cls_logit.max().item():.4f}")
    
    # Apply sigmoid
    cls_prob = torch.sigmoid(cls_logit)
    print(f"cls_prob after sigmoid: min={cls_prob.min().item():.4f}, max={cls_prob.max().item():.4f}")
    
    # Check if this matches what we see in predictions
    print(f"\nRaw cls_logit statistics (before any post-processing):")
    print(f"  mean: {cls_logit.mean().item():.4f}")
    print(f"  std: {cls_logit.std().item():.4f}")
