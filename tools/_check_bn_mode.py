#!/usr/bin/env python3
"""Check BatchNorm modes."""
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

# Check BatchNorm states
head = model.bbox_head
head_module = head.head_module

print("=== BatchNorm States ===")
for i, cls_contrast in enumerate(head_module.cls_contrasts):
    norm = cls_contrast.norm
    print(f"\nLevel {i} norm ({type(norm).__name__}):")
    print(f"  training: {norm.training}")
    print(f"  track_running_stats: {norm.track_running_stats}")
    print(f"  running_mean: {norm.running_mean[:5]}...")
    print(f"  running_var: {norm.running_var[:5]}...")
    print(f"  momentum: {norm.momentum}")

# Test forward in train vs eval mode
print("\n=== Testing forward in train vs eval mode ===")

# Set to train mode
model.train()
head = model.bbox_head
head_module = head.head_module

# Check BN training state
print("\nIn TRAIN mode:")
for i, cls_contrast in enumerate(head_module.cls_contrasts):
    print(f"  Level {i} norm.training: {cls_contrast.norm.training}")

# Set to eval mode
model.eval()
head = model.bbox_head
head_module = head.head_module

print("\nIn EVAL mode:")
for i, cls_contrast in enumerate(head_module.cls_contrasts):
    print(f"  Level {i} norm.training: {cls_contrast.norm.training}")

# Load text features and test forward
with open(str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json') as f:
    class_texts = json.load(f)
texts_flat = [c[0] if isinstance(c, list) else c for c in class_texts]

model.reparameterize([texts_flat])

# Create test input
img_feat = torch.randn(1, 256, 80, 80).cuda()
txt_feat = model.text_feats
if isinstance(txt_feat, tuple):
    txt_feat = txt_feat[0]

# Forward in eval mode
model.eval()
with torch.no_grad():
    cls_contrast = head_module.cls_contrasts[0]
    output_eval = cls_contrast(img_feat, txt_feat)
    print(f"\nEval mode output: mean={output_eval.mean().item():.4f}, std={output_eval.std().item():.4f}")

# Forward in train mode
model.train()
with torch.no_grad():  # Still use no_grad for fair comparison
    cls_contrast = head_module.cls_contrasts[0]
    output_train = cls_contrast(img_feat, txt_feat)
    print(f"Train mode output: mean={output_train.mean().item():.4f}, std={output_train.std().item():.4f}")

print(f"\nDifference: {(output_eval - output_train).abs().mean().item():.6f}")
