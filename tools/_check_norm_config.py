#!/usr/bin/env python3
"""Check the norm layer configuration."""
import sys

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

print("\n=== Config ===")
print(f"text_channels: {cfg.text_channels}")
print(f"head_module embed_dims: {cfg.model.bbox_head.head_module.embed_dims}")

init_default_scope('mmyolo')
model = MODELS.build(cfg.model)

# Check the head
head = model.bbox_head
head_module = head.head_module

print(f"\n=== Built Model ===")
print(f"head_module.embed_dims: {head_module.embed_dims}")
print(f"head.num_classes: {head.num_classes}")

# Check cls_preds input channels
for i, cls_pred in enumerate(head_module.cls_preds):
    print(f"\nLevel {i} cls_preds:")
    first_conv = cls_pred[0] if hasattr(cls_pred, '__getitem__') else cls_pred
    if hasattr(first_conv, 'conv_feat'):
        print(f"  conv_feat.in_channels: {first_conv.conv_feat.in_channels}")
    if hasattr(first_conv, 'conv'):
        print(f"  conv.in_channels: {first_conv.conv.in_channels}")

# Check cls_contrasts norm
for i, cls_contrast in enumerate(head_module.cls_contrasts):
    print(f"\nLevel {i} cls_contrast:")
    print(f"  type: {type(cls_contrast).__name__}")
    if hasattr(cls_contrast, 'norm'):
        norm = cls_contrast.norm
        print(f"  norm.num_features: {norm.num_features}")
        print(f"  norm.running_mean.numel: {norm.running_mean.numel()}")

# Check checkpoint loading
print("\n=== Checkpoint Loading ===")
ckpt_path = str(WORKSPACE_CODE / 'YOLO-World'/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'
import torch
ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
sd = ckpt.get('state_dict', ckpt)

# Check BN parameters in checkpoint
for key in sorted(sd.keys()):
    if 'cls_contrast' in key and 'norm' in key.lower():
        print(f"  {key}: shape={sd[key].shape}")

# Check what the model loaded
result = model.load_state_dict(sd, strict=False)
print(f"\nMissing keys (first 5): {result.missing_keys[:5]}")
print(f"Unexpected keys (first 5): {result.unexpected_keys[:5]}")

# Check BN parameters after loading
print("\n=== After Loading ===")
head = model.bbox_head
head_module = head.head_module

for i, cls_contrast in enumerate(head_module.cls_contrasts):
    norm = cls_contrast.norm
    print(f"\nLevel {i} norm after loading:")
    print(f"  num_features: {norm.num_features}")
    print(f"  running_mean.numel: {norm.running_mean.numel()}")
