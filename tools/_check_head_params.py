#!/usr/bin/env python3
"""Check the contrastive head's BatchNorm and logit_scale."""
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
print(f"Loaded: missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)}")

# Check the BNContrastiveHead
head = model.bbox_head
head_module = head.head_module

print("\n=== BNContrastiveHead Analysis ===")

for i, cls_contrast in enumerate(head_module.cls_contrasts):
    print(f"\nLevel {i}:")
    print(f"  Type: {type(cls_contrast).__name__}")
    
    if hasattr(cls_contrast, 'norm'):
        norm = cls_contrast.norm
        print(f"  norm: {type(norm).__name__}")
        if hasattr(norm, 'weight'):
            print(f"    weight: mean={norm.weight.data.mean().item():.4f}, std={norm.weight.data.std().item():.4f}")
        if hasattr(norm, 'bias'):
            print(f"    bias: mean={norm.bias.data.mean().item():.4f}")
        if hasattr(norm, 'running_mean'):
            print(f"    running_mean: mean={norm.running_mean.mean().item():.4f}")
        if hasattr(norm, 'running_var'):
            print(f"    running_var: mean={norm.running_var.mean().item():.4f}")
        if hasattr(norm, 'num_batches_tracked'):
            print(f"    num_batches_tracked: {norm.num_batches_tracked.item() if hasattr(norm.num_batches_tracked, 'item') else norm.num_batches_tracked}")
    
    if hasattr(cls_contrast, 'logit_scale'):
        ls = cls_contrast.logit_scale.data.item()
        print(f"  logit_scale: {ls:.4f} (exp={np.exp(ls):.4f})")
    
    if hasattr(cls_contrast, 'bias'):
        bias = cls_contrast.bias.data
        print(f"  bias: min={bias.min().item():.4f}, max={bias.max().item():.4f}")

# Check text feature normalization
print("\n=== Text Feature Analysis ===")
with open(str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json') as f:
    class_texts = json.load(f)
texts_flat = [c[0] if isinstance(c, list) else c for c in class_texts]

model = model.to('cuda').eval()
model.reparameterize([texts_flat])

txt_feats = model.text_feats
if isinstance(txt_feats, tuple):
    txt_feats = txt_feats[0]

print(f"Text features shape: {txt_feats.shape}")
txt_feats_cpu = txt_feats[0].cpu()

print(f"  mean: {txt_feats_cpu.mean().item():.6f}")
print(f"  std: {txt_feats_cpu.std().item():.6f}")
print(f"  min: {txt_feats_cpu.min().item():.6f}")
print(f"  max: {txt_feats_cpu.max().item():.6f}")
print(f"  norm per class: mean={txt_feats_cpu.norm(dim=-1).mean().item():.6f}")

# Check similarity distribution
print("\n=== Expected Similarity Distribution ===")
# Random normalized features
random_img = torch.randn(1, 512, 80, 80).cuda()
random_img = random_img / random_img.norm(dim=1, keepdim=True)
random_txt = txt_feats.cuda() / txt_feats.norm(dim=-1, keepdim=True)

sim = torch.einsum('bchw,bkc->bkhw', random_img, random_txt)
print(f"Random similarity: mean={sim.mean().item():.4f}, std={sim.std().item():.4f}, min={sim.min().item():.4f}, max={sim.max().item():.4f}")

# Apply logit scale and bias
logit_scale = head_module.cls_contrasts[0].logit_scale.data.item()
bias = head_module.cls_contrasts[0].bias.data.item()
logits = sim * logit_scale + bias
print(f"Logits after scale+bias: mean={logits.mean().item():.4f}, std={logits.std().item():.4f}, min={logits.min().item():.4f}, max={logits.max().item():.4f}")
