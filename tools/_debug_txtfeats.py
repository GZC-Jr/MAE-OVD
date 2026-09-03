#!/usr/bin/env python3
"""Debug text features shape issue."""
import sys, os, json
import numpy as np
import torch
from PIL import Image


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
print(f"Total LVIS categories: {num_classes}")

# Build model using the same approach as _fast_lvis_eval.py
cfg = Config.fromfile(
    str(WORKSPACE_CODE / 'YOLO-World'/configs/pretrain/'
    'yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py')
cfg.model.backbone.text_model.model_name = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'
cfg.model.backbone.text_model.frozen_modules = ['all']

init_default_scope('mmyolo')
model = MODELS.build(cfg.model)

# Load checkpoint
ckpt_path = str(WORKSPACE_CODE / 'YOLO-World'/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'
print(f"\nLoading checkpoint...")
ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
sd = ckpt.get('state_dict', ckpt)
result = model.load_state_dict(sd, strict=False)
print(f"Loaded: missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)}")

model = model.to('cuda').eval()

# Prepare texts
texts = [[c[0] if isinstance(c, list) else c for c in class_texts]]
print(f"\nTexts format: List of {len(texts)} batch, {len(texts[0])} classes")

# Debug: Check what forward_text returns
print("\n--- Debugging forward_text ---")
print(f"Input texts type: {type(texts)}")
print(f"Input texts[0] type: {type(texts[0])}")
print(f"Input texts[0][:5]: {texts[0][:5]}")

# Call forward_text directly
txt_feats_direct = model.backbone.forward_text(texts)
print(f"\ndirect forward_text output shape: {txt_feats_direct.shape}")

# Call reparameterize
model.reparameterize(texts)
print(f"\nAfter reparameterize:")
print(f"  model.text_feats type: {type(model.text_feats)}")
print(f"  model.text_feats[0] shape: {model.text_feats[0].shape}")

# Check text model directly
print("\n--- Testing text model directly ---")
txt_model = model.backbone.text_model
print(f"Text model type: {type(txt_model)}")

# Call text model forward
txt_feats_from_model = txt_model(texts)
print(f"txt_model output shape: {txt_feats_from_model.shape}")

# Check tokenizer
print("\n--- Testing tokenizer ---")
tokenizer = txt_model.tokenizer
sample_texts = [texts[0][:3]]  # Just 3 classes
print(f"Sample texts: {sample_texts}")
tokenized = tokenizer(text=sample_texts[0], return_tensors='pt', padding=True)
print(f"Tokenized input_ids shape: {tokenized['input_ids'].shape}")

# Test text model with small batch
txt_feats_small = txt_model(sample_texts)
print(f"Small batch output shape: {txt_feats_small.shape}")

# If we call with full 1203 texts
print("\n--- Testing with full 1203 texts ---")
txt_feats_full = txt_model(texts)
print(f"Full batch output shape: {txt_feats_full.shape}")
