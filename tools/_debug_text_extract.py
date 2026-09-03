#!/usr/bin/env python3
"""Debug text extraction from data_samples."""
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
from mmengine.dataset import Compose

# Load LVIS class names
with open(str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json') as f:
    class_texts = json.load(f)

num_classes = len(class_texts)
class_names = [c[0] if isinstance(c, list) else c for c in class_texts]
# texts format: List[List[str]] where each inner list has one synonym per class
texts = [[c[0] if isinstance(c, list) else c] for c in class_texts]  # Each class gets its own list
texts_flat = [c[0] if isinstance(c, list) else c for c in class_texts]  # Flat list for display
print(f"Using {len(texts)} classes")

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

# Reparameterize with texts
# texts format: List[List[str]] where each inner list has one synonym per class
texts_for_reparam = [texts_flat]  # Wrap in list for reparameterize
model.reparameterize(texts_for_reparam)
print(f"\nAfter reparameterize:")
print(f"  model.texts: {len(model.texts[0])} classes")
print(f"  model.texts[0][:5]: {model.texts[0][:5]}")
print(f"  model.text_feats.shape: {model.text_feats.shape}")

# Pipeline
pipeline = Compose([
    dict(type='LoadImageFromFile'),
    dict(type='YOLOv5KeepRatioResize', scale=(1280, 1280)),
    dict(type='LetterResize', scale=(1280, 1280),
         pad_val=dict(img=114), allow_scale_up=False),
    dict(type='LoadAnnotations', with_bbox=True, _scope_='mmdet'),
    dict(type='LoadText'),
    dict(type='mmdet.PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor', 'pad_param', 'texts'))
])

# Process one image
img_path = 'workspace/data/Train_dataset/LVIS/val2017/000000397133.jpg'
if not os.path.exists(img_path):
    print(f"\nImage not found: {img_path}")
    exit(0)

# Call pipeline
data = pipeline(dict(img_path=img_path, texts=texts))  # Pass List[List[str]]
data_samples = [data['data_samples']]

print(f"\n--- Pipeline output ---")
print(f"data_samples type: {type(data_samples)}")
print(f"data_samples[0] type: {type(data_samples[0])}")

# Check if data_samples[0] has 'texts' attribute
if hasattr(data_samples[0], 'texts'):
    print(f"data_samples[0].texts type: {type(data_samples[0].texts)}")
    print(f"data_samples[0].texts length: {len(data_samples[0].texts)}")
    print(f"data_samples[0].texts[:5]: {data_samples[0].texts[:5]}")
else:
    print("data_samples[0] has NO 'texts' attribute!")
    print(f"data_samples[0] keys: {data_samples[0].keys()}")

# Now check what extract_feat does
print(f"\n--- Testing extract_feat ---")

# Preprocess input
inputs = data['inputs'].unsqueeze(0).cuda().float()
inputs = inputs[:, [2, 1, 0], :, :] - 114.0

# Call extract_feat
img_feats, txt_feats = model.extract_feat(inputs, data_samples)

print(f"extract_feat returned:")
print(f"  img_feats: {type(img_feats)}, {[f.shape for f in img_feats]}")
print(f"  txt_feats: {type(txt_feats)}, {txt_feats.shape if txt_feats is not None else 'None'}")

# Check if txt_feats matches reparameterized text_feats
print(f"\n--- Comparing text features ---")
print(f"model.text_feats.shape: {model.text_feats.shape}")
if txt_feats is not None:
    print(f"txt_feats.shape: {txt_feats.shape}")
    
    # Check if they're the same
    if model.text_feats.shape == txt_feats.shape:
        diff = (model.text_feats - txt_feats).abs().max().item()
        print(f"Max difference: {diff}")
        if diff < 1e-5:
            print("Text features MATCH!")
        else:
            print("Text features DO NOT match!")
            print("This means extract_feat is re-encoding texts instead of using cached features!")

# Check the texts in data_samples vs model.texts
print(f"\n--- Comparing texts ---")
if hasattr(data_samples[0], 'texts'):
    ds_texts = data_samples[0].texts
    print(f"data_samples texts length: {len(ds_texts)}")
    print(f"data_samples texts[:5]: {ds_texts[:5]}")
    
    print(f"\nmodel.texts[0] length: {len(model.texts[0])}")
    print(f"model.texts[0][:5]: {model.texts[0][:5]}")
    
    # Check if they're the same
    if ds_texts == model.texts[0]:
        print("\nTexts MATCH!")
    else:
        print("\nTexts DO NOT match!")
        # Find differences
        for i in range(min(5, len(ds_texts))):
            if ds_texts[i] != model.texts[0][i]:
                print(f"  Difference at {i}: data_samples='{ds_texts[i]}' vs model='{model.texts[0][i]}'")
