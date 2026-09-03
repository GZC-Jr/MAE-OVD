#!/usr/bin/env python3
"""Debug channel mismatch."""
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

# Get text features
txt_feats = model.text_feats
if isinstance(txt_feats, tuple):
    txt_feats = txt_feats[0]
print(f"Text features shape: {txt_feats.shape}")

# Test with a real image
from PIL import Image

img_path = 'workspace/data/Train_dataset/LVIS/val2017/000000397133.jpg'
img = Image.open(img_path).convert('RGB')
img_np = np.array(img)

mean = np.array([114.0, 114.0, 114.0], dtype=np.float32)
img_f = img_np.astype(np.float32) / 255.0
img_f = img_f[..., ::-1]
img_f = img_f - mean
img_t = torch.from_numpy(img_f).permute(2, 0, 1).float().unsqueeze(0).cuda()

with torch.no_grad():
    img_feats = model.backbone.forward_image(img_t)

print(f"\nImage feature levels:")
for i, f in enumerate(img_feats):
    print(f"  Level {i}: shape={f.shape}, channels={f.shape[1]}")

# Check head's cls_preds channel dimensions
print(f"\nHead cls_preds channel dimensions:")
head_module = model.bbox_head.head_module
for i, cls_pred in enumerate(head_module.cls_preds):
    print(f"  Level {i}: {cls_pred}")
    # Get input channels
    if hasattr(cls_pred, 'conv_feat'):
        print(f"    conv_feat in_channels: {cls_pred.conv_feat.in_channels}")
    if hasattr(cls_pred, 'predictor'):
        print(f"    predictor in_channels: {cls_pred.predictor.in_channels}")

# Check neck output
print(f"\n--- Testing neck output ---")
with torch.no_grad():
    img_feats, _ = model.extract_feat(img_t, None)  # Pass None for data_samples to use cached text features
    print(f"After neck:")
    for i, f in enumerate(img_feats):
        print(f"  Level {i}: shape={f.shape}, channels={f.shape[1]}")
