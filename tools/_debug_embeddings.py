#!/usr/bin/env python3
"""Debug text embeddings."""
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

torch.cuda.empty_cache()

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

# Load texts
with open(str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json') as f:
    class_texts = json.load(f)
texts_flat = [c[0] if isinstance(c, list) else c for c in class_texts]

# Reparameterize
model.reparameterize([texts_flat])

# Check text embeddings
txt_feats = model.text_feats
if isinstance(txt_feats, tuple):
    txt_feats = txt_feats[0]

print("=== Text Embeddings Analysis ===")
print(f"Shape: {txt_feats.shape}")

# Check statistics
txt_cpu = txt_feats[0].cpu().numpy()
print(f"\nOverall statistics:")
print(f"  mean: {txt_cpu.mean():.6f}")
print(f"  std: {txt_cpu.std():.6f}")
print(f"  min: {txt_cpu.min():.6f}")
print(f"  max: {txt_cpu.max():.6f}")

# Check per-class norms
norms = np.linalg.norm(txt_cpu, axis=1)
print(f"\nPer-class norms:")
print(f"  mean: {norms.mean():.6f}")
print(f"  std: {norms.std():.6f}")
print(f"  min: {norms.min():.6f}")
print(f"  max: {norms.max():.6f}")

# Check first few embeddings
print(f"\nFirst 5 embeddings (first 10 dims):")
for i in range(5):
    print(f"  [{i}] '{texts_flat[i]}': {txt_cpu[i, :10]}")

# Check embedding for class 0 vs class 1
print(f"\nEmbedding for class 0 (aerosol can):")
print(f"  mean: {txt_cpu[0].mean():.6f}")
print(f"  std: {txt_cpu[0].std():.6f}")
print(f"  first 10 dims: {txt_cpu[0, :10]}")

# Check CLIP model directly
print("\n=== Direct CLIP Encoding ===")
clip_model = model.backbone.text_model.model
tokenizer = model.backbone.text_model.tokenizer

# Encode 'aerosol can' directly
test_texts = ['aerosol can', 'book', 'car', 'person']
tokenized = tokenizer(text=test_texts, return_tensors='pt', padding=True)
tokenized = {k: v.cuda() for k, v in tokenized.items()}

with torch.no_grad():
    outputs = clip_model(**tokenized)
    direct_embeds = outputs.text_embeds
    direct_embeds = direct_embeds / direct_embeds.norm(p=2, dim=-1, keepdim=True)
    print(f"Direct CLIP embeddings shape: {direct_embeds.shape}")

# Compare
print("\n=== Comparison ===")
reparam_aerosol = txt_feats[0, 0].cpu().numpy()
direct_aerosol = direct_embeds[0].cpu().numpy()

print(f"Reparameterize aerosol can: mean={reparam_aerosol.mean():.6f}, std={reparam_aerosol.std():.6f}")
print(f"Direct CLIP aerosol can: mean={direct_aerosol.mean():.6f}, std={direct_aerosol.std():.6f}")

# Check cosine similarity
cos_sim = np.dot(reparam_aerosol, direct_aerosol) / (np.linalg.norm(reparam_aerosol) * np.linalg.norm(direct_aerosol))
print(f"\nCosine similarity between reparam and direct: {cos_sim:.6f}")

# Check if they're exactly the same
diff = np.abs(reparam_aerosol - direct_aerosol).max()
print(f"Max difference: {diff:.10f}")

# Test similarity with a real image
print("\n=== Testing with real image ===")
from PIL import Image

img_path = 'workspace/data/Train_dataset/LVIS/val2017/000000397133.jpg'
img = Image.open(img_path).convert('RGB')
img_np = np.array(img)
mean = np.array([114.0, 114.0, 114.0], dtype=np.float32)
img_f = img_np.astype(np.float32) / 255.0
img_f = img_f[..., ::-1]
img_f = img_f - mean
img_t = torch.from_numpy(img_f).permute(2, 0, 1).float().unsqueeze(0).cuda()

# Get image features
with torch.no_grad():
    backbone_feats = model.backbone.forward_image(img_t)
    feat = backbone_feats[0]  # P3
    feat = feat / feat.norm(p=2, dim=1, keepdim=True)

# Compute similarity with text embeddings
txt_norm = txt_feats[0] / txt_feats[0].norm(p=2, dim=-1, keepdim=True)
sim = torch.einsum('bchw,bc->bhw', feat, txt_norm.cuda())

print(f"\nImage-text similarity shape: {sim.shape}")
print(f"Similarity range: [{sim.min().item():.4f}, {sim.max().item():.4f}]")

# Check similarity for specific classes
for idx, name in enumerate(['aerosol can', 'book', 'car', 'person']):
    cls_sim = sim[0, :, :, idx]
    print(f"  '{name}': max={cls_sim.max().item():.4f}, mean={cls_sim.mean().item():.4f}")

# Check what class has highest similarity
max_cls = sim.argmax(dim=-1)
unique, counts = torch.unique(max_cls, return_counts=True)
print(f"\nClasses with highest similarity:")
for cls, cnt in sorted(zip(unique.tolist(), counts.tolist()), key=lambda x: -x[1])[:5]:
    print(f"  class {cls} ('{texts_flat[cls]}'): {cnt} positions")
