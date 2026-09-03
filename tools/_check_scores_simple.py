#!/usr/bin/env python3
"""Check prediction scores - simplified."""
import sys, os, json, gc
import numpy as np
import torch
from collections import defaultdict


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
print(f"Reparameterized: {model.reparameterized}")

# Check the CLIP model text embeddings directly
print("\n--- Checking CLIP text embeddings ---")
clip_model = model.backbone.text_model.model
clip_proj = model.backbone.text_model.model.text_projection

# Test encoding a few known classes
test_texts = [['book', 'car', 'person', 'dog', 'cat']]
tokenizer = model.backbone.text_model.tokenizer
tokenized = tokenizer(text=test_texts[0], return_tensors='pt', padding=True)
tokenized = {k: v.cuda() for k, v in tokenized.items()}

with torch.no_grad():
    outputs = clip_model(**tokenized)
    text_embeds = outputs.text_embeds
    text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)
    
print(f"CLIP text_embeds shape: {text_embeds.shape}")
for i, txt in enumerate(test_texts[0]):
    embed = text_embeds[i].cpu().numpy()
    print(f"  '{txt}': norm={np.linalg.norm(embed):.3f}, first 5={embed[:5]}")

# Test similarity between image features and text features
print("\n--- Testing similarity ---")

# Create a random image feature (like what backbone would output)
batch, channels, h, w = 1, 256, 80, 80  # Use lower channels for debug
random_img_feat = torch.randn(batch, channels, h, w).cuda()
random_img_feat = random_img_feat / random_img_feat.norm(p=2, dim=1, keepdim=True)

# Create text features for known classes
known_texts = ['book', 'car', 'person', 'dog', 'cat', 'manatee', 'prune']
known_indices = [texts_flat.index(t) for t in known_texts if t in texts_flat]
print(f"Testing classes: {known_texts}")
print(f"Indices: {known_indices}")

# Get embeddings for these classes
known_embeds = model.text_feats[0, known_indices, :].cuda()  # Shape: (num_known, 512)
known_embeds = known_embeds / known_embeds.norm(p=2, dim=-1, keepdim=True)

# Compute similarity: img (B,C,H,W) with known_embeds (N,C) -> (B,N,H,W)
sim = torch.einsum('bchw,nc->bnhw', random_img_feat, known_embeds)
print(f"\nSimilarity shape: {sim.shape}")
print(f"Similarity range: [{sim.min().item():.3f}, {sim.max().item():.3f}]")

# For random image features, similarity should be near 0
for i, txt in enumerate(known_texts):
    if i < len(known_indices):
        sim_val = sim[0, i, 0, 0].item()
        print(f"  '{txt}': sim={sim_val:.3f}")

# Now test with a real image
print("\n--- Testing with real image ---")
from PIL import Image

img_path = 'workspace/data/Train_dataset/LVIS/val2017/000000397133.jpg'
img = Image.open(img_path).convert('RGB')
img_np = np.array(img)
print(f"Image shape: {img_np.shape}")

# Preprocess
mean = np.array([114.0, 114.0, 114.0], dtype=np.float32)
img_f = img_np.astype(np.float32) / 255.0
img_f = img_f[..., ::-1]  # RGB to BGR
img_f = img_f - mean
img_t = torch.from_numpy(img_f).permute(2, 0, 1).float().unsqueeze(0).cuda()

# Get image features from backbone only (faster)
with torch.no_grad():
    img_feats = model.backbone.forward_image(img_t)
    print(f"Image features: {[f.shape for f in img_feats]}")

# Use level 0 features for testing
feat_p3 = img_feats[0]  # P3 level
print(f"P3 features shape: {feat_p3.shape}")

# Normalize
feat_p3_norm = feat_p3 / feat_p3.norm(p=2, dim=1, keepdim=True)

# Test similarity with known classes
known_embeds_squeezed = known_embeds.squeeze(0)  # Remove batch dim
sim_real = torch.einsum('bchw,bc->bhw', feat_p3_norm, known_embeds_squeezed)
print(f"\nReal similarity shape: {sim_real.shape}")
print(f"Real similarity range: [{sim_real.min().item():.3f}, {sim_real.max().item():.3f}]")

# For each class, find max similarity across all positions
for i, txt in enumerate(known_texts):
    if i < len(known_indices):
        max_sim = sim_real[i].max().item()
        mean_sim = sim_real[i].mean().item()
        print(f"  '{txt}': max_sim={max_sim:.3f}, mean_sim={mean_sim:.3f}")

# Now test through the full head
print("\n--- Testing through full head ---")
# Get full image features
feat_full = img_feats[0]  # Use P3

# Reparameterize to use all 1203 classes
model.reparameterize([texts_flat])
txt_feats = model.text_feats[0]  # Shape: (1203, 512)

# Normalize text features
txt_feats_norm = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)

# Compute similarity directly
feat_norm = feat_full / feat_full.norm(p=2, dim=1, keepdim=True)
sim_full = torch.einsum('bchw,bc->bhw', feat_norm, txt_feats_norm)
print(f"Full similarity shape: {sim_full.shape}")
print(f"Full similarity range: [{sim_full.min().item():.3f}, {sim_full.max().item():.3f}]")

# Get max class for each position
max_sim_full, max_cls_full = sim_full.max(dim=0)
print(f"Max class range: [{max_cls_full.min().item()}, {max_cls_full.max().item()}]")

# Count predictions
unique, counts = torch.unique(max_cls_full, return_counts=True)
print(f"\nUnique classes: {len(unique)}")
top_classes = torch.argsort(counts, descending=True)[:10]
print("Top 10 predicted classes:")
for idx in top_classes:
    cls = unique[idx].item()
    cnt = counts[idx].item()
    name = class_names[cls] if cls < len(class_names) else "unknown"
    print(f"  class {cls} ('{name[:20]}'): {cnt} positions")
