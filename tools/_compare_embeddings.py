#!/usr/bin/env python3
"""Compare text embedding computation."""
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

# Test text encoding
print("=== Testing text encoding ===")

# Get CLIP model and tokenizer
tokenizer = model.backbone.text_model.tokenizer
clip_model = model.backbone.text_model.model

# Test a few texts
test_texts = ['aerosol can', 'book', 'car', 'person', 'manatee', 'prune']
print(f"\nTest texts: {test_texts}")

# Encode using tokenizer directly
tokenized = tokenizer(text=test_texts, return_tensors='pt', padding=True)
print(f"\nTokenized input_ids shape: {tokenized['input_ids'].shape}")
print(f"Tokenized input_ids: {tokenized['input_ids']}")

# Check if tokenizer is using local model
print(f"\nTokenizer vocab size: {tokenizer.vocab_size}")

# Check what the backbone produces
texts_for_model = [[t] for t in test_texts]
with torch.no_grad():
    embeds = model.backbone.forward_text(texts_for_model)
print(f"\nModel output shape: {embeds.shape}")

# Check the first few embeddings
for i, txt in enumerate(test_texts):
    embed = embeds[0, i].cpu().numpy()
    print(f"  '{txt}': norm={np.linalg.norm(embed):.4f}, first 5={embed[:5]}")

# Now compare with direct CLIP encoding
print("\n=== Direct CLIP encoding ===")
inputs = {k: v.cuda() for k, v in tokenized.items()}
with torch.no_grad():
    outputs = clip_model(**inputs)
    direct_embeds = outputs.text_embeds
    direct_embeds = direct_embeds / direct_embeds.norm(p=2, dim=-1, keepdim=True)

print(f"Direct CLIP embeddings shape: {direct_embeds.shape}")
for i, txt in enumerate(test_texts):
    embed = direct_embeds[i].cpu().numpy()
    print(f"  '{txt}': norm={np.linalg.norm(embed):.4f}, first 5={embed[:5]}")

# Check if they're the same
print("\n=== Comparison ===")
for i, txt in enumerate(test_texts):
    model_embed = embeds[0, i].cpu().numpy()
    direct_embed = direct_embeds[i].cpu().numpy()
    cos_sim = np.dot(model_embed, direct_embed) / (np.linalg.norm(model_embed) * np.linalg.norm(direct_embed))
    print(f"  '{txt}': cosine similarity = {cos_sim:.6f}")

# Check actual similarity between image and text
print("\n=== Testing image-text similarity ===")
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
    
    # Compute similarity with direct CLIP embeddings
    sim_direct = torch.einsum('bchw,bc->bhwt', feat, direct_embeds.cuda())
    
    # Also get model text embeddings
    model.reparameterize([texts_flat])
    model_txt_feats = model.text_feats
    if isinstance(model_txt_feats, tuple):
        model_txt_feats = model_txt_feats[0]
    model_txt_feats = model_txt_feats[0]  # Remove batch
    
    sim_model = torch.einsum('bchw,bc->bhwt', feat, model_txt_feats.cuda())

print(f"Image feature shape: {feat.shape}")
print(f"Similarity shape: {sim_direct.shape}")

# Check similarity for test texts
print("\nMax similarity for each test text:")
for i, txt in enumerate(test_texts):
    sim_d = sim_direct[0, :, :, i].max().item()
    sim_m = sim_model[0, :, :, i].max().item()
    print(f"  '{txt}': direct={sim_d:.4f}, model={sim_m:.4f}")
