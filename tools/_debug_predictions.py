#!/usr/bin/env python3
"""Debug predictions in detail."""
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
print(f"First 5 class names: {class_names[:5]}")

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
print(f"\nLoading checkpoint from {ckpt_path}")
ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
sd = ckpt.get('state_dict', ckpt)
result = model.load_state_dict(sd, strict=False)
print(f"Loaded: missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)}")

model = model.to('cuda').eval()

# Prepare texts - format: List[List[str]] where inner list has one synonym per class
texts = [[c[0] if isinstance(c, list) else c for c in class_texts]]
print(f"\nTexts format: List of {len(texts)} batch, {len(texts[0])} classes")

# Reparameterize
print("Reparameterizing model...")
model.reparameterize(texts)
print(f"reparameterized flag: {model.reparameterized}")
print(f"num_test_classes: {model.num_test_classes}")
print(f"head.num_classes: {model.bbox_head.num_classes}")

# Check text features
print(f"\nText features shape: {model.text_feats[0].shape}")
print(f"Expected: (1, {num_classes}, 512)")

# Load test image
img = Image.open(str(WORKSPACE_CODE / 'MAE-OVD'/data/coco/val2017/000000397133.jpg').convert('RGB')
img_np = np.array(img)
print(f"\nImage shape: {img_np.shape}")

# Preprocess
mean = np.array([114.0, 114.0, 114.0], dtype=np.float32)
img_f = img_np.astype(np.float32) / 255.0
img_f = img_f[..., ::-1]  # RGB to BGR
img_f = img_f - mean
img_t = torch.from_numpy(img_f).permute(2, 0, 1).float().unsqueeze(0).cuda()

# Get image features
with torch.no_grad():
    img_feats = model.extract_feat(img_t)[0]
    print(f"\nImage features shapes:")
    for i, f in enumerate(img_feats):
        print(f"  level {i}: {f.shape}")

# Run head predict directly
print("\nRunning bbox_head.predict directly...")
with torch.no_grad():
    outputs = model.bbox_head.predict(img_feats, model.text_feats, rescale=True)

print(f"Output length: {len(outputs)}")
if len(outputs) > 0:
    result = outputs[0]
    print(f"Result type: {type(result)}")
    print(f"Result keys: {result.keys() if hasattr(result, 'keys') else 'N/A'}")
    
    if hasattr(result, 'pred_instances'):
        inst = result.pred_instances
        print(f"pred_instances.bboxes shape: {inst.bboxes.shape if hasattr(inst.bboxes, 'shape') else len(inst.bboxes)}")
        print(f"pred_instances.scores shape: {inst.scores.shape if hasattr(inst.scores, 'shape') else len(inst.scores)}")
        print(f"pred_instances.labels shape: {inst.labels.shape if hasattr(inst.labels, 'shape') else len(inst.labels)}")
        
        if len(inst.bboxes) > 0:
            print("\nFirst 10 detections:")
            for i in range(min(10, len(inst.bboxes))):
                bbox = inst.bboxes[i].cpu().numpy()
                score = float(inst.scores[i].cpu())
                label = int(inst.labels[i].cpu())
                name = class_names[label] if label < len(class_names) else f"unknown({label})"
                lvis_id = label + 1  # LVIS is 1-indexed
                print(f"  [{i}] label={label} (LVIS id={lvis_id}, name='{name[:30]}'), score={score:.3f}, bbox={bbox}")
            
            # Class distribution
            labels = inst.labels.cpu().numpy()
            unique, counts = np.unique(labels, return_counts=True)
            print(f"\nUnique classes detected: {len(unique)}")
            print("Top 5 classes by count:")
            for label, cnt in sorted(zip(unique, counts), key=lambda x: -x[1])[:5]:
                name = class_names[label] if label < len(class_names) else f"unknown"
                print(f"  class {label} ({name[:20]}): {cnt}")

# Also test through model.predict
print("\n" + "="*60)
print("Testing through model.predict()...")
print("="*60)

# Create data sample
from mmdet.structures import DetDataSample
data_sample = DetDataSample()
data_sample.set_metainfo({
    'img_path': 'data/coco/val2017/000000397133.jpg',
    'scale_factor': 1.0,
})

with torch.no_grad():
    results = model.predict(img_t, [data_sample], rescale=True)

if len(results) > 0:
    result = results[0]
    if hasattr(result, 'pred_instances'):
        inst = result.pred_instances
        print(f"Total detections via model.predict: {len(inst.bboxes)}")
        
        if len(inst.bboxes) > 0:
            labels = inst.labels.cpu().numpy()
            unique, counts = np.unique(labels, return_counts=True)
            print(f"Unique classes detected: {len(unique)}")
            print("Top 5 classes by count:")
            for label, cnt in sorted(zip(unique, counts), key=lambda x: -x[1])[:5]:
                name = class_names[label] if label < len(class_names) else f"unknown"
                print(f"  class {label} ({name[:20]}): {cnt}")
