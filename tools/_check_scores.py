#!/usr/bin/env python3
"""Check prediction score distribution."""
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
from mmengine.dataset import Compose
from tqdm import tqdm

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

texts = [[c[0] if isinstance(c, list) else c] for c in class_texts]
texts_flat = [c[0] if isinstance(c, list) else c for c in class_texts]

model.reparameterize([texts_flat])
print(f"Reparameterized: {model.reparameterized}")

# Check text embedding quality
print("\n--- Checking text embeddings ---")
print(f"Text features shape: {model.text_feats.shape}")

# Check embeddings for known classes (book, car, person - common classes)
known_classes = ['book', 'car', 'person', 'dog', 'cat', 'chair', 'table', 'laptop']
for name in known_classes:
    if name in texts_flat:
        idx = texts_flat.index(name)
        feat = model.text_feats[0, idx, :].cpu().numpy()
        norm = np.linalg.norm(feat)
        print(f"  '{name}' (idx={idx}): norm={norm:.3f}, first 5 dims={feat[:5]}")

# Pipeline
pipeline = Compose([
    dict(type='LoadImageFromFile'),
    dict(type='YOLOv5KeepRatioResize', scale=(640, 640)),
    dict(type='LetterResize', scale=(640, 640),
         pad_val=dict(img=114), allow_scale_up=False),
    dict(type='LoadAnnotations', with_bbox=True, _scope_='mmdet'),
    dict(type='LoadText'),
    dict(type='mmdet.PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor', 'pad_param', 'texts'))
])

# Load one image
ann_path = 'workspace/data/Train_dataset/LVIS/lvis_v1_minival_inserted_image_name.json'
with open(ann_path) as f:
    ann_data = json.load(f)

img_root = 'workspace/data/Train_dataset/LVIS'

# Get an image with GT containing "book"
for img_info in ann_data['images'][:10]:
    img_id = img_info['id']
    img_path = os.path.join(img_root, img_info['file_name'])
    
    # Check if this image has "book" in GT
    img_gt = [gt for gt in ann_data['annotations'] if gt['image_id'] == img_id]
    gt_cats = set(gt['category_id'] for gt in img_gt)
    
    if 127 in gt_cats:  # book
        print(f"\n--- Testing image with 'book' GT ---")
        print(f"Image: {img_path}")
        print(f"GT categories: {[ann['category_id'] for ann in img_gt][:10]}")
        
        # Process image
        data = pipeline(dict(img_path=img_path, texts=texts))
        inputs = data['inputs'].unsqueeze(0).cuda().float()
        inputs = inputs[:, [2, 1, 0], :, :] - 114.0
        data_samples = [data['data_samples']]
        
        with torch.no_grad():
            results = model.predict(inputs, data_samples, rescale=True)
        
        if results and len(results) > 0:
            result = results[0]
            if hasattr(result, 'pred_instances') and len(result.pred_instances.bboxes) > 0:
                bboxes = result.pred_instances.bboxes.cpu()
                scores = result.pred_instances.scores.cpu().numpy()
                labels = result.pred_instances.labels.cpu().numpy()
                
                print(f"\nTop 20 predictions by score:")
                sorted_idx = np.argsort(-scores)[:20]
                for i in sorted_idx:
                    label = int(labels[i])
                    score = float(scores[i])
                    name = class_names[label] if label < len(class_names) else f"unknown"
                    print(f"  [{i}] class {label} ('{name[:20]}'), score={score:.3f}")
                
                print(f"\nScore statistics:")
                print(f"  min: {scores.min():.4f}")
                print(f"  max: {scores.max():.4f}")
                print(f"  mean: {scores.mean():.4f}")
                print(f"  >0.1: {(scores > 0.1).sum()}")
                print(f"  >0.3: {(scores > 0.3).sum()}")
                print(f"  >0.5: {(scores > 0.5).sum()}")
                
                # Check score for book class
                book_idx = texts_flat.index('book')
                book_predictions = (labels == book_idx)
                if book_predictions.any():
                    book_scores = scores[book_predictions]
                    print(f"\n'book' predictions: {book_predictions.sum()}")
                    print(f"  book scores: {book_scores[:5]}")
                else:
                    print(f"\n'book' NOT predicted at all!")
                    
                # Check scores for GT classes
                print(f"\nScores for GT classes:")
                for gt in img_gt[:5]:
                    cat_id = gt['category_id']  # LVIS is 1-indexed
                    label = cat_id - 1  # Convert to 0-indexed
                    if label < len(class_names):
                        name = class_names[label]
                        gt_predictions = (labels == label)
                        if gt_predictions.any():
                            gt_scores = scores[gt_predictions]
                            print(f"  '{name}' (cat={cat_id}): {gt_predictions.sum()} preds, max_score={gt_scores.max():.3f}")
                        else:
                            print(f"  '{name}' (cat={cat_id}): NOT predicted")
        
        break
