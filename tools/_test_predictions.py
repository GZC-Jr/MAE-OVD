"""Test script to verify predictions are correct."""
import json, sys, os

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

import torch
import numpy as np
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmyolo.registry import MODELS
from mmengine.dataset import Compose

LOCAL_CLIP = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'
cfg = Config.fromfile(str(WORKSPACE_CODE / 'YOLO-World'/configs/pretrain/yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py')
cfg.model.backbone.text_model.model_name = LOCAL_CLIP
cfg.model.backbone.text_model.frozen_modules = ['all']
init_default_scope('mmyolo')
model = MODELS.build(cfg.model)

ckpt_path = str(WORKSPACE_CODE / 'YOLO-World'/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'
ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
model.load_state_dict(ckpt.get('state_dict', ckpt), strict=False)
model = model.to('cuda').eval()

with open(str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json') as f:
    class_texts = json.load(f)
texts = [c[0] if isinstance(c, list) else c for c in class_texts]

print(f'Before reparameterize: hasattr reparameterized = {hasattr(model, "reparameterized")}')

model.reparameterize([texts])

print(f'After reparameterize: hasattr reparameterized = {hasattr(model, "reparameterized")}')
if hasattr(model, 'reparameterized'):
    print(f'  reparameterized: {model.reparameterized}')
    print(f'  head.num_classes: {model.bbox_head.num_classes}')
    print(f'  text_feats shape: {model.text_feats.shape}')

pipeline = Compose([
    dict(type='LoadImageFromFile'),
    dict(type='YOLOv5KeepRatioResize', scale=(640, 640)),
    dict(type='LetterResize', scale=(640, 640), pad_val=dict(img=114), allow_scale_up=False),
    dict(type='LoadAnnotations', with_bbox=True, _scope_='mmdet'),
    dict(type='LoadText'),
    dict(type='mmdet.PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor', 'pad_param', 'texts'))
])

img_path = 'workspace/data/Train_dataset/LVIS/val2017/000000397133.jpg'
data = pipeline(dict(img_path=img_path, texts=[texts]))
inputs = data['inputs'].unsqueeze(0).cuda().float()
inputs = inputs[:, [2, 1, 0], :, :] - 114.0
data_samples = [data['data_samples']]

with torch.no_grad():
    results = model.predict(inputs, data_samples, rescale=True)

r = results[0]
pred_labels = r.pred_instances.labels.cpu().numpy() + 1
pred_scores = r.pred_instances.scores.cpu().numpy()

print(f'\nTotal predictions: {len(pred_labels)}')
print(f'Score range: {pred_scores.min():.4f} - {pred_scores.max():.4f}')
print(f'Unique categories: {len(set(pred_labels))}')

# Check GT
ann_path = 'workspace/data/Train_dataset/LVIS/lvis_v1_minival_inserted_image_name.json'
with open(ann_path) as f:
    ann_data = json.load(f)
gt_cats = set(ann['category_id'] for ann in ann_data['annotations'] if ann['image_id'] == 397133)
pred_cats = set(pred_labels)
overlap = gt_cats & pred_cats
print(f'\nGT categories: {gt_cats}')
print(f'Overlap: {overlap}')

# Top predictions
top_idx = np.argsort(pred_scores)[::-1][:10]
print(f'\nTop 10 predictions:')
for idx in top_idx:
    cat_name = texts[pred_labels[idx]-1]
    print(f'  cat={pred_labels[idx]:4d} ({cat_name[:20]:20s}), score={pred_scores[idx]:.4f}')
