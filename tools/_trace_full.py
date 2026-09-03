#!/usr/bin/env python3
"""Trace complete prediction path."""
import sys, os, json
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

model.reparameterize([texts_flat])
txt_feats = model.text_feats
if isinstance(txt_feats, tuple):
    txt_feats = txt_feats[0]

# Load image
from PIL import Image
img_path = 'workspace/data/Train_dataset/LVIS/val2017/000000397133.jpg'
img = Image.open(img_path).convert('RGB')
img_np = np.array(img)

mean = np.array([114.0, 114.0, 114.0], dtype=np.float32)
img_f = img_np.astype(np.float32) / 255.0
img_f = img_f[..., ::-1]
img_f = img_f - mean
img_t = torch.from_numpy(img_f).permute(2, 0, 1).float().unsqueeze(0).cuda()

# Get full image features through neck
print("=== Full Feature Extraction ===")
with torch.no_grad():
    img_feats, txt_feats_ret = model.extract_feat(img_t, None)
    print(f"After neck: {[f.shape for f in img_feats]}")
    print(f"txt_feats returned: {txt_feats_ret.shape}")

# Get head module
head = model.bbox_head
head_module = head.head_module

print("\n=== Head Forward ===")
# Get head outputs
cls_scores_list, bbox_preds_list = head(img_feats, txt_feats_ret)

for i, (cls_s, bbox_p) in enumerate(zip(cls_scores_list, bbox_preds_list)):
    print(f"Level {i}: cls_scores={cls_s.shape}, bbox_preds={bbox_p.shape}")

# Check cls_scores statistics
print("\n=== cls_scores Statistics ===")
for i, cls_s in enumerate(cls_scores_list):
    print(f"Level {i}:")
    print(f"  shape: {cls_s.shape}")
    print(f"  raw range: [{cls_s.min().item():.2f}, {cls_s.max().item():.2f}]")
    print(f"  sigmoid range: [{cls_s.sigmoid().min().item():.4f}, {cls_s.sigmoid().max().item():.4f}]")

# Check what class gets highest score at each level
print("\n=== Predicted Classes ===")
for i, cls_s in enumerate(cls_scores_list):
    max_cls = cls_s.argmax(dim=1)
    unique, counts = torch.unique(max_cls, return_counts=True)
    top5 = sorted(zip(unique.tolist(), counts.tolist()), key=lambda x: -x[1])[:5]
    print(f"Level {i} top classes:")
    for cls, cnt in top5:
        print(f"  class {cls} ('{texts_flat[cls][:20]}'): {cnt}")

# Now check through predict_by_feat
print("\n=== Through predict_by_feat ===")
from mmdet.structures import DetDataSample

data_sample = DetDataSample()
data_sample.set_metainfo({
    'img_path': img_path,
    'ori_shape': img_np.shape[:2],
    'scale_factor': 1.0,
})

batch_img_metas = [data_sample.metainfo]

predictions = head.predict_by_feat(
    cls_scores_list,
    bbox_preds_list,
    batch_img_metas=batch_img_metas,
    rescale=True,
    with_nms=False
)

pred = predictions[0]
print(f"Predictions: {len(pred.bboxes)}")
if len(pred.bboxes) > 0:
    scores = pred.scores.cpu().numpy()
    labels = pred.labels.cpu().numpy()
    
    print(f"Score range: [{scores.min():.4f}, {scores.max():.4f}]")
    print(f"Unique labels: {len(np.unique(labels))}")
    
    # Top 10
    top_idx = np.argsort(-scores)[:10]
    print("\nTop 10 predictions:")
    for i in top_idx:
        print(f"  class {labels[i]} ('{texts_flat[labels[i]][:20]}'), score={scores[i]:.4f}")
