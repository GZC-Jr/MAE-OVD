#!/usr/bin/env python3
"""Check YOLOWorldHead inheritance and _bbox_post_process."""
import sys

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

# Build model
cfg = Config.fromfile(
    str(WORKSPACE_CODE / 'YOLO-World'/configs/pretrain/'
    'yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py')
cfg.model.backbone.text_model.model_name = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'
cfg.model.backbone.text_model.frozen_modules = ['all']

init_default_scope('mmyolo')
model = MODELS.build(cfg.model)

# Check inheritance
head = model.bbox_head
print(f"bbox_head type: {type(head)}")
print(f"\nMRO (Method Resolution Order):")
for cls in type(head).__mro__:
    print(f"  {cls}")

# Find _bbox_post_process
print(f"\n_bbox_post_process found in:")
for cls in type(head).__mro__:
    if hasattr(cls, '_bbox_post_process'):
        print(f"  {cls.__name__}: {cls._bbox_post_process}")

# Check test_cfg
print(f"\ntest_cfg:")
print(f"  {head.test_cfg}")

# Check max_per_img
if hasattr(head.test_cfg, 'max_per_img'):
    print(f"\nmax_per_img: {head.test_cfg.max_per_img}")
if hasattr(head.test_cfg, 'nms'):
    print(f"nms: {head.test_cfg.nms}")
