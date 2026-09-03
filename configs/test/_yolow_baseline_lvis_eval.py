"""Test YOLO-World baseline on LVIS minival."""

from pathlib import Path
import os

def get_gzc_root():
    """获取 GZC 根目录"""
    if 'GZC_ROOT' in os.environ:
        return Path(os.environ['GZC_ROOT'])
    # 从当前文件推断 (向上 5 层)
    return Path(__file__).resolve().parents[5]

GZC_ROOT = get_gzc_root()
WORKSPACE_CODE = GZC_ROOT / "workspace" / "code"

_base_ = (str(WORKSPACE_CODE / 'YOLO-World'/configs/pretrain/'
          'yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py',)

# Override text model to use local CLIP (modify backbone config directly)
model = dict(
    type='YOLOWorldDetector',
    mm_neck=True,
    num_train_classes=80,
    num_test_classes=1203,
    data_preprocessor=dict(type='YOLOWDetDataPreprocessor'),
    backbone=dict(
        _delete_=True,
        type='MultiModalYOLOBackbone',
        image_model=dict(
            _delete_=True,
            type='YOLOv8CSPDarknet',
            arch='L',
            deepen_factor=1.0,
            widen_factor=1.0,
        ),
        text_model=dict(
            type='HuggingCLIPLanguageBackbone',
            model_name=str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32',
            frozen_modules=['all'],
        ),
    ),
    neck=dict(type='YOLOWorldPAFPN',
              guide_channels=512,
              embed_channels=[128, 256, 512],
              num_heads=[4, 8, 16],
              block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv')),
    bbox_head=dict(type='YOLOWorldHead',
                   head_module=dict(type='YOLOWorldHeadModule',
                                   use_bn_head=True,
                                   embed_dims=512,
                                   num_classes=80)),
    train_cfg=dict(assigner=dict(num_classes=80)))

# Use original YOLO-World weights
load_from = str(WORKSPACE_CODE / 'YOLO-World'/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'

# Override data paths
coco_val_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5LVISV1Dataset',
        data_root='workspace/data/Train_dataset/LVIS/',
        ann_file='lvis_v1_minival_inserted_image_name.json',
        data_prefix=dict(img=''),
        test_mode=True,
        batch_shapes_cfg=None),
    class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json',
    pipeline=_base_.test_pipeline)

val_dataloader = dict(dataset=coco_val_dataset, batch_size=1, num_workers=0)
test_dataloader = val_dataloader

val_evaluator = dict(
    _delete_=True,
    type='mmdet.LVISMetric',
    ann_file='workspace/data/Train_dataset/LVIS/lvis_v1_minival_inserted_image_name.json',
    metric='bbox')
test_evaluator = val_evaluator
val_cfg = dict(_delete_=True)