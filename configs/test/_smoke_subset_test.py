"""Quick test config using smoke_subset."""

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

_base_ = '../../configs/pretrain/mae_pretrain_v2_l_obj365.py'

# Test on smoke_subset (100 images, 365 classes from Objects365)
# This is NOT mAP-comparable since it's a subset
test_dataloader = dict(
    _delete_=True,
    batch_size=1,
    num_workers=2,
    dataset=dict(
        type='MultiModalDataset',
        class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/obj365v1_class_texts.json',
        dataset=dict(
            type='YOLOv5Objects365V1Dataset',
            data_root='data/smoke_subset/',
            ann_file='annotations.json',
            data_prefix=dict(img=''),
            test_mode=True,
            pipeline=[
                dict(type='LoadImageFromFile'),
                dict(type='YOLOv5KeepRatioResize', scale=(640, 640)),
                dict(type='LetterResize', scale=(640, 640),
                     pad_val=dict(img=114), allow_scale_up=False),
                dict(type='LoadAnnotations', with_bbox=True, _scope_='mmdet'),
                dict(type='mmdet.PackDetInputs',
                     meta_keys=('img_id', 'img_path', 'ori_shape',
                                'img_shape', 'scale_factor', 'pad_param',
                                'texts'))
            ]
        ),
        # pipeline at MultiModalDataset level
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='YOLOv5KeepRatioResize', scale=(640, 640)),
            dict(type='LetterResize', scale=(640, 640),
                 pad_val=dict(img=114), allow_scale_up=False),
            dict(type='LoadAnnotations', with_bbox=True, _scope_='mmdet'),
            dict(type='mmdet.PackDetInputs',
                 meta_keys=('img_id', 'img_path', 'ori_shape',
                            'img_shape', 'scale_factor', 'pad_param',
                            'texts'))
        ]
    )
)

test_evaluator = dict(
    _delete_=True,
    type='mmdet.CocoMetric',
    ann_file='data/smoke_subset/annotations.json',
    metric='bbox',
    format_only=False,
    classwise=True,
)

# Inherit everything else from base
test_cfg = dict(_delete_=True, type='TestLoop')
val_cfg = dict(_delete_=True, type='ValLoop')
val_dataloader = dict(_delete_=True)
val_evaluator = dict(_delete_=True)