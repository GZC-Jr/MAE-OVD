"""Long Anti-UAV fine-tuning with the dataset's compact 5-way vocabulary."""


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

_base_ = './tessera_pan_anti_uav_detection_full_adapt_v2.py'

repo_root = str(WORKSPACE_CODE / 'MAE-OVD''
locked_checkpoint = (
    f'{repo_root}/work_dirs/tessera_pan_lvis_small_finetune_v2/'
    'iter_500.pth')
locked_checkpoint_sha256 = (
    '8aa5771cfc0305e26c7dc73202d599be048eb4a2335d6be9bb365d114615f6d5')

load_from = locked_checkpoint
checkpoint = locked_checkpoint
img_scale = (1280, 1280)
num_dataset_classes = 5
num_train_classes = 5
train_batch_size_per_gpu = 4
max_iters = 60000
warmup_iters = 1500

model = dict(
    num_train_classes=num_train_classes,
    num_test_classes=num_dataset_classes,
    bbox_head=dict(head_module=dict(num_classes=num_train_classes)),
    train_cfg=dict(assigner=dict(num_classes=num_train_classes)),
    test_cfg=dict(score_thr=1e-6),
    neck=dict(
        vlg_residual_mode='attention_gated',
        vlg_residual_gain=0.1))

# Anti-UAV has five real categories.  Sampling all five keeps text lengths
# equal across a batch without the 75 empty prompt slots used by v2.
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='YOLOv5KeepRatioResize', scale=img_scale),
    dict(
        type='LetterResize',
        scale=img_scale,
        allow_scale_up=True,
        pad_val=dict(img=114.0)),
    dict(
        type='YOLOv5RandomAffine',
        max_rotate_degree=0.0,
        max_translate_ratio=0.1,
        scaling_ratio_range=(0.8, 1.2),
        max_shear_degree=0.0,
        max_aspect_ratio=100.0,
        border_val=(114, 114, 114),
        min_bbox_size=2,
        min_area_ratio=0.01,
        use_mask_refine=False),
    dict(type='YOLOv5HSVRandomAug'),
    dict(type='mmdet.RandomFlip', prob=0.5),
    dict(
        type='RandomLoadText',
        num_neg_samples=(num_dataset_classes, num_dataset_classes),
        max_num_samples=num_train_classes,
        padding_to_max=False),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'flip', 'flip_direction',
                   'texts')),
]

train_dataloader = dict(dataset=dict(pipeline=train_pipeline))
train_cfg = dict(max_iters=max_iters, val_interval=max_iters + 1)
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.1,
        by_epoch=False,
        begin=0,
        end=warmup_iters),
]

experiment_protocol = dict(
    adaptation='full detector adaptation v3 compact vocabulary',
    initialization=locked_checkpoint,
    initialization_sha256=locked_checkpoint_sha256,
    architecture='TesseraPAN attention_gated residual_gain=0.1',
    vocabulary_classes=num_dataset_classes,
    online_training_classes=num_train_classes,
    optimizer='inherited v2 AdamW parameter groups',
    trainable='image backbone, inherited neck, Tessera paths, bbox head, classifier',
    max_iters=max_iters,
    seed=3407,
)
work_dir = './work_dirs/uav_ovd/anti_uav_large_scale_tessera_pan_lvis_v3'
