"""High-resolution long WebUAV fine-tuning from the locked Tessera-PAN.

This run is deliberately isolated from the v3 experiment.  WebUAV objects
are small after the source resize, so the image scale is increased to 2048.
The detector sees the same canonical vocabulary at every training step and
uses a complete warmup-plus-cosine schedule for the long run.
"""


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

_base_ = './tessera_pan_webuav_detection_high_entity_full_adapt_v3.py'

repo_root = str(WORKSPACE_CODE / 'MAE-OVD''
locked_checkpoint = (
    f'{repo_root}/work_dirs/tessera_pan_lvis_small_finetune_v2/'
    'iter_500.pth')
locked_checkpoint_sha256 = (
    '8aa5771cfc0305e26c7dc73202d599be048eb4a2335d6be9bb365d114615f6d5')

load_from = locked_checkpoint
checkpoint = locked_checkpoint
img_scale = (2048, 2048)
num_dataset_classes = 18
num_train_classes = 18
train_batch_size_per_gpu = 1
max_iters = 240000
warmup_iters = 5000
base_lr = 1.0e-4

model = dict(
    num_train_classes=num_train_classes,
    num_test_classes=num_dataset_classes,
    bbox_head=dict(head_module=dict(num_classes=num_train_classes)),
    train_cfg=dict(assigner=dict(num_classes=num_train_classes)),
    test_cfg=dict(score_thr=1e-6),
    neck=dict(
        vlg_residual_mode='attention_gated',
        vlg_residual_gain=0.1))

# Fixed canonical prompts keep the train/test semantic mapping stable.  The
# affine transform is omitted because its random shrink can erase tiny UAV
# objects before they reach the detector.
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='YOLOv5KeepRatioResize', scale=img_scale),
    dict(
        type='LetterResize',
        scale=img_scale,
        allow_scale_up=True,
        pad_val=dict(img=114.0)),
    dict(type='YOLOv5HSVRandomAug'),
    dict(type='mmdet.RandomFlip', prob=0.5),
    dict(type='LoadText'),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'flip', 'flip_direction',
                   'texts')),
]

train_dataloader = dict(
    batch_size=train_batch_size_per_gpu,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    dataset=dict(pipeline=train_pipeline))

optim_wrapper = dict(
    accumulative_counts=2,
    optimizer=dict(
        lr=base_lr,
        batch_size_per_gpu=train_batch_size_per_gpu))

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.1,
        by_epoch=False,
        begin=0,
        end=warmup_iters),
    dict(
        type='CosineAnnealingLR',
        by_epoch=False,
        begin=warmup_iters,
        end=max_iters,
        T_max=max_iters - warmup_iters,
        eta_min_ratio=0.05),
]

default_hooks = dict(
    checkpoint=dict(
        by_epoch=False,
        interval=10000,
        max_keep_ckpts=5,
        save_last=True),
    param_scheduler=dict(_delete_=True, type='ParamSchedulerHook'))

train_cfg = dict(max_iters=max_iters, val_interval=max_iters + 1)
work_dir = './work_dirs/uav_ovd/webuav_large_scale_tessera_pan_lvis_v4'

experiment_protocol = dict(
    adaptation='high-resolution canonical-prompt full detector adaptation v4',
    dataset='WebUAV-3M high-confidence whole-entity detector conversion v1',
    initialization=locked_checkpoint,
    initialization_sha256=locked_checkpoint_sha256,
    architecture='TesseraPAN attention_gated residual_gain=0.1',
    vocabulary_classes=num_dataset_classes,
    online_training_classes=num_train_classes,
    input_resolution=img_scale,
    augmentation='2048 keep-ratio + HSV + flip; no random affine',
    optimizer='AdamW inherited parameter groups; effective batch 2; cosine decay',
    trainable='image backbone, inherited neck, Tessera paths, bbox head, classifier',
    max_iters=max_iters,
    seed=3407,
)
