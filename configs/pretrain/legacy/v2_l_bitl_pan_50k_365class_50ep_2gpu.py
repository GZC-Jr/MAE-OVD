# MAE-OVD Training Config — v2-l, 1280x1280, **2 GPUs**, 50 epochs, 50k subset, 365 CLASSES
#
# Changes from v2_l_bitl_pan_50k_50ep_2gpu.py:
#   - num_training_classes: 80 -> 365 (train on ALL Objects365 classes)
#   - This allows BiTLPAN to learn visual features for ALL 365 classes
#
# Single-line diff vs. YOLO-World v2-l 1280ft:
#   neck: YOLOWorldPAFPN -> BiTLPAN
#
# Reuses YOLO-World's backbone, CLIP, optimizer, EMA, ATSS, losses.
# Uses a 50,000-image COCO-format subset for training.
#
# Hardware: 2 GPUs, batch_size_per_gpu=4, effective batch = 8.
# Launch:   bash tools/dist_train.sh configs/pretrain/v2_l_bitl_pan_50k_365class_50ep_2gpu.py 2


from pathlib import Path
import os

def get_gzc_root():
    """获取 GZC 根目录"""
    if 'GZC_ROOT' in os.environ:
        return Path(os.environ['GZC_ROOT'])
    # 从当前文件推断 (向上 6 层)
    return Path(__file__).resolve().parents[6]

GZC_ROOT = get_gzc_root()
WORKSPACE_CODE = GZC_ROOT / "workspace" / "code"

_base_ = str(WORKSPACE_CODE / 'YOLO-World'/configs/pretrain/yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py'

custom_imports = dict(
    imports=['yolo_world', 'maeovd.models.necks.bitl_pan'],
    allow_failed_imports=False,
)

# ── Hyper-parameters ──────────────────────────────────────────────────────
max_epochs = 50
close_mosaic_epochs = 10
save_epoch_intervals = 5
train_batch_size_per_gpu = 4       # per-GPU batch; 2 GPUs → effective batch = 8
num_gpus = 2
base_lr = 2e-4
weight_decay = 0.025

# ── KEY CHANGE: 365 classes instead of 80 ────────────────────────────────
num_training_classes = 365         # was: 80
num_test_classes = 1203           # keep for LVIS evaluation

# Official YOLO-World v2-l 1280ft checkpoint.
load_from = str(WORKSPACE_CODE / 'YOLO-World'/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'

# Local CLIP to avoid HuggingFace online.
text_model_name = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'

# ── Model: update head to 365 classes ────────────────────────────────────
model = dict(
    type='YOLOWorldDetector',
    mm_neck=True,
    num_train_classes=num_training_classes,  # 365 - controls bbox_head.num_classes in loss()
    num_test_classes=num_test_classes,       # 1203
    backbone=dict(
        text_model=dict(model_name=text_model_name),
    ),
    neck=dict(
        type='BiTLPAN',                      # was: YOLOWorldPAFPN
        guide_channels=512,
        embed_channels=[128, 256, 256],
        num_heads=[4, 8, 8],
    ),
    # Update head to 365 classes
    bbox_head=dict(
        type='YOLOWorldHead',
        head_module=dict(
            type='YOLOWorldHeadModule',
            use_bn_head=True,
            embed_dims=512,
            num_classes=num_training_classes,  # 365 instead of 80
        ),
    ),
    train_cfg=dict(assigner=dict(num_classes=num_training_classes)),  # 365 instead of 80
)

# ── Pipeline: full training pipeline with mosaic ─────────────────────────
pre_transform = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, _scope_='mmdet'),
]

train_pipeline = [
    *_base_.pre_transform,
    dict(type='mmdet.LoadAnnotations', with_bbox=True, _scope_='mmdet'),
    dict(type='YOLOv5KeepRatioResize', scale=_base_.img_scale),
    dict(type='LetterResize',
         scale=_base_.img_scale,
         allow_scale_up=False,
         pad_val=dict(img=114)),
    dict(type='YOLOv5RandomAffine',
         border_val=(114, 114, 114),
         max_aspect_ratio=100,
         max_rotate_degree=0.0,
         max_shear_degree=0.0,
         scaling_ratio_range=(0.1, 1.9)),
    dict(type='YOLOv5HSVRandomAug'),
    dict(type='mmdet.RandomFlip', prob=0.5),
    # Key change: train on ALL 365 classes
    dict(type='RandomLoadText',
         text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/obj365v1_class_texts.json',
         prompt_format='{}',
         num_neg_samples=(365, 365),
         max_num_samples=365),
    dict(type='mmdet.PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor', 'texts')),
]

# ── Data: 50k COCO-format subset ───────────────────────────────────────
# Note: annotations/annotations.json stores `file_name` as e.g.
# `images/patch7/objects365_v1_00358753.jpg` — the `images/` prefix is already
# inside the file_name. mmengine joins `data_root + data_prefix['img']` and
# CocoDataset joins again with `file_name`, so data_prefix['img'] must be empty
# (otherwise the final path becomes `<root>/images/images/...`).
obj365_50k_dataset = dict(
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5Objects365V1Dataset',
        data_root=str(WORKSPACE_CODE / 'MAE-OVD'/data/obj365_50k_subset',
        ann_file='annotations/annotations.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=False, min_size=16),
    ),
    class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/obj365v1_class_texts.json',
    pipeline=train_pipeline,
)

train_dataloader = dict(
    batch_size=train_batch_size_per_gpu,
    collate_fn=dict(type='yolow_collate'),
    dataset=dict(
        _delete_=True,
        type='ConcatDataset',
        datasets=[obj365_50k_dataset],
        ignore_keys=['classes', 'palette'],
    ),
    num_workers=8,
    persistent_workers=True,
)

# Disable validation for training.
val_dataloader = None
test_dataloader = None
val_evaluator = None
test_evaluator = None
val_cfg = None
test_cfg = None

train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=2147483647,
    dynamic_intervals=[((max_epochs - close_mosaic_epochs), 2147483647)],
)

# ── Checkpoint settings ─────────────────────────────────────────────────
default_hooks = dict(
    checkpoint=dict(
        interval=save_epoch_intervals,
        max_keep_ckpts=3,
        save_best='auto',
        type='CheckpointHook'),
    logger=dict(interval=50, type='LoggerHook'),
    param_scheduler=dict(
        lr_factor=0.01,
        max_epochs=max_epochs,
        scheduler_type='linear',
        type='YOLOv5ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='mmdet.DetVisualizationHook'),
)

# Allow partial loading when num_classes changes (80 -> 365)
# Head will be randomly initialized for new classes, backbone/neck weights are preserved
custom_hooks = [
    dict(type='EMAHook',
         ema_type='ExpMomentumEMA',
         momentum=0.0001,
         update_buffers=True,
         strict_load=False,  # Allow partial weight loading
         priority=49),
]

work_dir = './work_dirs/mae_ovd_v2l_50k_365class_50ep_2gpu'
