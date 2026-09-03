# MAE-OVD Training Config — v2-l, 1280x1280, **2 GPUs**, 50 epochs, 50k LVIS subset
#
# Switched dataset from Objects365 to LVIS to rule out an Obj365 data issue.
# Architecture diff vs. YOLO-World v2-l 1280ft:
#   neck: YOLOWorldPAFPN -> BiTLPAN
#
# Reuses YOLO-World's backbone, CLIP, optimizer, EMA, ATSS, losses.
# Uses a 50,000-image LVIS subset for training.
#
# Key class-count design (the LVIS-specific part):
#   num_classes           = 1203   # full LVIS vocab (test-time)
#   num_training_classes  = 80     # per-batch text-prompt budget (head output dim)
#   bbox_head.num_classes = 80     # match num_training_classes
#   RandomLoadText: num_neg_samples=(1203,1203), max_num_samples=80,
#                   padding_to_max=True -> at every step we draw 80 prompts
#                   (positives + negatives) from the 1203-class pool.
#
# Hardware: 2 GPUs, batch_size_per_gpu=4, effective batch = 8.
# Launch:   bash tools/dist_train.sh configs/pretrain/v2_l_bitl_pan_lvis_50k_50ep_2gpu.py 2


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
train_batch_size_per_gpu = 4       # per-GPU batch; 2 GPUs -> effective batch = 8
num_gpus = 2
base_lr = 2e-4
weight_decay = 0.025

# ── Class counts (LVIS-specific, the crux of the request) ────────────────
num_classes = 1203
num_training_classes = 80

# Official YOLO-World v2-l 1280ft checkpoint (obj365v1+goldg pretrained).
load_from = str(WORKSPACE_CODE / 'YOLO-World'/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'

# Local CLIP to avoid HuggingFace online.
text_model_name = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'

# ── Model: BiTLPAN neck, 80-class head, 1203-class test vocab ─────────────
model = dict(
    backbone=dict(
        text_model=dict(model_name=text_model_name),
    ),
    neck=dict(
        type='BiTLPAN',                      # was: YOLOWorldPAFPN
        guide_channels=512,
        embed_channels=[128, 256, 256],
        num_heads=[4, 8, 8],
    ),
    num_test_classes=num_classes,             # 1203 (overrides base)
    num_train_classes=num_training_classes,    # 80 (overrides base)
    bbox_head=dict(
        type='YOLOWorldHead',
        head_module=dict(
            type='YOLOWorldHeadModule',
            use_bn_head=True,
            embed_dims=512,
            num_classes=num_training_classes,    # 80, NOT 1203
        ),
    ),
    train_cfg=dict(assigner=dict(num_classes=num_training_classes)),  # 80
)

# ── Pipeline: mosaic + affine + LVIS text prompt ──────────────────────────
train_pipeline = [
    *_base_.pre_transform,
    dict(type='MultiModalMosaic',
         img_scale=_base_.img_scale,
         pad_val=114.0,
         pre_transform=_base_.pre_transform),
    dict(type='YOLOv5RandomAffine',
         max_rotate_degree=0.0,
         max_shear_degree=0.0,
         scaling_ratio_range=(1 - _base_.affine_scale, 1 + _base_.affine_scale),
         max_aspect_ratio=_base_.max_aspect_ratio,
         border=(-_base_.img_scale[0] // 2, -_base_.img_scale[1] // 2),
         border_val=(114, 114, 114)),
    *_base_.last_transform[:-1],
    # ── LVIS text-prompt transform (replaces the obj365v1 one) ────────
    dict(type='RandomLoadText',
         num_neg_samples=(num_classes, num_classes),
         max_num_samples=num_training_classes,
         padding_to_max=True,
         padding_value=''),
    dict(type='mmdet.PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'flip',
                    'flip_direction', 'texts')),
]

train_pipeline_stage2 = [
    *_base_.pre_transform,
    dict(type='YOLOv5KeepRatioResize', scale=_base_.img_scale),
    dict(type='LetterResize',
         scale=_base_.img_scale,
         allow_scale_up=True,
         pad_val=dict(img=114.0)),
    dict(type='YOLOv5RandomAffine',
         max_rotate_degree=0.0,
         max_shear_degree=0.0,
         scaling_ratio_range=(1 - _base_.affine_scale, 1 + _base_.affine_scale),
         max_aspect_ratio=_base_.max_aspect_ratio,
         border_val=(114, 114, 114)),
    *_base_.last_transform[:-1],
    dict(type='RandomLoadText',
         num_neg_samples=(num_classes, num_classes),
         max_num_samples=num_training_classes,
         padding_to_max=True,
         padding_value=''),
]

# ── Data: 50k LVIS-train subset ──────────────────────────────────────────
# LVIS root layout: train2017/ + val2017/ + annotations/lvis_v1_train.json.
# file_name in the JSON already contains the split prefix
# (e.g. "train2017/000000000009.jpg"), so data_prefix['img'] is empty.
_lvis_root = 'workspace/data/Train_dataset/LVIS/'
_lvis_train_ann = 'annotations/lvis_v1_train.json'

lvis_train_dataset = dict(
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5LVISV1Dataset',
        data_root=_lvis_root,
        ann_file=_lvis_train_ann,
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
    ),
    class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json',
    pipeline=train_pipeline,
)

train_dataloader = dict(
    batch_size=train_batch_size_per_gpu,
    collate_fn=dict(type='yolow_collate'),
    dataset=dict(
        _delete_=True,
        type='ConcatDataset',
        datasets=[lvis_train_dataset],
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

# ── Checkpoint / hooks ────────────────────────────────────────────────────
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

custom_hooks = [
    dict(type='EMAHook',
         ema_type='ExpMomentumEMA',
         momentum=0.0001,
         update_buffers=True,
         strict_load=False,
         priority=49),
    dict(type='mmdet.PipelineSwitchHook',
         switch_epoch=max_epochs - close_mosaic_epochs,
         switch_pipeline=train_pipeline_stage2),
]

work_dir = './work_dirs/mae_ovd_v2l_bitl_lvis_50k_50ep_2gpu'