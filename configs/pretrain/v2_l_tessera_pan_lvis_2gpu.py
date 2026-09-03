# MAE-OVD Training Config — v2-l, **2 GPUs**, LVIS train, TesseraPAN.
# ─────────────────────────────────────────────────────────────────────
# Fine-tunes the YOLO-World v2-l 1280ft obj365v1 checkpoint on the
# LVIS train split following YOLO-World's own finetune_lvis/ config
# (configs/finetune_lvis/v2_s_stageB_lvis_finetune.py):
#
#   - LVIS train (~100k images, all 1203 categories present in annotations)
#   - RandomLoadText online vocabulary M=80 (paper §3.2 default)
#   - eval on LVIS minival with full 1203-class vocabulary; AP_r is the
#     headline zero-shot generalization metric (paper §4.4 / Tab.7)
#   - max_epochs = 20, base_lr = 2e-4, weight_decay = 0.025
#
# Architectural diff vs. YOLO-World v2-l 1280ft:
#   neck: YOLOWorldPAFPN -> TesseraPAN
#   (TesseraPAN inits to bit-identical epoch-0 forward with RepVL-PAN,
#    see tools/validate_tessera_pan.py)
#
# Class-number handling:
#   num_classes            = 1203  # full LVIS vocab (test-time)
#   num_training_classes   = 80    # per-batch text-prompt budget (head output dim)
#   bbox_head.num_classes  = 80    # match num_training_classes
#   RandomLoadText: num_neg_samples=(80,80), max_num_samples=80,
#                   padding_to_max=True -> at every step we draw 80 prompts
#                   (positives + negatives) from the 1203-class pool.
#
# Hyperparameters inherit the same hotfixes as v2_l_tessera_pan_50k_50ep_2gpu.py:
#   - cosine schedule + lr_factor=0.05 + warmup_epochs=1
#   - tight grad clipping (max_norm=1.0)
#   - TesseraParamwiseWarmup: 3-epoch freeze, 5-epoch ramp
#
# Hardware: 2 GPUs, batch_size_per_gpu=4, effective batch = 8.
# Launch:   bash tools/dist_train.sh configs/pretrain/v2_l_tessera_pan_lvis_2gpu.py 2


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

_base_ = '../pretrain/v2_l_tessera_pan_50k_50ep_2gpu.py'

custom_imports = dict(
    imports=['yolo_world', 'maeovd.models.necks.tessera_pan',
             'maeovd.engine_hooks.paramwise_warmup'],
    allow_failed_imports=False,
)

# ── Hyper-parameters ──────────────────────────────────────────────────────
max_epochs = 20
close_mosaic_epochs = 2
save_epoch_intervals = 2
train_batch_size_per_gpu = 4
num_gpus = 2
base_lr = 5e-4                     # matches the 50k_50ep recipe (linear-scaled)
weight_decay = 0.025

# ── Class counts (LVIS-specific) ─────────────────────────────────────────
num_classes = 1203
num_training_classes = 80
num_test_classes = 1203

# ── Checkpoint to fine-tune from ─────────────────────────────────────────
load_from = str(WORKSPACE_CODE / 'YOLO-World'/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'

text_model_name = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'

# ── Model: TesseraPAN neck + 80-class head ───────────────────────────────
model = dict(
    backbone=dict(
        text_model=dict(model_name=text_model_name),
    ),
    num_train_classes=num_training_classes,
    num_test_classes=num_test_classes,
    bbox_head=dict(
        type='YOLOWorldHead',
        head_module=dict(
            type='YOLOWorldHeadModule',
            use_bn_head=True,
            embed_dims=512,
            num_classes=num_training_classes,
        ),
    ),
    train_cfg=dict(assigner=dict(num_classes=num_training_classes)),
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
    # LVIS text-prompt transform: samples M=80 nouns from the 1203-class pool.
    dict(type='RandomLoadText',
         text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json',
         prompt_format='{}',
         num_neg_samples=(num_training_classes, num_training_classes),
         max_num_samples=num_training_classes),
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
         text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json',
         prompt_format='{}',
         num_neg_samples=(num_training_classes, num_training_classes),
         max_num_samples=num_training_classes),
]

# ── Data: LVIS train (full 100k images, all 1203 cats present) ────────────
_lvis_data_root = 'workspace/data/Train_dataset/LVIS'
_lvis_train_ann = 'annotations/lvis_v1_train.json'
_lvis_minival_ann = 'lvis_v1_minival_inserted_image_name.json'

train_dataloader = dict(
    batch_size=train_batch_size_per_gpu,
    collate_fn=dict(type='yolow_collate'),
    dataset=dict(
        _delete_=True,
        type='ConcatDataset',
        datasets=[dict(
            type='MultiModalDataset',
            dataset=dict(
                type='YOLOv5LVISV1Dataset',
                data_root=_lvis_data_root,
                ann_file=_lvis_train_ann,
                data_prefix=dict(img=''),
                filter_cfg=dict(filter_empty_gt=True, min_size=32),
            ),
            class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json',
            pipeline=train_pipeline,
        )],
        ignore_keys=['classes', 'palette'],
    ),
    num_workers=8,
    persistent_workers=True,
)

# ── Validation: LVIS minival on full 1203 classes (paper §4.2) ───────────
val_dataloader = dict(
    dataset=dict(
        type='MultiModalDataset',
        dataset=dict(
            type='YOLOv5LVISV1Dataset',
            data_root=_lvis_data_root,
            ann_file=_lvis_minival_ann,
            data_prefix=dict(img=''),
            test_mode=True,
            batch_shapes_cfg=None,
        ),
        class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json',
        pipeline=_base_.test_pipeline,
    ),
    batch_size=4,
)
test_dataloader = val_dataloader

val_evaluator = dict(
    type='mmdet.LVISMetric',
    ann_file=f'{_lvis_data_root}/{_lvis_minival_ann}',
    metric='bbox',
)
test_evaluator = val_evaluator

train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=10,
    dynamic_intervals=[((max_epochs - close_mosaic_epochs),
                        _base_.val_interval_stage2)],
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
        lr_factor=0.05,
        max_epochs=max_epochs,
        scheduler_type='cosine',
        warmup_epochs=1,
        warmup_mim_iter=500,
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
    # Hold new TesseraPAN modules' lr_mult at 0 for 3 epochs so the textual
    # alignment weights re-stabilise after the LVIS switch, then ramp to 0.1.
    dict(type='TesseraParamwiseWarmup',
         warmup_epochs=3,
         ramp_epochs=5,
         target_lr_mult=0.1),
    dict(type='mmdet.PipelineSwitchHook',
         switch_epoch=max_epochs - close_mosaic_epochs,
         switch_pipeline=train_pipeline_stage2),
]

work_dir = './work_dirs/mae_ovd_v2l_tessera_lvis_2gpu'