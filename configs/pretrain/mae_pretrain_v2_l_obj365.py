# MAE Pretrain/Fine-tune Config for YOLO-World Backbone Enhancement
# =========================================================
#
# This config performs MAE-based pretraining on the YOLO-World backbone.
# Key features:
#
#   1. Loads YOLO-World v2-l 1280ft checkpoint for backbone initialization
#   2. Trains only backbone + MAE decoder (neck/head frozen)
#   3. SparK-style masking on backbone features during MAE forward
#   4. Uses Objects365 v1 dataset for pretraining
#
# The config is designed for "pretrain then fine-tune" workflow:
#   - Pretrain: MAE loss as primary objective
#   - The trained backbone can be extracted for downstream detection tasks
#
# Quick start:
#   PYTHONPATH=".:third_party/mmyolo:$PYTHONPATH" bash tools/train.py \
#     configs/pretrain/mae_pretrain_v2_l_obj365.py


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

_base_ = '../../../YOLO-World/configs/pretrain/yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py'

custom_imports = dict(
    imports=[
        'yolo_world',
        'maeovd.models.necks.tessera_pan',
        'maeovd.engine_hooks.paramwise_warmup',
        'maeovd.engine_hooks.baseline_freeze',
    ],
    allow_failed_imports=False,
)

# =========================================================
# MAE Pretrain Hyperparameters
# =========================================================
max_epochs = 30  # MAE pretrain for 30 epochs
close_mosaic_epochs = 5
train_batch_size_per_gpu = 8  # 2 GPUs x 8 = 16 batch
num_gpus = 2
base_lr = 1e-3  # Higher LR for MAE-only pretraining
weight_decay = 0.05

# MAE-specific hyperparameters
mae_mask_ratio = 0.75  # 75% masking ratio (standard for MAE)
mae_patch_size = 16
mae_spark_style = True  # Apply SparK masking on backbone features
mae_lambda = 1.0  # MAE loss weight (sole loss during pretrain)
mae_decoder_type = 'MAEDecoderMultiScale'  # Multi-scale decoder for better reconstruction

# =========================================================
# Load Pretrained YOLO-World Weights for Backbone
# =========================================================
# Load the official YOLO-World v2-l 1280ft checkpoint as initialization
# This ensures the backbone starts from a strong pretrained state
load_from = str(WORKSPACE_CODE / 'YOLO-World'/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'

# Local CLIP path
text_model_name = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'

# =========================================================
# Model Configuration
# =========================================================
# Use YOLOWorldMAEPretrainDetector for MAE-only pretraining
model = dict(
    type='YOLOWorldMAEPretrainDetector',
    mm_neck=True,
    num_train_classes=80,
    num_test_classes=1203,
    freeze_neck_and_head=True,  # Only train backbone + MAE decoder
    freeze_text_model=True,  # Keep text encoder frozen
    data_preprocessor=dict(
        type='YOLOWDetDataPreprocessor',
        bgr_to_rgb=True,
        mean=[0.0, 0.0, 0.0],
        std=[255.0, 255.0, 255.0]),
    backbone=dict(
        type='MultiModalYOLOBackbone',
        image_model=dict(
            type='YOLOv8CSPDarknet',
            arch='P5',
            deepen_factor=1.0,
            widen_factor=1.0,
            last_stage_out_channels=512,
            norm_cfg=dict(type='BN', eps=0.001, momentum=0.03),
            act_cfg=dict(type='SiLU', inplace=True)),
        text_model=dict(
            type='HuggingCLIPLanguageBackbone',
            model_name=text_model_name,
            frozen_modules=['all'])),
    neck=dict(
        type='TesseraPAN',
        in_channels=[256, 512, 512],
        out_channels=[256, 512, 512],
        guide_channels=512,
        embed_channels=[128, 256, 256],
        num_heads=[4, 8, 8],
        deepen_factor=1.0,
        widen_factor=1.0,
        num_csp_blocks=3,
        num_anchors=8,
        pool_sizes=(5, 3, 2),
        tia_embed=256,
        tia_num_heads=8,
        num_text_layers=1,
        txt_num_heads=4,
        block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv'),
        norm_cfg=dict(type='BN', eps=0.001, momentum=0.03),
        act_cfg=dict(type='SiLU', inplace=True)),
    bbox_head=dict(
        type='YOLOWorldHead',
        head_module=dict(
            type='YOLOWorldHeadModule',
            use_bn_head=True,
            num_classes=80,
            embed_dims=512,
            in_channels=[256, 512, 512],
            widen_factor=1.0,
            reg_max=16,
            norm_cfg=dict(type='BN', eps=0.001, momentum=0.03),
            act_cfg=dict(type='SiLU', inplace=True)),
        prior_generator=dict(
            type='mmdet.MlvlPointGenerator', offset=0.5, strides=[8, 16, 32]),
        bbox_coder=dict(type='DistancePointBBoxCoder'),
        loss_cls=dict(
            type='mmdet.CrossEntropyLoss',
            use_sigmoid=True,
            reduction='none',
            loss_weight=0.5),
        loss_bbox=dict(
            type='IoULoss',
            iou_mode='ciou',
            bbox_format='xyxy',
            reduction='sum',
            return_iou=False,
            loss_weight=7.5),
        loss_dfl=dict(
            type='mmdet.DistributionFocalLoss',
            reduction='mean',
            loss_weight=0.375)),
    # MAE branch configuration
    mae_branch=dict(
        mask_ratio=mae_mask_ratio,
        patch_size=mae_patch_size,
        spark_style=mae_spark_style,
        lambda_mae=mae_lambda,
        spark_learnable_token=False,
    ),
    # MAE decoder configuration - multi-scale for better reconstruction
    mae_decoder=dict(
        type=mae_decoder_type,
        in_chs=(256, 512, 512),  # P3, P4, P5 channels for YOLOv8-l
        patch_size=mae_patch_size,
        fuse_ch=256,
        norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
        act_cfg=dict(type='SiLU', inplace=True),
    ),
)

# =========================================================
# Training Pipeline (Mosaic-based for diversity)
# =========================================================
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
    *_base_.text_transform,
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
    *_base_.text_transform,
]

# =========================================================
# Data Configuration
# =========================================================
train_dataloader = dict(
    _delete_=True,
    batch_size=train_batch_size_per_gpu,
    num_workers=8,
    persistent_workers=True,
    pin_memory=True,
    collate_fn=dict(type='yolow_collate'),
    sampler=dict(type='DefaultSampler', shuffle=True),
    worker_init_fn=dict(type='worker_init_with_modules', num_workers=8,
                        rank=0, seed=0),
    dataset=dict(
        type='MultiModalDataset',
        class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/obj365v1_class_texts.json',
        dataset=dict(
            type='YOLOv5Objects365V1Dataset',
            data_root='workspace/data/Train_dataset/Objects365/train',
            ann_file='butian_obj_train_v1only_clean.json',
            data_prefix=dict(img=''),
            filter_cfg=dict(filter_empty_gt=False, min_size=16)),
        pipeline=train_pipeline))

# Disable validation during MAE pretraining
val_dataloader = None
test_dataloader = None
val_evaluator = None
test_evaluator = None
val_cfg = None
test_cfg = None

# =========================================================
# Optimizer Configuration
# =========================================================
# Only optimize backbone + MAE decoder parameters
optim_wrapper = dict(
    type='OptimWrapper',
    clip_grad=dict(max_norm=10.0),
    constructor='YOLOWv5OptimizerConstructor',
    optimizer=dict(
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu),
    paramwise_cfg=dict(
        bias_decay_mult=0.0,
        norm_decay_mult=0.0,
        custom_keys=dict(
            # Text encoder is frozen
            logit_scale=dict(weight_decay=0.0),
            # MAE decoder: higher LR for faster adaptation
            mae_decoder=dict(lr_mult=1.0),
            # Backbone: standard LR
            backbone=dict(lr_mult=1.0),
            # Neck and head are frozen
            neck=dict(lr_mult=0.0),
            bbox_head=dict(lr_mult=0.0),
        )))

# =========================================================
# Default Hooks
# =========================================================
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=1000,  # Save every 1000 iterations
        max_keep_ckpts=5,
        save_last=True),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(
        type='YOLOv5ParamSchedulerHook',
        scheduler_type='cosine',
        lr_factor=0.1,  # Decay to 10% of initial LR
        max_epochs=max_epochs,
        warmup_epochs=2,
        warmup_mim_iter=500),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
)

# =========================================================
# Custom Hooks
# =========================================================
# EMA for stable training
custom_hooks = [
    dict(type='EMAHook',
         ema_type='ExpMomentumEMA',
         momentum=0.0001,
         update_buffers=True,
         strict_load=False,
         priority=49),
    # Pipeline switch: disable mosaic in final epochs
    dict(type='mmdet.PipelineSwitchHook',
         switch_epoch=max_epochs - close_mosaic_epochs,
         switch_pipeline=train_pipeline_stage2),
]

# =========================================================
# Training Loop Configuration
# =========================================================
train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=max_epochs,
    val_interval=2147483647,  # No validation during pretrain
    dynamic_intervals=[(max_epochs - close_mosaic_epochs, 2147483647)])

# =========================================================
# Environment Configuration
# =========================================================
env_cfg = dict(
    cudnn_benchmark=True,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))

default_scope = 'mmyolo'
launcher = 'pytorch'
log_level = 'INFO'
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)

work_dir = './work_dirs/mae_pretrain_v2l_obj365'
resume = False
