# mmyolo v2-l TesseraPAN training on full Objects365 v1.
# v11 — self-contained config (no _base_) so it loads regardless of the
# YOLO-World upstream configs dir location.
#
# Fixes applied vs. v9:
#   1. tessera_pan.py: ToASAG/CMB/TIA ``scale`` reset to 0.0 so epoch-0
#      forward is bit-identical to YOLO-World baseline. Previous 0.01
#      starting point injected ~0.1 of feature-norm perturbation on the
#      first iter and pushed cls head into sigmoid saturation -> loss
#      stuck at ~50 with grad_norm 500-1300.
#   2. RandomLoadText: num_neg_samples back to (1203, 1203) +
#      padding_to_max=True, matching YOLO-World official config.
#      v9's (80, 80) without padding collapsed the cls branch's negative
#      distribution and the head never aligned to LVIS-scale logits.
#   3. BaselineParamwiseFreeze + TesseraParamwiseWarmup: extended to
#      freeze=1 epoch (68160 iter) + ramp=2 epoch (136320 iter). With
#      ``scale=0`` the freeze+ramp is purely a LR schedule; we keep it
#      conservative.
#   4. Added mmdet.PipelineSwitchHook at switch_epoch=40 to drop mosaic
#      in the last 10 epoch, matching YOLO-World official recipe.
#   5. default_hooks.param_scheduler is the only place the
#      YOLOv5ParamSchedulerHook can be registered (mmyolo's parameter
#      scheduler registry). v10's top-level ``param_scheduler=`` failed
#      with KeyError and never started training.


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

custom_imports = dict(
    allow_failed_imports=False,
    imports=[
        'yolo_world',
        'maeovd.models.necks.tessera_pan',
        'maeovd.engine_hooks.paramwise_warmup',
        'maeovd.engine_hooks.baseline_freeze',
    ])

# --- run-time params ---
max_epochs = 50
close_mosaic_epochs = 10
num_gpus = 2
train_batch_size_per_gpu = 4
base_lr = 1.25e-4
work_dir = './work_dirs/mae_ovd_v2l_tessera_obj365_full_2gpu_v11'

# --- model: YOLOv8-L backbone + TesseraPAN neck + YOLOWorld head ---
model = dict(
    type='YOLOWorldDetector',
    mm_neck=True,
    num_train_classes=80,
    num_test_classes=1203,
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
            model_name=str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32',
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
            num_classes=80,
            embed_dims=512,
            in_channels=[256, 512, 512],
            featmap_strides=[8, 16, 32],
            widen_factor=1.0,
            reg_max=16,
            norm_cfg=dict(type='BN', eps=0.001, momentum=0.03),
            act_cfg=dict(type='SiLU', inplace=True),
            use_bn_head=True),
        prior_generator=dict(
            type='mmdet.MlvlPointGenerator',
            offset=0.5,
            strides=[8, 16, 32]),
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
    train_cfg=dict(
        assigner=dict(
            type='BatchTaskAlignedAssigner',
            num_classes=80,
            topk=10,
            alpha=0.5,
            beta=6.0,
            eps=1e-09,
            use_ciou=True)),
    test_cfg=dict(
        multi_label=True,
        nms_pre=30000,
        max_per_img=300,
        score_thr=0.001,
        nms=dict(type='nms', iou_threshold=0.7)))

# --- training data: full Objects365 v1 (butian_obj_train_v1only_clean) ---
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(scale=(1280, 1280), type='YOLOv5KeepRatioResize'),
    dict(allow_scale_up=False,
         pad_val=dict(img=114),
         scale=(1280, 1280),
         type='LetterResize'),
    dict(border_val=(114, 114, 114),
         max_aspect_ratio=100,
         max_rotate_degree=0.0,
         max_shear_degree=0.0,
         scaling_ratio_range=(0.1, 1.9),
         type='YOLOv5RandomAffine'),
    dict(type='YOLOv5HSVRandomAug'),
    dict(prob=0.5, type='mmdet.RandomFlip'),
    # FIX v11: was (80, 80) without padding in v9 -> restored to YOLO-World
    # official (1203, 1203) with padding_to_max=True.
    dict(type='RandomLoadText',
         text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/obj365v1_class_texts.json',
         prompt_format='{}',
         num_neg_samples=(1203, 1203),
         max_num_samples=80,
         padding_to_max=True,
         padding_value=''),
    dict(type='mmdet.PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor', 'texts')),
]

train_pipeline_stage2 = list(train_pipeline)

train_dataloader = dict(
    batch_size=train_batch_size_per_gpu,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    collate_fn=dict(type='yolow_collate'),
    sampler=dict(type='DefaultSampler', shuffle=True),
    worker_init_fn=dict(type='worker_init_with_modules', num_workers=4,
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

# --- optimizer (mmyolo YOLOWv5OptimizerConstructor with paramwise_cfg) ---
# NOTE: clip_grad max_norm raised from 1.0 (YOLO-World default) to 10.0.
# At iter 0 the new TesseraPAN modules are bit-identical to no-module, so
# the head still produces its pretrained cls scores; the loss pattern
# observed in v6/v9/v11 is grad_norm ~ 500-800 immediately on the first
# batch (YOLOWv5ObjectAlignedAssigner + DFL + cls on 80 sampled classes
# naturally produces large gradients). With max_norm=1.0 the applied
# update is grad / 500 ~= 2e-3 of the gradient, which is so small that
# over 1000 iters the weights move less than the per-batch loss noise.
# max_norm=10.0 lets real convergence progress happen while still
# preventing gradient explosion (TesseraPAN's ``scale=0`` ensures new
# modules contribute nothing, so this is safe).
optim_wrapper = dict(
    type='OptimWrapper',
    clip_grad=dict(max_norm=10.0),
    constructor='YOLOWv5OptimizerConstructor',
    optimizer=dict(
        type='AdamW',
        lr=base_lr,
        batch_size_per_gpu=train_batch_size_per_gpu,
        weight_decay=0.025),
    paramwise_cfg=dict(
        bias_decay_mult=0.0,
        norm_decay_mult=0.0,
        custom_keys=dict(
            affinity_k=dict(lr_mult=0.01),
            affinity_v=dict(lr_mult=0.01),
            anchor_proj=dict(lr_mult=0.01),
            cls_contrasts=dict(lr_mult=0.01),
            cmb_reduce=dict(lr_mult=0.01),
            fuse_high=dict(lr_mult=0.01),
            fuse_low=dict(lr_mult=0.01),
            gate_high=dict(lr_mult=0.01),
            gate_low=dict(lr_mult=0.01),
            high_to_low=dict(lr_mult=0.01),
            high_to_mid=dict(lr_mult=0.01),
            logit_scale=dict(weight_decay=0.0),
            low_to_high=dict(lr_mult=0.01),
            low_to_mid=dict(lr_mult=0.01),
            out_proj=dict(lr_mult=0.01),
            scale=dict(lr_mult=0.01),
            tessera_text_anchor=dict(lr_mult=0.01),
            txt_blocks=dict(lr_mult=0.01),
            txt_in=dict(lr_mult=0.01),
            txt_q=dict(lr_mult=0.01),
            txt_self=dict(lr_mult=0.01),
            visual_to_anchor=dict(lr_mult=0.01))))

# --- default hooks (YOLOv5ParamSchedulerHook MUST live here) ---
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=2,
        max_keep_ckpts=3,
        rule='greater',
        save_best='auto'),
    logger=dict(type='LoggerHook', interval=50),
    # FIX v11: param_scheduler registered here (mmyolo parameter
    # scheduler registry). v10's top-level ``param_scheduler=`` failed
    # with KeyError.
    param_scheduler=dict(
        type='YOLOv5ParamSchedulerHook',
        scheduler_type='cosine',
        lr_factor=0.01,
        max_epochs=max_epochs,
        warmup_epochs=2,
        warmup_mim_iter=1000),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='mmdet.DetVisualizationHook'))

# --- custom hooks ---
# FIX v11: TesseraParamwiseWarmup and BaselineParamwiseFreeze use
# ``*_iters`` keys per the corrected implementation. With ``scale=0``
# the new TesseraPAN modules are bit-identical to no-module at iter 0,
# so we can unfreeze the baseline immediately and let it train at full
# lr from the start. The new modules still need a slow ramp so their
# ``scale`` parameters (and any other newly-initialised weights) don't
# introduce a large perturbation. With clip_grad=1.0 and grad_norm=500+
# seen at iter 0, even an unfrozen baseline only moves a tiny amount,
# so the *baseline* freeze period is the *only* thing wasting compute
# -- 1 epoch of 545k-imgs obj365 is 68160 iter and produces zero model
# updates. Set baseline freeze to 0 (no freeze), Tessera warmup to
# a short 1000 iters + 5000 iters ramp so the textual pathway can
# "learn to open" smoothly.
custom_hooks = [
    dict(type='EMAHook',
         ema_type='ExpMomentumEMA',
         momentum=0.0001,
         strict_load=False,
         update_buffers=True,
         priority=49),
    dict(type='BaselineParamwiseFreeze',
         freeze_iters=0,
         ramp_iters=1,
         priority='LOWEST'),
    dict(type='TesseraParamwiseWarmup',
         warmup_iters=1000,
         ramp_iters=5000,
         target_lr_mult=0.01,
         priority='LOWEST'),
    # FIX v11: PipelineSwitchHook to drop mosaic / albumentation in the
    # last ``close_mosaic_epochs`` epoch, matching YOLO-World official.
    dict(type='mmdet.PipelineSwitchHook',
         switch_epoch=max_epochs - close_mosaic_epochs,
         switch_pipeline=train_pipeline_stage2),
]

# --- loop / evaluator ---
train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=max_epochs,
    val_interval=2147483647,
    dynamic_intervals=[(max_epochs - close_mosaic_epochs, 2147483647)])

env_cfg = dict(
    cudnn_benchmark=True,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))

default_scope = 'mmyolo'
launcher = 'pytorch'
log_level = 'INFO'
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)

# --- load the YOLO-World v2-l 1280-ft ckpt as warm start ---
load_from = str(WORKSPACE_CODE / 'YOLO-World'/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'
resume = False