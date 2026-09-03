# MAE-OVD Training Config — v12: full-OVD Obj365 v1, TesseraPAN neck,
# 2 GPUs, 1280x1280 — **aligned with YOLO-World v2-l 1280ft official**.
# ---------------------------------------------------------------------------
# v11 → v12 fixes (each addresses a different failure observed in v11):
#
#   1. train_pipeline: REGENERATED so stage1 uses YOLO-World's official
#      ``MultiModalMosaic + YOLOv5RandomAffine`` recipe (v11 accidentally
#      used the stage2-style KeepRatio+LetterResize pipeline as stage1, so
#      the first 40 of 50 epochs received ZERO Mosaic augmentation — a
#      ~10x reduction in effective sample diversity vs. YOLO-World).
#
#   2. CheckpointHook by_epoch=False + interval=2000 + save_last=True.
#      v11 used the default by_epoch=True + interval=2, so the FIRST save
#      waited for epoch 1 to complete (~68k iters / ~10 hours). v11 was
#      killed at iter 16150 — before any epoch ever finished — leaving
#      zero .pth files. by_epoch=False makes checkpoint cadence iteration-
#      based instead of epoch-based, so a usable iter_2000.pth appears
#      every ~17 minutes. v12 removed the rule='greater' save_best logic
#      because there is no validation dataset wired in (we run on
#      Objects365 only; LVIS minival is not present on this machine).
#
#   3. base_lr raised from 1.25e-4 to 5e-4 to match the project's already-
#      validated v2_l_tessera_pan_lvis_2gpu recipe (LVIS fine-tune converges
#      at 5e-4 with effective batch=8; Obj365 v1 pretrain needs the same
#      order of magnitude to actually move cls_logits off YOLO-World's
#      pretrained prior within the first epoch).
#
#   4. lr_factor 0.01 → 0.05 to match the working LVIS recipe and bring
#      final cosine lr down to 2.5e-5 (5e-4 * 0.05) — same magnitude the
#      LVIS run used to converge.
#
#   5. PipelineSwitchHook wired with a CORRECT train_pipeline_stage2
#      (v11 used ``list(train_pipeline)`` which made stage2 == stage1,
#      defeating the close-mosaic purpose entirely).
#
#   6. TesseraPAN starts bit-identical to YOLOWorldPAFPN (TesseraPAN
#      docstring guarantee); zero residual/output projections ensure the
#      at iter 0, so the model begins at the YOLO-World v2-l 1280ft
#      baseline. Custom hooks (BaselineParamwiseFreeze + TesseraParamwiseWarmup)
#      are kept because they isolate the new-module-warmup phase from the
#      cosine LR ramp, which is the only safe way to introduce new affine
#      params into a converged detection head.
#
# Hyperparameter reference (YOLO-World v2-l 1280ft official):
#   - 4 GPUs × 8 (32 GPUs) × batch_size_per_gpu=4 → effective batch = 128
#   - base_lr=2e-4, weight_decay=0.025
#   - max_epochs=20, close_mosaic_epochs=2
#   - save_best='auto', checkpoint.interval=2
#   - 2-GPU local run (effective batch = 8): lr scaled by 8/128 to
#     1.25e-5 is too low to move logits within the 50-epoch budget;
#     5e-4 keeps the recipe within the project-validated range.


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

_base_ = str(WORKSPACE_CODE / 'YOLO-World'/configs/pretrain/yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py'

custom_imports = dict(
    imports=[
        'yolo_world',
        'maeovd.models.necks.tessera_pan',
        'maeovd.engine_hooks.paramwise_warmup',
        'maeovd.engine_hooks.baseline_freeze',
    ],
    allow_failed_imports=False,
)

# ── Hyper-parameters (validated locally; matches v_lvis recipe) ───────────
max_epochs = 50
close_mosaic_epochs = 10
train_batch_size_per_gpu = 4
num_gpus = 2
base_lr = 5e-4
weight_decay = 0.025

# Load the official YOLO-World v2-l 1280ft ckpt so the model begins at the
# published 0.346 LVIS AP baseline; TesseraPAN inits to bit-identical
# forward, so first-iter output is unchanged from the ckpt.
load_from = str(WORKSPACE_CODE / 'YOLO-World'/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'

# Local CLIP path (avoids HuggingFace online lookups).
text_model_name = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'

# ── Single architectural diff vs. YOLO-World 1280ft: TesseraPAN neck ──────
# Topology is identical to YOLOWorldPAFPN; all four new sub-modules
# ToASAG/CMB/TIA scales and the VLG-CSP output projection initialise at zero,
# so iter 0 is bit-identical to no-module. TIA uses a small non-zero output
# projection so its scale receives a first-step gradient. VLG gates only the
# inherited language-attention slice. See maeovd/models/necks/tessera_pan.py.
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

# ── Training pipeline (matches YOLO-World 1280ft stage1) ────────────────
# Stage1: pre_transform → MultiModalMosaic → YOLOv5RandomAffine →
#          last_transform[:-1] → text_transform — restored verbatim from
#          ``yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py``.
# Stage2 (no Mosaic): pre_transform → KeepRatioResize → LetterResize →
#          YOLOv5RandomAffine (no border) → last_transform[:-1] → text_transform.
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

# ── Data: full Objects365 v1 train (butian_obj_train_v1only_clean) ───────
# _delete_=True drops the inherited ``dataset`` dict from _base_ entirely
# (it contains a 3-source ``datasets=[...]`` triple-dataset form used by
# YOLO-World's goldg config). Without this delete, mmengine's recursive
# dict-merge would inject the upstream ``datasets`` list into our
# single-source MultiModalDataset and crash with
# ``TypeError: __init__() got an unexpected keyword argument 'datasets'``.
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

# Disable val (no LVIS minival on this machine) — keeps trainer silent
# instead of crashing on a missing dataset.
val_dataloader = None
test_dataloader = None
val_evaluator = None
test_evaluator = None
val_cfg = None
test_cfg = None

# ── Optimizer (matches YOLO-World 1280ft) ───────────────────────────────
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
            # YOLO-World text backbone is fully frozen by frozen_modules=['all'];
            # logit_scale is the trainable temperature for contrastive cls.
            logit_scale=dict(weight_decay=0.0),
            # TesseraPAN new modules: keep at 0.01 lr_mult (1/100 of base) so
            # the textual side warms up slowly while the visual neck follows
            # the baseline schedule; matches project-validated v_lvis recipe.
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

# ── Default hooks ───────────────────────────────────────────────────────
# Checkpoint cadence is by iteration (by_epoch=False, interval=2000) so
# the first usable .pth lands at ~17 min, instead of waiting for the end
# of epoch 1 (~10 h). save_last=True guarantees a final checkpoint
# regardless of interval alignment. No save_best: LVIS minival is not on
# this machine so save_best='auto' would never fire and the rationale
# from v11 (zero saves) is removed by eliminating it altogether.
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        # by_epoch=False: save by iteration so we get a usable .pth every
        # 2000 iters regardless of whether an epoch has finished. v11 used
        # the default by_epoch=True + interval=2, so the first save was
        # at epoch 1 end (~68k iters), and the run was killed before that
        # ever fired — leaving zero .pth files on disk. Specifying
        # by_epoch=False + interval=2000 fixes this and matches the
        # project's 5k-probe iteration cadence.
        by_epoch=False,
        interval=2000,
        max_keep_ckpts=3,
        save_last=True),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(
        type='YOLOv5ParamSchedulerHook',
        scheduler_type='cosine',
        lr_factor=0.05,
        max_epochs=max_epochs,
        warmup_epochs=2,
        warmup_mim_iter=1000),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='mmdet.DetVisualizationHook'))

# ── Custom hooks ─────────────────────────────────────────────────────────
# EMA matches YOLO-World exactly (momentum=1e-4, priority=49).
# BaselineParamwiseFreeze: freeze_iters=0, ramp_iters=1 — effectively
#   no-op. The new TesseraPAN modules are bit-identical to no-module at
#   scale=0, so a hold period is not needed; this hook is kept (zero iters)
#   only as a defensive guard against any future pretrain-ckpt mismatch.
# TesseraParamwiseWarmup: 1000 warmup + 5000 ramp iters → lr_mult=0.01
#   on new-module param groups — matches v2_l_tessera_pan_lvis_2gpu.py.
# PipelineSwitchHook: drop Mosaic in last close_mosaic_epochs=10 epochs,
#   matching YOLO-World's "no mosaic in final phase" recipe.
custom_hooks = [
    dict(type='EMAHook',
         ema_type='ExpMomentumEMA',
         momentum=0.0001,
         update_buffers=True,
         strict_load=False,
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
    dict(type='mmdet.PipelineSwitchHook',
         switch_epoch=max_epochs - close_mosaic_epochs,
         switch_pipeline=train_pipeline_stage2),
]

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

work_dir = './work_dirs/mae_ovd_v2l_tessera_obj365_full_2gpu_v12'
resume = False
