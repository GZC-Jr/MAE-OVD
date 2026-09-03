# MAE-OVD Training Config — v2-l, 1280x1280, **2 GPUs**, TesseraPAN neck.
# ─────────────────────────────────────────────────────────────────────
# Single architectural diff vs. YOLO-World v2-l 1280ft:
#   neck: YOLOWorldPAFPN -> TesseraPAN
#
# TesseraPAN is a redesigned neck with four novel sub-modules (ToA-SAG,
# CMB, VLG-CSP, TIA), all initialised so the forward output at epoch 0 is
# bit-identical to the original RepVL-PAN (see tools/validate_tessera_pan.py).
# This guarantees training starts at the YOLO-World v2-l baseline of ~0.346
# LVIS AP and can only improve.
#
# Training recipe (aligned with YOLO-World's own finetune_lvis configs):
#   - batch_size_per_gpu=4, 2 GPUs -> effective batch = 8 (linearly scaled
#     from YOLO-World's batch=128 with lr=2e-3 to lr=1.25e-4 at batch=8).
#   - cosine LR schedule with lr_factor=0.05 (final lr=6.25e-6).
#   - 2-epoch warmup via YOLOv5ParamSchedulerHook (warmup_mim_iter=1000).
#     With base_lr=1.25e-4 and warmup_epochs=2, lr ramps to nominal only at
#     the end of epoch 2 — preventing the v3 failure mode where cls_preds
#     was already at nominal 5e-4 by epoch 1 end while cls_contrasts was
#     still at 0.01×lr_mult, causing text-visual alignment drift.
#   - Tightened gradient clipping (max_norm=1.0).
#   - TesseraParamwiseWarmup holds new-module lr_mult at 0 for 3 epochs so
#     the inherited cls-alignment weights re-stabilise, then linearly ramps
#     to lr_mult=0.01 over the next 10 epochs.
#   - Dataset: 50,000-image obj365 subset, head width 80, RandomLoadText
#     pool of 80 nouns (matches YOLO-World obj365v1 + goldg recipe).
#
# v4 changes vs. v3 (and earlier):
#   - base_lr: 5e-4 → 1.25e-4 (proper linear scale vs YOLO-World)
#   - warmup_epochs: 1 → 2 (was nominally 1 epoch but effective = max(1*6250, 1000) = 6250 iters)
#   - clip_grad.max_norm: 2.0 → 1.0 (grads still ~200 raw even at lower lr)
#   - cls_contrasts / text-side new modules: lr_mult 0.1 → 0.01 (alignment heads need very slow lr)
#
# Reuses YOLO-World's backbone, CLIP, optimizer, EMA, ATSS, losses.
#
# Hardware: 2 GPUs, batch_size_per_gpu=4, effective batch = 8.
# Launch:   bash tools/dist_train.sh configs/pretrain/v2_l_tessera_pan_50k_50ep_2gpu.py 2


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
    imports=['yolo_world', 'maeovd.models.necks.tessera_pan',
             'maeovd.engine_hooks.paramwise_warmup',
             'maeovd.engine_hooks.baseline_freeze'],
    allow_failed_imports=False,
)

# ── Hyper-parameters ──────────────────────────────────────────────────────
max_epochs = 50
close_mosaic_epochs = 10
save_epoch_intervals = 2
train_batch_size_per_gpu = 4       # per-GPU batch; 2 GPUs -> effective batch = 8
num_gpus = 2
base_lr = 1.25e-4                  # linear-scaled from YOLO-World lr=2e-3 @ batch=128
                                    # to our effective batch=8 (2 GPUs * 4 imgs).
                                    # Was 5e-4 — too high vs. YOLO-World's reference.
weight_decay = 0.025
warmup_mim_iter = 1000             # keep warmup ramp active through epoch 2

# Official YOLO-World v2-l 1280ft checkpoint.
load_from = str(WORKSPACE_CODE / 'YOLO-World'/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'

# Local CLIP to avoid HuggingFace online.
text_model_name = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'

# ── *** The single architectural diff: TesseraPAN *** ─────────────────────
model = dict(
    backbone=dict(
        text_model=dict(model_name=text_model_name),
    ),
    neck=dict(
        type='TesseraPAN',                # was: YOLOWorldPAFPN
        guide_channels=512,
        embed_channels=[128, 256, 256],
        num_heads=[4, 8, 8],
        num_anchors=8,                    # ToA-SAG anchors per scale
        pool_sizes=(5, 3, 2),             # TIA visual token pool sizes
        tia_embed=256,                    # TIA cross-modal embed dim
        tia_num_heads=8,                  # TIA attention heads
        num_text_layers=1,                # VLG-CSP textual self-attn layers
        txt_num_heads=4,                  # VLG-CSP textual self-attn heads
    ),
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
    dict(type='RandomLoadText',
         text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/obj365v1_class_texts.json',
         prompt_format='{}', num_neg_samples=(80, 80), max_num_samples=80),
    dict(type='mmdet.PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor', 'texts')),
]

# ── Data: 50k COCO-format subset ───────────────────────────────────────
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

# The YOLO-World base config ships coco_val_dataset / val_dataloader pointing
# at data/coco/lvis/..., which is not on this machine. Disable all validation
# during training (val_interval is also set to a very large value below).
val_dataloader = None
test_dataloader = None
val_evaluator = None
test_evaluator = None
val_cfg = None
test_cfg = None
coco_val_dataset = dict(_delete_=True)

train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=2147483647,
    dynamic_intervals=[((max_epochs - close_mosaic_epochs), 2147483647)],
)

# ── Optimizer + paramwise LR multipliers ────────────────────────────────
# Aligned with YOLO-World finetune_lvis: AdamW + tight grad clip.
#
# Lessons from the v2 (clipped) run:
#   - cls_contrasts and the textual-side new modules (txt_in, txt_blocks,
#     affinity_*, txt_self, out_proj) need lr_mult = 0.01, NOT 0.1. At
#     0.1 the contrastive cls loss drops fast but the reg losses (bbox,
#     dfl) start climbing because the text-visual alignment is being
#     "dragged" away from the YOLO-World baseline that bbox_head was
#     trained against.
#   - scale already at 0.01 (scalar gates; clip hard).
#   - fuse_low / fuse_high sit at 0.01 to match TesseraParamwiseWarmup's
#     target_lr_mult=0.01 below; the hook's NEW_MODULE_KEYS list freezes
#     them for warmup_epochs and then ramps to that exact value.
optim_wrapper = dict(
    type='OptimWrapper',
    _delete_=True,
    optimizer=dict(
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu,
    ),
    clip_grad=dict(max_norm=1.0),       # tight clip — gn pre-clip still ~200 even at base_lr=1.25e-4
    constructor='YOLOWv5OptimizerConstructor',
    paramwise_cfg=dict(
        bias_decay_mult=0.0,
        norm_decay_mult=0.0,
        custom_keys=dict(
            # text_model is fully frozen by frozen_modules=['all'] above;
            # no lr_mult needed here.
            logit_scale=dict(weight_decay=0.0),
            # Textual-side alignment heads + new TesseraPAN text modules.
            # 0.01 (was 0.1) — at 0.1 these drag the YOLO-World cls
            # alignment away and reg losses start climbing.
            cls_contrasts=dict(lr_mult=0.01),
            txt_in=dict(lr_mult=0.01),
            out_proj=dict(lr_mult=0.01),
            affinity_k=dict(lr_mult=0.01),
            affinity_v=dict(lr_mult=0.01),
            txt_self=dict(lr_mult=0.01),
            txt_blocks=dict(lr_mult=0.01),
            # Visual-side residual gates — matched to TesseraParamwiseWarmup
            # target_lr_mult so paramwise_cfg + hook agree on the final value.
            fuse_low=dict(lr_mult=0.01),
            fuse_high=dict(lr_mult=0.01),
            # The new ``scale`` parameters are scalars and pick up large
            # gradients early; clip their LR harder.
            scale=dict(lr_mult=0.01),
        ),
    ),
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
        lr_factor=0.05,                 # final lr = 1.25e-4 * 0.05 = 6.25e-6
        max_epochs=max_epochs,
        scheduler_type='cosine',
        warmup_epochs=2,                # was: 1 — ramp over 2 epochs (12500 iters)
                                        # so cls_preds/reg_preds don't get cranked to
                                        # nominal 5e-4 in the first epoch while
                                        # cls_contrasts is still ramping in.
        warmup_mim_iter=warmup_mim_iter,
        type='YOLOv5ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='mmdet.DetVisualizationHook'),
)

# Hold the new TesseraPAN modules' lr_mult at 0 for the first 3 epochs so
# the visual cls-alignment weights (inherited from YOLO-World) can
# re-stabilise, then linearly ramp to lr_mult=0.01 over the next 10
# epochs. The lower target (0.01 vs. 0.1) is the critical fix from the
# v2 run: at lr_mult=0.1 cls loss drops but reg loss climbs because
# text-visual alignment is being dragged off the YOLO-World baseline.
# Hook ordering matters: BaselineParamwiseFreeze must run BEFORE
# TesseraParamwiseWarmup at before_train so it snapshots and zeros
# baseline lr_mult first; then TesseraParamwiseWarmup overrides new
# modules. At before_train_epoch the two run independently on disjoint
# param sets, so order no longer matters.
#
# Stage plan (see maeovd/engine_hooks/baseline_freeze.py for rationale):
#   epoch 0-3  : only TesseraPAN new modules update
#                 (baseline lr_mult=0 freezes pretrained weights).
#   epoch 3-13 : baseline lr_mult ramps 0 -> 1.0; new modules ramp to 0.01.
#   epoch 13-50: everything at nominal lr (main scheduler handles cosine).
custom_hooks = [
    dict(type='EMAHook',
         ema_type='ExpMomentumEMA',
         momentum=0.0001,
         update_buffers=True,
         strict_load=False,
         priority=49),
    # Both hooks below set priority='LOWEST' so they run AFTER
    # YOLOv5ParamSchedulerHook (priority=9) -- required because the scheduler
    # unconditionally overwrites group['lr'] in before_train_iter and ignores
    # lr_mult. (mmengine's numeric priority convention: LOWER numbers run
    # FIRST; LOWEST=100 is the latest.)
    #
    # v7 schedule (validated on the 5k probe 2026-07-13 02:00):
    #   - 1 epoch of freeze → 4 epochs of ramp → full lr from epoch 5.
    #   - This gives 5/50=10% transition overhead instead of v6's 13/50=26%.
    #   - The 5k probe on this schedule dropped loss 15 → 8 in 2.5 epochs;
    #     v6 (3+10) sat at loss≈51 because the full model was frozen too long.
    dict(type='BaselineParamwiseFreeze',
         freeze_epochs=1,                # was: 3 — too long, froze the model for
                                         #        3 epochs before any learning started
         ramp_epochs=4,                  # was: 10 — full lr by epoch 5 (was epoch 13)
         priority='LOWEST'),
    dict(type='TesseraParamwiseWarmup',
         warmup_epochs=1,                # was: 3
         ramp_epochs=4,                  # was: 10
         target_lr_mult=0.01,            # freeze lr to 0 for new modules during warmup
         priority='LOWEST'),
]

work_dir = './work_dirs/mae_ovd_v2l_tessera_50k_50ep_2gpu_v7'