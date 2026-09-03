# MAE-OVD Training Config — v10: v2-l, 1280x1280, **2 GPUs**, TesseraPAN neck.
# ─────────────────────────────────────────────────────────────────────────────
#
# v10 vs. v9/v7 base config:
#   - Same full Obj365 dataset as v9 (~609k images, 365 classes)
#
# CRITICAL FIX (root cause of v7-v9 non-convergence):
#   v7/v9 used warmup_epochs=2 for YOLOv5ParamSchedulerHook.
#   But warmup_epochs SCALES with dataset size:
#     warmup_total_iters = max(round(warmup_epochs * len(train_dataloader)), 1000)
#   - v7: 50k images, warmup=12,500 iters (~2 ep) ✓
#   - v9: 609k images, warmup=304,500 iters (~2 ep) ✗  ← model frozen for 83 hours!
#
#   Fix: Use warmup_iters=1000 (fixed number, NOT scaled by dataset).
#   Warmup=1000 iters = ~1.4% of first epoch, negligible overhead.
#
# FIXED PARAMS:
#   - param_scheduler[0].warmup_epochs=0  → prevents YOLOv5ParamSchedulerHook freeze
#   - TesseraParamwiseWarmup: warmup_iters=1000, ramp_iters=2000 (fixed, not epoch-based)
#   - BaselineParamwiseFreeze: freeze_iters=1000, ramp_iters=5000 (fixed)
#
#   Effective behavior per GPU (bs=4, 2 GPUs, ~68160 iters/epoch):
#     - Epoch 0: Baseline frozen, TesseraPAN frozen → warmup iters
#     - Epoch 0+: Baseline ramps up over 5000 iters
#     - Epoch 0+: TesseraPAN ramps up over 2000 iters to lr_mult=0.01
#     - No long epoch-based warmup that scales with dataset size
#
# Other settings identical to v9.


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

# ── Pipeline: same as v7 ──────────────────────────────────────────────────────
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

# ── Data: FULL Objects365 (~609k images, 365 classes) ──────────────────────
obj365_full_dataset = dict(
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5Objects365V1Dataset',
        data_root='workspace/data/Train_dataset/Objects365/train',
        ann_file='butian_obj_train_v1only_clean.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=False, min_size=16),
    ),
    class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/obj365v1_class_texts.json',
    pipeline=train_pipeline,
)

train_dataloader = dict(
    batch_size=4,
    collate_fn=dict(type='yolow_collate'),
    dataset=dict(
        _delete_=True,
        type='ConcatDataset',
        datasets=[obj365_full_dataset],
        ignore_keys=['classes', 'palette'],
    ),
    num_workers=4,
    persistent_workers=True,
)

# ── FIX 1: Override default_hooks.param_scheduler.warmup_epochs=0 ────────────
# The base config uses default_hooks.param_scheduler (not top-level param_scheduler).
# We must override the nested dict, not a top-level key.
# OLD: warmup_epochs=2 → warmup_total_iters = 304,500 on full Obj365 (WRONG)
# NEW: warmup_epochs=0 → no epoch-based freeze on base LR
default_hooks = dict(
    checkpoint=dict(interval=2, max_keep_ckpts=3, save_best='auto', type='CheckpointHook'),
    logger=dict(interval=50, type='LoggerHook'),
    param_scheduler=dict(
        lr_factor=0.05,
        max_epochs=50,
        scheduler_type='cosine',
        warmup_epochs=0,    # ← FIX: 0 = no warmup freeze on base LR
        warmup_bias_lr=0.1,
        warmup_momentum=0.8,
        warmup_mim_iter=0,  # ← 0 = respect warmup_epochs, no min floor
        type='YOLOv5ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='mmdet.DetVisualizationHook'),
)

# ── FIX 2: Replace TesseraParamwiseWarmup with iters-based version ──────────
# OLD: warmup_epochs=1, ramp_epochs=4
#     → warmup_total_iters = 152,250 on full Obj365 (freeze for 42 hours!)
# NEW: warmup_iters=1000 (fixed, ~0.7% of first epoch)
#     → ramp_iters=2000 (fixed, TesseraPAN reaches lr_mult=0.01 in ~3 minutes)
custom_hooks = [
    dict(type='EMAHook', priority='ABOVE_NORMAL', momentum=1e-4, update_buffers=True, strict_load=False),
    dict(type='BaselineParamwiseFreeze',
         freeze_iters=1000,    # Fixed: freeze baseline params for 1000 iters
         ramp_iters=5000,      # Fixed: ramp over 5000 iters
         priority='LOWEST'),
    dict(type='TesseraParamwiseWarmup',
         warmup_iters=1000,    # Fixed: freeze TesseraPAN for 1000 iters
         ramp_iters=2000,      # Fixed: ramp to lr_mult=0.01 over 2000 iters
         target_lr_mult=0.01,
         priority='LOWEST'),
]

work_dir = './work_dirs/mae_ovd_v2l_tessera_obj365_full_2gpu_v10'
