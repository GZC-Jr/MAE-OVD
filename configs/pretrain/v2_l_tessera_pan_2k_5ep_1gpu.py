# MAE-OVD — v2-l, TesseraPAN, **1 GPU**, 2k obj365 subset, 5-epoch convergence probe.
# ────────────────────────────────────────────────────────────────────────────
# Purpose: convergence probe to verify the post-hotfix LR / scheduler / clip
# settings actually drive the loss downward on real data before committing
# to a multi-day run on 50k / LVIS.
#
# Diffs vs v2_l_tessera_pan_50k_50ep_2gpu.py (the main recipe):
#   - dataset: obj365_2k_subset (2 000 images, 31 379 annotations, 365 cats)
#     instead of 50k. Each epoch is ~1 000 iters; a full 5-epoch probe
#     finishes in < 1 hour on a single A100.
#   - max_epochs = 5 (probe length, matches the bitl_pan smoke_subset pattern).
#   - base_lr = 1e-4 (linear-scaled from base batch=8 -> batch=2; further 1.25x
#     reduction per the 50k recipe's per-step correction for the new modules).
#   - close_mosaic_epochs = 1 (mosaic absent here; kept for parity).
#   - custom_hooks drops TesseraParamwiseWarmup: on a 5-epoch run a 3+5 freeze
#     would mean new modules get lr_mult=0 the entire time, exactly the
#     symptom we are diagnosing. Isolating LR / batch / clip is the point.
#   - clip_grad max_norm=10.0 (intentionally loose): the probe's job is to
#     surface whether grad_norm still explodes after our lr/warmup fixes.
#     The main 50k recipe uses max_norm=1.0 for stability.
#
# num_gpus = 1, batch_size_per_gpu = 2 (single A100, free mem ~30 GiB
# at 1280px so 2 is safe; we could go to 4 but want apples-to-apples
# with the original failing run).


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

# ── Schedule: short probe (5 epochs of 2 000 images ≈ 1 000 iters) ─────────
max_epochs = 5
close_mosaic_epochs = 1
save_epoch_intervals = 1

# ── LR / batch: same hotfix as 1gpu_v2 (linear-scaled + 1.25x reduction) ──
train_batch_size_per_gpu = 2
num_gpus = 1
base_lr = 1e-4
weight_decay = 0.025

# ── Data: 2k obj365 subset (matching the smoke subset pattern) ─────────────
obj365_2k_dataset = dict(
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5Objects365V1Dataset',
        data_root=str(WORKSPACE_CODE / 'MAE-OVD'/data/obj365_2k_subset',
        ann_file='annotations.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=False, min_size=16),
    ),
    class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/obj365v1_class_texts.json',
    pipeline=_base_.train_pipeline,
)

train_dataloader = dict(
    batch_size=train_batch_size_per_gpu,
    collate_fn=dict(type='yolow_collate'),
    dataset=dict(
        _delete_=True,
        type='ConcatDataset',
        datasets=[obj365_2k_dataset],
        ignore_keys=['classes', 'palette'],
    ),
    num_workers=4,
    persistent_workers=True,
)

# ── Optimizer: re-declare to (a) drop the 5+5 warmup hooks below and
#    (b) carry over the 1gpu_v2 paramwise_cfg as-is. ─────────────────────────
optim_wrapper = dict(
    type='OptimWrapper',
    _delete_=True,
    optimizer=dict(
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu,
    ),
    clip_grad=dict(max_norm=10.0),
    constructor='YOLOWv5OptimizerConstructor',
    paramwise_cfg=dict(
        bias_decay_mult=0.0,
        norm_decay_mult=0.0,
        custom_keys=dict(
            backbone_text_model=dict(lr_mult=0.01),
            logit_scale=dict(weight_decay=0.0),
            cls_contrasts=dict(lr_mult=0.1),
            txt_in=dict(lr_mult=0.1),
            out_proj=dict(lr_mult=0.1),
            affinity_k=dict(lr_mult=0.1),
            affinity_v=dict(lr_mult=0.1),
            txt_self=dict(lr_mult=0.1),
            fuse_low=dict(lr_mult=0.1),
            fuse_high=dict(lr_mult=0.1),
            txt_blocks=dict(lr_mult=0.1),
            scale=dict(lr_mult=0.01),
        ),
    ),
)

# Disable validation (5 epochs is too short for meaningful val anyway).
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

# ── Hooks: re-declare so the inherited TesseraParamwiseWarmup is DROPPED.
#    On a 5-epoch run the warmup (5 ep freeze + 5 ep ramp) means the new
#    modules get lr_mult=0 the entire time, which is exactly the symptom
#    we are trying to disentangle. Keeping EMA, dropping the warmup. ────────
default_hooks = dict(
    checkpoint=dict(
        interval=save_epoch_intervals,
        max_keep_ckpts=2,
        save_best='auto',
        type='CheckpointHook'),
    logger=dict(interval=20, type='LoggerHook'),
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
]

work_dir = './work_dirs/mae_ovd_v2l_tessera_2k_5ep_1gpu'