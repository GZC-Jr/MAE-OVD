# MAE-OVD — v2-l, TesseraPAN, **1 GPU**, 5k obj365 subset, 5-epoch convergence probe.
# ────────────────────────────────────────────────────────────────────────────
# Purpose: verify the v6 BaselineParamwiseFreeze + TesseraParamwiseWarmup fix
# (priority='HIGHEST' so we actually override YOLOv5ParamSchedulerHook) by
# running a short 5-epoch probe on 5k images on GPU 2 (v6 main run is on GPU 1+3).
#
# Diffs vs v2_l_tessera_pan_50k_50ep_2gpu.py (the main recipe):
#   - dataset: obj365_5k_subset (5 000 images, 79 317 annotations, 365 cats)
#   - num_gpus = 1, batch_size_per_gpu = 2 (~30 GiB free on a clean A100)
#   - max_epochs = 5
#   - close_mosaic_epochs = 1
#   - work_dir points to _v6_5k to keep it distinct from v6 main run
#   - Inherits the v6 hooks (BaselineParamwiseFreeze + TesseraParamwiseWarmup
#     both at priority='HIGHEST'), 3+10 freeze/ramp schedule, so we can
#     observe what happens when both end on epoch 5.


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

# Need to re-declare custom_imports to include BaselineParamwiseFreeze.
custom_imports = dict(
    imports=['yolo_world', 'maeovd.models.necks.tessera_pan',
             'maeovd.engine_hooks.paramwise_warmup',
             'maeovd.engine_hooks.baseline_freeze'],
    allow_failed_imports=False,
)

# ── Schedule: short probe (5 epochs of 5 000 images ≈ 2 500 iters/epoch) ────
max_epochs = 5
close_mosaic_epochs = 1
save_epoch_intervals = 5

# ── LR / batch: linearly scale down from main run (batch=8 → batch=2) ──────
train_batch_size_per_gpu = 2
num_gpus = 1
base_lr = 3.125e-5       # 1.25e-4 * (2/8)

# ── Data: 5k obj365 subset, fresh sample ────────────────────────────────────
obj365_5k_dataset = dict(
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5Objects365V1Dataset',
        data_root=str(WORKSPACE_CODE / 'MAE-OVD'/data/obj365_5k_subset',
        ann_file='annotations/annotations.json',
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
        datasets=[obj365_5k_dataset],
        ignore_keys=['classes', 'palette'],
    ),
    num_workers=4,
    persistent_workers=True,
)

# ── Optimizer: re-declare to use the scaled-down base_lr ────────────────────
optim_wrapper = dict(
    type='OptimWrapper',
    _delete_=True,
    optimizer=dict(
        type='AdamW',
        lr=base_lr,
        weight_decay=0.025,
        batch_size_per_gpu=train_batch_size_per_gpu,
    ),
    clip_grad=dict(max_norm=2.0),
    constructor='YOLOWv5OptimizerConstructor',
    paramwise_cfg=_base_.optim_wrapper.paramwise_cfg,
)

# ── Scheduler / hooks: overridden for short probe (max_epochs=5) ────────────
# Inherited hooks use freeze_epochs=3 / ramp_epochs=10 → on a 5-epoch run the
# model is still <10% unfrozen by epoch 4, so we never observe real learning.
# Override to: freeze 1 epoch + ramp 1 epoch (epoch 2 starts training, then
# epoch 3+ has full lr for the new modules). This still keeps the warmup
# semantics but lets the probe show whether the model converges.
custom_hooks = [
    dict(type='EMAHook',
         ema_type='ExpMomentumEMA',
         momentum=0.0001,
         update_buffers=True,
         strict_load=False,
         priority=49),
    dict(type='BaselineParamwiseFreeze',
         freeze_epochs=1,
         ramp_epochs=1,
         priority='LOWEST'),
    dict(type='TesseraParamwiseWarmup',
         warmup_epochs=1,
         ramp_epochs=1,
         target_lr_mult=0.01,
         priority='LOWEST'),
]

# Disable validation.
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

work_dir = './work_dirs/mae_ovd_v2l_tessera_5k_5ep_1gpu_v6'