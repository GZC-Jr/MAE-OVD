"""Shared stable fine-tuning setup for the final Tessera replacement study.

The earlier 4k full-model probe updated inherited detector weights and lost
absolute detection quality. This candidate protocol instead preserves the
official detector, freezes BatchNorm statistics, and adapts only the shared
classifier path plus Tessera-owned parameters. It is a draft until the
separate protocol manifest is written before training. The default test split
is reusable development2; audit3 is deliberately absent from this config.
"""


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

_base_ = './_obj365_full_probe_common.py'

repo_root = str(WORKSPACE_CODE / 'MAE-OVD''
development2_ann = (
    f'{repo_root}/data/tessera_pan_replacement_v1val/'
    'development2_annotations.json')

max_iters = 10000
warmup_iters = 1000
base_lr = 1e-4
shared_classifier_lr_mult = 0.1
tessera_lr_mult = 0.01

replacement_protocol = dict(
    schema_version=2,
    status='draft_not_preregistered',
    domain='objects365',
    scope='frozen_detector_fixed_budget_multi_seed_replacement_protocol',
    train_dataset='complete_local_objects365_v1_train',
    trainable_shared_path='bbox_head.head_module.cls_contrasts',
    inherited_detector='optimizer_lr_zero_and_batch_norm_stats_frozen',
    max_iters=max_iters,
    warmup_iters=warmup_iters,
    batch_size=_base_.train_batch_size_per_gpu,
    base_lr=base_lr,
    shared_classifier_lr_mult=shared_classifier_lr_mult,
    tessera_new_parameter_lr_mult=tessera_lr_mult,
    metric_profile='coco',
    development_split='development2',
    final_audit_split='audit3_reserved_outside_this_config')

# Keep development2 as the default test split so that a manual test command
# cannot consume audit3 by inheriting an audit annotation from another config.
test_dataloader = dict(
    dataset=dict(
        dataset=dict(ann_file=development2_ann)))
test_evaluator = dict(ann_file=development2_ann)

train_cfg = dict(
    max_iters=max_iters,
    val_interval=max_iters + 1)
default_hooks = dict(
    checkpoint=dict(
        interval=max_iters,
        max_keep_ckpts=1,
        save_last=True))

# Frozen inherited parameters remain in the optimizer so both architecture
# arms retain the same optimizer construction. AdamW applies no update when
# lr=0; the hook below separately protects running BatchNorm buffers.
optim_wrapper = dict(
    optimizer=dict(lr=base_lr),
    paramwise_cfg=dict(
        custom_keys=dict(
            backbone=dict(lr_mult=0.0),
            neck=dict(lr_mult=0.0),
            bbox_head=dict(lr_mult=0.0),
            logit_scale=dict(lr_mult=0.0, decay_mult=0.0),
            cls_contrasts=dict(
                lr_mult=shared_classifier_lr_mult,
                decay_mult=0.0))))

custom_imports = dict(
    imports=[
        'yolo_world',
        'maeovd.engine_hooks.freeze_batch_norm',
    ],
    allow_failed_imports=False)
custom_hooks = [
    dict(
        type='FreezeBatchNormStatsHook',
        output_file='batch_norm_freeze.json',
        fail_on_changed=True),
]

randomness = dict(seed=3407, deterministic=False)
