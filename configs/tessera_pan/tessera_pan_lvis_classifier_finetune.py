"""Low-resource LVIS continuation that calibrates only the shared classifier.

The released Tessera checkpoint already contains the calibrated neck update.
This arm keeps that neck and every inherited detector tensor fixed, then adapts
the shared ``cls_contrasts`` path on LVIS v1 train.  The 512-image smoke subset
is evaluation-only and remains disjoint from the training annotation file.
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

_base_ = './tessera_pan_lvis_replacement_frozen_10k.py'

repo_root = str(WORKSPACE_CODE / 'MAE-OVD''
locked_checkpoint = (
    f'{repo_root}/work_dirs/tessera_pan_finetune_recovery/release/'
    'tessera_pan_obj365_new_params_iter100_residual0p25.pth')
lvis_subset_ann = (
    f'{repo_root}/data/tessera_pan_lvis_finetune/'
    'lvis_minival_512_seed3407.json')

load_from = locked_checkpoint
max_iters = 500
warmup_iters = 100

# Replace the Tessera arm's parameter map so only the shared classifier gets a
# non-zero learning rate.  Keeping the inherited constructor and optimizer
# settings makes this directly comparable with the earlier continuation run.
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    constructor='YOLOWv5OptimizerConstructor',
    clip_grad=dict(max_norm=10.0),
    optimizer=dict(
        type='AdamW',
        lr=1e-4,
        weight_decay=0.025,
        batch_size_per_gpu=1),
    paramwise_cfg=dict(
        base_total_batch_size=64,
        bias_decay_mult=0.0,
        norm_decay_mult=0.0,
        custom_keys=dict(
            backbone=dict(lr_mult=0.0),
            neck=dict(lr_mult=0.0),
            bbox_head=dict(lr_mult=0.0),
            logit_scale=dict(lr_mult=0.0, decay_mult=0.0),
            cls_contrasts=dict(lr_mult=0.1, decay_mult=0.0))))

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.1,
        by_epoch=False,
        begin=0,
        end=warmup_iters),
]

train_cfg = dict(max_iters=max_iters, val_interval=max_iters + 1)
val_dataloader = None
val_evaluator = None
val_cfg = None
test_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(dataset=dict(ann_file=lvis_subset_ann)))
test_evaluator = dict(ann_file=lvis_subset_ann)

# The Tessera-specific trainability hook is intentionally absent: this arm is
# a classifier-only control and must prove Tessera tensors remain unchanged.
# BatchNorm statistics are still audited by the inherited freeze hook.
custom_hooks = [
    dict(
        type='FreezeBatchNormStatsHook',
        output_file='batch_norm_freeze.json',
        fail_on_changed=True),
]

default_hooks = dict(
    checkpoint=dict(
        interval=max_iters,
        max_keep_ckpts=1,
        save_last=True))

randomness = dict(seed=3407, deterministic=False)
work_dir = './work_dirs/tessera_pan_lvis_classifier_finetune'

experiment_protocol = dict(
    schema_version=1,
    objective='continue_locked_tessera_weight_on_lvis_classifier_only',
    initialization=locked_checkpoint,
    train_dataset='LVIS v1 train',
    heldout_evaluation=lvis_subset_ann,
    train_batch_size=1,
    train_iterations=max_iters,
    warmup_iterations=warmup_iters,
    effective_classifier_lr=1e-5,
    trainable='shared cls_contrasts only',
    frozen='detector, Tessera-owned tensors, and BatchNorm running statistics',
    seed=3407,
    input_resolution=1280)
