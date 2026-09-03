"""Shared frozen LVIS setup for the final Tessera replacement study.

This is the LVIS counterpart of ``_obj365_replacement_frozen_common.py``.
Both arms begin from the same official YOLO-World v2-L checkpoint and use
the complete LVIS v1 training split, the same 10k iteration budget, sample
seed, optimizer, prompt vocabulary, and held-out LVIS minival evaluator.
Inherited detector weights and BatchNorm running statistics remain frozen;
only the shared classifier contrast path is trainable in both arms. The
Tessera arm additionally trains its architecture-owned tensors. This draft is
made immutable only by ``pre_register_tessera_replacement.py`` before launch.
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
yolow_root = str(WORKSPACE_CODE / 'YOLO-World''
lvis_root = 'workspace/data/Train_dataset/LVIS'
lvis_train_ann = f'{lvis_root}/annotations/lvis_v1_train.json'
lvis_minival_ann = f'{lvis_root}/lvis_v1_minival_inserted_image_name.json'
lvis_class_text_path = f'{yolow_root}/data/texts/lvis_v1_class_texts.json'

max_iters = 10000
warmup_iters = 1000
base_lr = 1e-4
shared_classifier_lr_mult = 0.1
tessera_lr_mult = 0.01
num_train_classes = 80
num_test_classes = 1203

replacement_protocol = dict(
    schema_version=2,
    status='draft_not_preregistered',
    domain='lvis',
    scope='frozen_detector_fixed_budget_multi_seed_replacement_protocol',
    train_dataset='complete_local_lvis_v1_train',
    train_annotation=lvis_train_ann,
    trainable_shared_path='bbox_head.head_module.cls_contrasts',
    inherited_detector='optimizer_lr_zero_and_batch_norm_stats_frozen',
    max_iters=max_iters,
    warmup_iters=warmup_iters,
    batch_size=_base_.train_batch_size_per_gpu,
    base_lr=base_lr,
    shared_classifier_lr_mult=shared_classifier_lr_mult,
    tessera_new_parameter_lr_mult=tessera_lr_mult,
    metric_profile='lvis',
    final_audit_split='lvis_v1_minival')

load_from = _base_.checkpoint

model = dict(
    num_train_classes=num_train_classes,
    num_test_classes=num_test_classes,
    bbox_head=dict(head_module=dict(num_classes=num_train_classes)),
    train_cfg=dict(assigner=dict(num_classes=num_train_classes)))

# The inherited official 1280 pipeline samples an 80-prompt vocabulary from
# the dataset's full class-text table. Replacing only the dataset keeps every
# augmentation and optimizer condition paired with the RepVL control.
lvis_train_dataset = dict(
    type='MultiModalDataset',
    class_text_path=lvis_class_text_path,
    dataset=dict(
        type='YOLOv5LVISV1Dataset',
        data_root=lvis_root,
        ann_file=lvis_train_ann,
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=True, min_size=32)),
    pipeline=_base_.train_pipeline)

train_dataloader = dict(
    _delete_=True,
    batch_size=_base_.train_batch_size_per_gpu,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    collate_fn=dict(type='yolow_collate'),
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=lvis_train_dataset)

lvis_minival_dataset = dict(
    type='MultiModalDataset',
    class_text_path=lvis_class_text_path,
    dataset=dict(
        type='YOLOv5LVISV1Dataset',
        data_root=lvis_root,
        ann_file=lvis_minival_ann,
        data_prefix=dict(img=''),
        test_mode=True,
        batch_shapes_cfg=None),
    pipeline=_base_.test_pipeline)

test_dataloader = dict(
    _delete_=True,
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=lvis_minival_dataset)
test_evaluator = dict(
    _delete_=True,
    type='mmdet.LVISMetric',
    ann_file=lvis_minival_ann,
    metric='bbox')
test_cfg = dict(_delete_=True, type='TestLoop')

val_dataloader = None
val_evaluator = None
val_cfg = None

train_cfg = dict(
    max_iters=max_iters,
    val_interval=max_iters + 1)
default_hooks = dict(
    checkpoint=dict(
        interval=max_iters,
        max_keep_ckpts=1,
        save_last=True))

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
