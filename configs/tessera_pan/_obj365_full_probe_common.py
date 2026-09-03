"""Pre-registered paired 4k-iteration full-model Objects365 probe.

This is a directional probe, not the final fixed-budget experiment. Both
arms start from the same official YOLO-World v2-L 1280 checkpoint, train all
non-frozen inherited detector parameters on the complete local Objects365 v1
training set, and use the same sample order, augmentation pipeline, optimizer,
iteration budget, and evaluation split. The Tessera arm changes only the neck
and assigns its 115 new parameter tensors a 0.01 learning-rate multiplier.

The untouched ``audit2`` split may be evaluated once, after both iter-4000
checkpoints exist. Passing requires Tessera to be no lower than RepVL on all
six evaluator-reported COCO bbox metrics. Passing remains directional evidence
only; it cannot establish the final replacement claim.
"""

import json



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

_base_ = (
    str(WORKSPACE_CODE / 'YOLO-World'/configs/pretrain/'
    'yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_'
    'obj365v1_goldg_train_1280ft_lvis_minival.py')

custom_imports = dict(
    imports=['yolo_world'],
    allow_failed_imports=False)

repo_root = str(WORKSPACE_CODE / 'MAE-OVD''
yolow_root = str(WORKSPACE_CODE / 'YOLO-World''
obj365_train_root = 'workspace/data/Train_dataset/Objects365/train'
obj365_val_root = 'workspace/data/Train_dataset/Objects365/val'
checkpoint = (
    f'{yolow_root}/weights/'
    'yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth')
class_text_path = f'{yolow_root}/data/texts/obj365v1_class_texts.json'
text_model_name = f'{repo_root}/third_party/openai/clip-vit-base-patch32'
audit2_ann = (
    f'{repo_root}/data/tessera_pan_smoke_v1val/audit2_annotations.json')

with open(class_text_path, encoding='utf-8') as class_text_file:
    obj365_classes = tuple(
        prompts[0] for prompts in json.load(class_text_file))
del class_text_file
obj365_metainfo = dict(classes=obj365_classes)

img_scale = (1280, 1280)
max_iters = 4000
warmup_iters = 1000
train_batch_size_per_gpu = 1
# Linear scaling from the established v12 full-run setting:
# 5e-4 at effective batch 8 -> 6.25e-5 at effective batch 1.
base_lr = 6.25e-5
tessera_lr_mult = 0.01
weight_decay = 0.025

probe_protocol = dict(
    schema_version=1,
    status='pre_registered_before_training',
    scope='full_model_directional_probe_not_final_replacement_evidence',
    train_dataset='complete_local_objects365_v1_train',
    checkpoint=checkpoint,
    max_iters=max_iters,
    batch_size=train_batch_size_per_gpu,
    seed=3407,
    base_lr=base_lr,
    warmup_iters=warmup_iters,
    tessera_new_parameter_lr_mult=tessera_lr_mult,
    audit_split='audit2',
    audit_reuse_policy='evaluate_each_arm_once_after_both_checkpoints_exist',
    acceptance_rule='candidate_not_below_reference_on_all_six_bbox_metrics')

load_from = checkpoint

model = dict(
    num_train_classes=80,
    num_test_classes=365,
    backbone=dict(
        text_model=dict(
            type='HuggingCLIPLanguageBackbone',
            model_name=text_model_name,
            frozen_modules=['all'])),
    bbox_head=dict(
        head_module=dict(num_classes=80)),
    test_cfg=dict(
        multi_label=True,
        nms_pre=30000,
        max_per_img=300,
        score_thr=0.001,
        nms=dict(type='nms', iou_threshold=0.7)))

# Preserve the official 1280 stage-1 Mosaic/RandomAffine training flow. A
# 4000-iteration probe never reaches the official close-Mosaic epoch switch.
train_pipeline = _base_.train_pipeline

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='YOLOv5KeepRatioResize', scale=img_scale),
    dict(
        type='LetterResize',
        scale=img_scale,
        allow_scale_up=False,
        pad_val=dict(img=114.0)),
    dict(type='LoadAnnotations', with_bbox=True, _scope_='mmdet'),
    dict(type='LoadText'),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'texts')),
]

train_dataloader = dict(
    _delete_=True,
    batch_size=train_batch_size_per_gpu,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    collate_fn=dict(type='yolow_collate'),
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='MultiModalDataset',
        class_text_path=class_text_path,
        dataset=dict(
            type='YOLOv5Objects365V1Dataset',
            data_root=obj365_train_root,
            ann_file='butian_obj_train_v1only_clean.json',
            data_prefix=dict(img=''),
            metainfo=obj365_metainfo,
            filter_cfg=dict(filter_empty_gt=False, min_size=16)),
        pipeline=train_pipeline))

audit2_dataset = dict(
    type='MultiModalDataset',
    class_text_path=class_text_path,
    dataset=dict(
        type='YOLOv5Objects365V1Dataset',
        data_root=obj365_val_root,
        ann_file=audit2_ann,
        data_prefix=dict(img=''),
        metainfo=obj365_metainfo,
        test_mode=True,
        batch_shapes_cfg=None),
    pipeline=test_pipeline)

test_dataloader = dict(
    _delete_=True,
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=audit2_dataset)
test_evaluator = dict(
    _delete_=True,
    type='mmdet.CocoMetric',
    ann_file=audit2_ann,
    metric='bbox',
    format_only=False,
    classwise=False)
test_cfg = dict(_delete_=True, type='TestLoop')

val_dataloader = None
val_evaluator = None
val_cfg = None

train_cfg = dict(
    _delete_=True,
    type='IterBasedTrainLoop',
    max_iters=max_iters,
    val_interval=max_iters + 1)

# The standard MMEngine scheduler preserves each parameter group's own base
# LR. This avoids YOLOv5's epoch-derived warmup on a 600k-image dataloader and
# keeps Tessera's 0.01 multiplier exact throughout the iteration-based probe.
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.1,
        by_epoch=False,
        begin=0,
        end=warmup_iters),
]

optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    clip_grad=dict(max_norm=10.0),
    constructor='YOLOWv5OptimizerConstructor',
    optimizer=dict(
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu),
    paramwise_cfg=dict(
        base_total_batch_size=64,
        bias_decay_mult=0.0,
        norm_decay_mult=0.0,
        custom_keys=dict(
            logit_scale=dict(decay_mult=0.0))))

default_hooks = dict(
    checkpoint=dict(
        _delete_=True,
        type='CheckpointHook',
        by_epoch=False,
        interval=max_iters,
        max_keep_ckpts=1,
        save_last=True),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(_delete_=True, type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='mmdet.DetVisualizationHook'))

# No EMA or epoch-based pipeline switch: the probe evaluates the actual
# iter-4000 weights and remains entirely within the official stage-1 flow.
custom_hooks = []
randomness = dict(seed=3407, deterministic=False)
env_cfg = dict(cudnn_benchmark=False)
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=False)
auto_scale_lr = dict(enable=False, base_batch_size=64)
default_scope = 'mmyolo'
launcher = 'none'
resume = False
