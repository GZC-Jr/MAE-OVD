"""Paired 100-iteration Objects365 protocol for RepVL/TesseraPAN.

This is a functional smoke comparison, not a paper-scale benchmark. Both
variants use the same official YOLO-World v2-L checkpoint, 100-image
adaptation split, 606-image held-out split, prompt vocabulary, seed,
optimiser, and budget. Both splits are deterministically sampled from the
label-aligned Objects365 v1 validation annotation prepared by
``tools/prepare_tessera_pan_smoke_data.py``.
Checkpoint-inherited detector weights are frozen; ``cls_contrasts`` remains
trainable in both variants. TesseraPAN additionally trains only its new paths.

Training uses FP32. Dynamic AMP loss scaling overflowed on the first residual
activation steps in the local PyTorch 2.1 stack, while FP32 produced finite
losses/gradients and updated all four modules at about 2.1 GiB peak memory.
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
    imports=[
        'yolo_world',
        'maeovd.engine_hooks.freeze_batch_norm',
    ],
    allow_failed_imports=False)

repo_root = str(WORKSPACE_CODE / 'MAE-OVD''
yolow_root = str(WORKSPACE_CODE / 'YOLO-World''
checkpoint = (
    f'{yolow_root}/weights/'
    'yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth')
class_text_path = f'{yolow_root}/data/texts/obj365v1_class_texts.json'
text_model_name = f'{repo_root}/third_party/openai/clip-vit-base-patch32'

# The subset annotations use the first prompt spelling (for example,
# ``cabinet``), while MMDetection's built-in Objects365V1 metainfo uses
# compound names (``cabinet/shelf``). Objects365V1Dataset resolves category
# IDs by exact name, so leaving its default metainfo silently drops and
# compresses labels. Keep the inner dataset and prompt vocabulary identical.
with open(class_text_path, encoding='utf-8') as class_text_file:
    obj365_classes = tuple(
        prompts[0] for prompts in json.load(class_text_file))
del class_text_file
obj365_metainfo = dict(classes=obj365_classes)

# Match the official 1280 fine-tuned checkpoint instead of introducing an
# avoidable train/test resolution shift into the architecture comparison.
img_scale = (1280, 1280)
max_iters = 100
base_lr = 1e-4
train_batch_size_per_gpu = 1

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
        score_thr=0.001,
        nms=dict(type='nms', iou_threshold=0.7),
        max_per_img=300))

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='YOLOv5KeepRatioResize', scale=img_scale),
    dict(
        type='LetterResize',
        scale=img_scale,
        allow_scale_up=False,
        pad_val=dict(img=114.0)),
    dict(
        type='RandomLoadText',
        num_neg_samples=(365, 365),
        max_num_samples=80,
        padding_to_max=True,
        padding_value=''),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'texts')),
]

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
    num_workers=0,
    persistent_workers=False,
    collate_fn=dict(type='yolow_collate'),
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='MultiModalDataset',
        class_text_path=class_text_path,
        dataset=dict(
            type='YOLOv5Objects365V1Dataset',
            data_root=(
                'workspace/data/Train_dataset/Objects365/val'),
            ann_file=(
                f'{repo_root}/data/tessera_pan_smoke_v1val/'
                'train_annotations.json'),
            data_prefix=dict(img=''),
            metainfo=obj365_metainfo,
            filter_cfg=dict(filter_empty_gt=False, min_size=16)),
        pipeline=train_pipeline))

heldout_ann = (
    f'{repo_root}/data/tessera_pan_smoke_v1val/heldout_annotations.json')
heldout_dataset = dict(
    type='MultiModalDataset',
    class_text_path=class_text_path,
    dataset=dict(
        type='YOLOv5Objects365V1Dataset',
        data_root='workspace/data/Train_dataset/Objects365/val',
        ann_file=heldout_ann,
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
    dataset=heldout_dataset)
test_evaluator = dict(
    _delete_=True,
    type='mmdet.CocoMetric',
    ann_file=heldout_ann,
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
    val_interval=1000000)

# The longest matching key wins. Shared checkpoint weights have lr=0, while
# cls_contrasts is trainable in both paired variants.
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    constructor='YOLOWv5OptimizerConstructor',
    clip_grad=dict(max_norm=10.0),
    optimizer=dict(
        type='AdamW',
        lr=base_lr,
        weight_decay=0.025,
        batch_size_per_gpu=train_batch_size_per_gpu),
    paramwise_cfg=dict(
        bias_decay_mult=0.0,
        norm_decay_mult=0.0,
        custom_keys=dict(
            backbone=dict(lr_mult=0.0),
            neck=dict(lr_mult=0.0),
            bbox_head=dict(lr_mult=0.0),
            cls_contrasts=dict(lr_mult=0.1, decay_mult=0.0))))

default_hooks = dict(
    checkpoint=dict(
        _delete_=True,
        type='CheckpointHook',
        by_epoch=False,
        interval=max_iters,
        max_keep_ckpts=1,
        save_last=True),
    logger=dict(type='LoggerHook', interval=5),
    param_scheduler=None,
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='mmdet.DetVisualizationHook'))

# ``lr=0`` freezes parameters but not BatchNorm buffers. Keep every inherited
# running statistic at the official checkpoint value in both paired arms.
custom_hooks = [
    dict(
        type='FreezeBatchNormStatsHook',
        output_file='batch_norm_freeze.json',
        fail_on_changed=True),
]
# Adaptive max-pooling (used by TIA) has no deterministic CUDA backward in
# PyTorch 2.1. Keep the seed and fixed sample order, but do not request a
# kernel guarantee that would make the Tessera arm impossible to train.
randomness = dict(seed=3407, deterministic=False)
env_cfg = dict(cudnn_benchmark=False)
log_processor = dict(type='LogProcessor', window_size=10, by_epoch=False)
default_scope = 'mmyolo'
launcher = 'none'
resume = False
