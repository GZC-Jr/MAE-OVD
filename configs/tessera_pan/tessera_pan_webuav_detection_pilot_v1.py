"""Adapter fine-tuning of TesseraPAN on the available WebUAV pilot subset.

This configuration intentionally has no validation loader.  The 158 local
sequences all originate from the WebUAV training split, so reusing their
sampled frames as a validation set would leak near-duplicate video frames.
"""

import json


_base_ = './tessera_pan_obj365_smoke.py'

data_root = '/mnt/sdd/DuskDataSet/UAVText-PTT/webuav_detection_pilot_v1'
train_ann = f'{data_root}/coco/instances_train.json'
class_text_path = f'{data_root}/vocab/webuav_class_texts.json'

with open(class_text_path, encoding='utf-8') as class_text_file:
    class_texts = json.load(class_text_file)
del class_text_file
classes = tuple(prompts[0] for prompts in class_texts)
num_dataset_classes = len(classes)
assert num_dataset_classes == 13
metainfo = dict(classes=classes)

num_train_classes = 80
img_scale = (1280, 1280)
max_iters = 1000
warmup_iters = 100
train_batch_size_per_gpu = 4
base_lr = 1.25e-4

model = dict(
    num_train_classes=num_train_classes,
    num_test_classes=num_dataset_classes,
    bbox_head=dict(head_module=dict(num_classes=num_train_classes)),
    train_cfg=dict(assigner=dict(num_classes=num_train_classes)),
)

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
        num_neg_samples=(num_dataset_classes, num_dataset_classes),
        max_num_samples=num_train_classes,
        padding_to_max=True,
        padding_value=''),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'texts')),
]

train_dataset = dict(
    type='MultiModalDataset',
    class_text_path=class_text_path,
    dataset=dict(
        type='YOLOv5CocoDataset',
        data_root=data_root,
        ann_file=train_ann,
        data_prefix=dict(img=''),
        metainfo=metainfo,
        filter_cfg=dict(filter_empty_gt=False, min_size=8)),
    pipeline=train_pipeline)

train_dataloader = dict(
    _delete_=True,
    batch_size=train_batch_size_per_gpu,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    collate_fn=dict(type='yolow_collate'),
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=train_dataset)
val_dataloader = None
test_dataloader = None
val_evaluator = None
test_evaluator = None
val_cfg = None
test_cfg = None

train_cfg = dict(max_iters=max_iters, val_interval=max_iters + 1)
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.1,
        by_epoch=False,
        begin=0,
        end=warmup_iters),
]
optim_wrapper = dict(optimizer=dict(lr=base_lr))
default_hooks = dict(
    checkpoint=dict(
        by_epoch=False,
        interval=max_iters,
        max_keep_ckpts=1,
        save_last=True))

experiment_protocol = dict(
    dataset='WebUAV-3M available Train pilot v1',
    train_sequences=158,
    train_images=790,
    target_prompt='class names and aliases only',
    native_tracking_text_used_as_model_input=False,
    validation_policy='disabled until a sequence-disjoint split is materialized',
    trainable='shared classifier plus TesseraPAN-owned paths',
    seed=3407,
)
work_dir = './work_dirs/tessera_pan_webuav_detection_pilot_v1'
