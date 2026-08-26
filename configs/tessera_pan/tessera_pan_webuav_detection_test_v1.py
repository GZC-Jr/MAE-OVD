"""Evaluate a WebUAV pilot-finetuned TesseraPAN checkpoint on WebUAV Test.

The test vocabulary is intentionally loaded from the separately materialised
Test split.  This permits open-vocabulary evaluation of ``motorcycle``, which
is absent from the available pilot training subset, without leaking Test
frames into fine-tuning.
"""

import json


_base_ = './tessera_pan_webuav_detection_train_v1.py'

data_root = '/mnt/sdd/DuskDataSet/UAVText-PTT/webuav_detection_test_v1'
test_ann = f'{data_root}/coco/instances_test.json'
test_class_text_path = f'{data_root}/vocab/webuav_class_texts.json'

with open(test_class_text_path, encoding='utf-8') as class_text_file:
    test_class_texts = json.load(class_text_file)
del class_text_file
test_classes = tuple(prompts[0] for prompts in test_class_texts)
num_test_classes = len(test_classes)
assert num_test_classes == 12
test_metainfo = dict(classes=test_classes)

model = dict(num_test_classes=num_test_classes)

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='YOLOv5KeepRatioResize', scale=(1280, 1280)),
    dict(
        type='LetterResize',
        scale=(1280, 1280),
        allow_scale_up=False,
        pad_val=dict(img=114.0)),
    dict(type='LoadAnnotations', with_bbox=True, _scope_='mmdet'),
    dict(type='LoadText'),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'texts')),
]

test_dataset = dict(
    type='MultiModalDataset',
    class_text_path=test_class_text_path,
    dataset=dict(
        type='YOLOv5CocoDataset',
        data_root=data_root,
        ann_file=test_ann,
        data_prefix=dict(img=''),
        metainfo=test_metainfo,
        test_mode=True,
        batch_shapes_cfg=None),
    pipeline=test_pipeline)

val_dataloader = dict(
    _delete_=True,
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=test_dataset)
test_dataloader = val_dataloader
val_evaluator = dict(
    _delete_=True,
    type='mmdet.CocoMetric',
    ann_file=test_ann,
    metric='bbox')
test_evaluator = val_evaluator
val_cfg = None
test_cfg = dict(_delete_=True, type='TestLoop')

evaluation_protocol = dict(
    dataset='WebUAV-3M standard Test detector conversion v1',
    test_sequences=144,
    test_images=718,
    test_prompt='Test class names and aliases only',
    test_contains_unseen_class='motorcycle',
    native_tracking_text_used_as_model_input=False,
)
work_dir = './work_dirs/tessera_pan_webuav_detection_test_v1'
