"""Evaluate a high-resolution WebUAV Tessera-PAN checkpoint."""

_base_ = './tessera_pan_webuav_detection_high_entity_test_v3.py'

img_scale = (2048, 2048)
num_train_classes = 18
num_test_classes = 12

model = dict(
    num_train_classes=num_train_classes,
    num_test_classes=num_test_classes,
    bbox_head=dict(head_module=dict(num_classes=num_train_classes)),
    train_cfg=dict(assigner=dict(num_classes=num_train_classes)),
    test_cfg=dict(score_thr=1e-6))

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='YOLOv5KeepRatioResize', scale=img_scale),
    dict(
        type='LetterResize',
        scale=img_scale,
        allow_scale_up=True,
        pad_val=dict(img=114.0)),
    dict(type='LoadAnnotations', with_bbox=True, _scope_='mmdet'),
    dict(type='LoadText'),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'flip', 'flip_direction',
                   'texts')),
]

test_dataloader = dict(
    batch_size=1,
    dataset=dict(pipeline=test_pipeline))
test_evaluator = dict(metric='bbox')
work_dir = './work_dirs/uav_ovd/webuav_large_scale_tessera_pan_lvis_v4'

evaluation_protocol = dict(
    adaptation='high-resolution canonical-prompt v4 checkpoint evaluation',
    online_training_classes=num_train_classes,
    test_classes=num_test_classes,
    input_resolution=img_scale,
)
