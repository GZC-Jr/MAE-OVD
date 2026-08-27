"""Diagnostic WebUAV baseline with class-preserving prompt ensembling."""

_base_ = './tessera_pan_webuav_detection_high_entity_test_v1.py'

custom_imports = dict(
    imports=[
        'yolo_world',
        'maeovd.models.necks.tessera_pan',
        'maeovd.models.detectors.prompt_ensemble_yolo_world',
        'maeovd.datasets.transforms.prompt_ensemble',
        'maeovd.engine_hooks.freeze_batch_norm',
        'maeovd.engine_hooks.tessera_trainability',
    ],
    allow_failed_imports=False)

model = dict(type='PromptEnsembleYOLOWorldDetector')

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='YOLOv5KeepRatioResize', scale=(1280, 1280)),
    dict(
        type='LetterResize',
        scale=(1280, 1280),
        allow_scale_up=True,
        pad_val=dict(img=114.0)),
    dict(type='LoadAnnotations', with_bbox=True, _scope_='mmdet'),
    dict(type='LoadTextEnsemble'),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'texts')),
]

test_dataloader = dict(dataset=dict(pipeline=test_pipeline))

evaluation_protocol = dict(
    prompt_calibration='frozen CLIP mean of class-preserving WebUAV aliases',
    prompt_calibration_uses_test_labels=False)

work_dir = './work_dirs/uav_ovd/webuav_prompt_ensemble_diagnostic_v1'
