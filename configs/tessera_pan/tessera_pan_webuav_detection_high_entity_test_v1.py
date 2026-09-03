"""Evaluate the WebUAV high-confidence whole-entity fine-tuning protocol.

The Test sidecar applies the same label-provenance rule as the recommended
WebUAV training set.  Its vocabulary remains Test-local, preserving the
open-vocabulary ``motorcycle`` check without using Test frames for training.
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

_base_ = './tessera_pan_webuav_detection_high_entity_v1.py'

repo_root = str(WORKSPACE_CODE / 'MAE-OVD''
locked_checkpoint = (
    f'{repo_root}/work_dirs/tessera_pan_lvis_small_finetune_v2/'
    'iter_500.pth')
locked_checkpoint_sha256 = (
    '8aa5771cfc0305e26c7dc73202d599be048eb4a2335d6be9bb365d114615f6d5')
checkpoint = locked_checkpoint

data_root = 'workspace/data/UAVText-PTT/webuav_detection_test_high_entity_v1'
test_ann = f'{data_root}/coco/instances_test.json'
test_class_text_path = f'{data_root}/vocab/webuav_class_texts.json'

with open(test_class_text_path, encoding='utf-8') as class_text_file:
    test_class_texts = json.load(class_text_file)
del class_text_file
test_classes = tuple(prompts[0] for prompts in test_class_texts)
num_test_classes = len(test_classes)
assert num_test_classes == 12
test_metainfo = dict(classes=test_classes)

model = dict(
    num_test_classes=num_test_classes,
    neck=dict(
        vlg_residual_mode='attention_gated',
        vlg_residual_gain=0.1),
    test_cfg=dict(score_thr=1e-6))

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='YOLOv5KeepRatioResize', scale=(1280, 1280)),
    dict(
        type='LetterResize',
        scale=(1280, 1280),
        allow_scale_up=True,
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
# This is an evaluation-only config.  Keep MMEngine's validation triple
# consistently disabled instead of inheriting the test dataloader as `val`.
val_dataloader = None
val_evaluator = None
val_cfg = None
test_cfg = dict(_delete_=True, type='TestLoop')

evaluation_protocol = dict(
    dataset='WebUAV-3M high-confidence whole-entity Test detector conversion v1',
    source_dataset='webuav_detection_test_v1',
    test_sequences=140,
    test_images=698,
    excluded_text_fallback_sequences=4,
    test_prompt='Test class names and aliases only',
    test_contains_unseen_class='motorcycle',
    native_tracking_text_used_as_model_input=False,
    initialization=locked_checkpoint,
    initialization_sha256=locked_checkpoint_sha256,
    architecture='TesseraPAN attention_gated residual_gain=0.1',
)
work_dir = './work_dirs/uav_ovd/webuav_high_entity_tessera_pan_test'
