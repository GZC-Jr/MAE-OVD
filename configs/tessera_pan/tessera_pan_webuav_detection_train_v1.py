"""Fine-tune the locked Tessera-PAN detector on WebUAV-3M Train.

The dataset contains five valid temporal-quantile frames per tracking
sequence at most. Native tracking descriptions are retained for audit only;
the detector receives the compact class-name prompt groups from
``class_text_path``.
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

_base_ = './tessera_pan_obj365_smoke.py'

repo_root = str(WORKSPACE_CODE / 'MAE-OVD''
locked_checkpoint = (
    f'{repo_root}/work_dirs/tessera_pan_lvis_small_finetune_v2/'
    'iter_500.pth')
locked_checkpoint_sha256 = (
    '8aa5771cfc0305e26c7dc73202d599be048eb4a2335d6be9bb365d114615f6d5')
load_from = locked_checkpoint
checkpoint = locked_checkpoint
data_root = str(GZC_ROOT / 'workspace/data/UAVText-PTT/canonical/webuav_train_detection_v1')
train_ann = f'{data_root}/coco/instances_train.json'
class_text_path = f'{data_root}/vocab/webuav_class_texts.json'

with open(class_text_path, encoding='utf-8') as class_text_file:
    class_texts = json.load(class_text_file)
del class_text_file
classes = tuple(prompts[0] for prompts in class_texts)
num_dataset_classes = len(classes)
assert num_dataset_classes == 18
metainfo = dict(classes=classes)

num_train_classes = 80
img_scale = (1280, 1280)
max_iters = 7500
warmup_iters = 500
train_batch_size_per_gpu = 4
base_lr = 2.5e-4

model = dict(
    num_train_classes=num_train_classes,
    num_test_classes=num_dataset_classes,
    neck=dict(
        vlg_residual_mode='attention_gated',
        vlg_residual_gain=0.1),
    bbox_head=dict(head_module=dict(num_classes=num_train_classes)),
    test_cfg=dict(score_thr=1e-6),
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
    dataset='WebUAV-3M sparse archive Train detector conversion v1',
    train_sequences=3466,
    train_images=17330,
    max_valid_frames_per_sequence=5,
    target_prompt='compact class names and aliases only',
    native_tracking_text_used_as_model_input=False,
    excluded_low_confidence_sequences=54,
    initialization=locked_checkpoint,
    initialization_sha256=locked_checkpoint_sha256,
    architecture='TesseraPAN attention_gated residual_gain=0.1',
    trainable='shared classifier plus TesseraPAN-owned paths',
    seed=3407,
)
work_dir = './work_dirs/uav_ovd/webuav_tessera_pan'
