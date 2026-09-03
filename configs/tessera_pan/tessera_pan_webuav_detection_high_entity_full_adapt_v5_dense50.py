"""Large-scale dense-frame WebUAV fine-tuning from the locked LVIS model.

The dense conversion contains up to 50 valid temporal samples per sequence.
The held-out Test conversion remains sequence-disjoint and is evaluated with
the v4 high-resolution test contract.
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

_base_ = './tessera_pan_webuav_detection_high_entity_full_adapt_v4.py'

repo_root = str(WORKSPACE_CODE / 'MAE-OVD''
locked_checkpoint = (
    f'{repo_root}/work_dirs/tessera_pan_lvis_small_finetune_v2/'
    'iter_500.pth')
locked_checkpoint_sha256 = (
    '8aa5771cfc0305e26c7dc73202d599be048eb4a2335d6be9bb365d114615f6d5')

data_root = str(
    GZC_ROOT / 'workspace/data/UAVText-PTT/canonical/'
    'webuav_train_detection_high_entity_dense50_v1')
train_ann = f'{data_root}/coco/instances_train.json'
class_text_path = f'{data_root}/vocab/webuav_class_texts.json'

load_from = locked_checkpoint
checkpoint = locked_checkpoint
max_iters = 360000
warmup_iters = 8000
img_scale = (2048, 2048)
# A practical evaluation milestone for this small-object conversion.  It is
# informational only; training always runs to max_iters unless interrupted.
monitor_mAP = 0.20

# Override the nested dataset fields inherited from the v4 pipeline.
# Preserve full-frame samples while frequently enlarging the tiny aerial
# targets before the fixed 2048 resize.  PPYOLOERandomCrop updates boxes and
# labels together, so it can be used before the multimodal text packing step.
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PPYOLOERandomCrop',
        aspect_ratio=[0.75, 1.33],
        thresholds=[0.0, 0.1, 0.3],
        scaling=[0.35, 1.0],
        num_attempts=50,
        allow_no_crop=True,
        cover_all_box=False),
    dict(type='YOLOv5KeepRatioResize', scale=img_scale),
    dict(
        type='LetterResize',
        scale=img_scale,
        allow_scale_up=True,
        pad_val=dict(img=114.0)),
    dict(type='YOLOv5HSVRandomAug'),
    dict(type='mmdet.RandomFlip', prob=0.5),
    dict(type='LoadText'),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'flip', 'flip_direction',
                   'texts')),
]

train_dataloader = dict(
    dataset=dict(
        class_text_path=class_text_path,
        dataset=dict(
            data_root=data_root,
            ann_file=train_ann,
            pipeline=train_pipeline,
        ),
        pipeline=train_pipeline,
    )
)

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.1,
        by_epoch=False,
        begin=0,
        end=warmup_iters),
    dict(
        type='CosineAnnealingLR',
        by_epoch=False,
        begin=warmup_iters,
        end=max_iters,
        T_max=max_iters - warmup_iters,
        eta_min_ratio=0.05),
]

train_cfg = dict(max_iters=max_iters, val_interval=max_iters + 1)
default_hooks = dict(
    checkpoint=dict(
        by_epoch=False,
        interval=10000,
        max_keep_ckpts=8,
        save_last=True),
    param_scheduler=dict(_delete_=True, type='ParamSchedulerHook'))

experiment_protocol = dict(
    adaptation='high-resolution dense-frame canonical-prompt full adaptation v5',
    dataset='WebUAV-3M high-confidence whole-entity dense50 conversion v1',
    initialization=locked_checkpoint,
    initialization_sha256=locked_checkpoint_sha256,
    architecture='TesseraPAN attention_gated residual_gain=0.1',
    vocabulary_classes=18,
    online_training_classes=18,
    input_resolution=(2048, 2048),
    sampling='up to 50 valid temporal quantiles per sequence',
    optimizer='AdamW inherited parameter groups; effective batch 2; cosine decay',
    trainable='image backbone, inherited neck, Tessera paths, bbox head, classifier',
    max_iters=max_iters,
    monitor_mAP=monitor_mAP,
    target_policy='soft milestone; never stop training on the metric',
    seed=3407,
)
work_dir = './work_dirs/uav_ovd/webuav_large_scale_tessera_pan_lvis_v5_dense50'
