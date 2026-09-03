"""Full detector adaptation of the locked Tessera-PAN on Anti-UAV.

The original ``tessera_pan_anti_uav_detection_v1.py`` is retained as the
small, frozen-adapter protocol used by the earlier evidence runs.  This
configuration is the production fine-tuning entry point: it explicitly
replaces the inherited smoke optimizer so the image backbone, Tessera neck,
and detection head receive non-zero learning rates.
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

_base_ = './tessera_pan_anti_uav_detection_v1.py'

repo_root = str(WORKSPACE_CODE / 'MAE-OVD''
locked_checkpoint = (
    f'{repo_root}/work_dirs/tessera_pan_lvis_small_finetune_v2/'
    'iter_500.pth')
locked_checkpoint_sha256 = (
    '8aa5771cfc0305e26c7dc73202d599be048eb4a2335d6be9bb365d114615f6d5')
img_scale = (1280, 1280)
num_dataset_classes = 5
num_train_classes = 80
train_batch_size_per_gpu = 4

base_lr = 1.0e-4
weight_decay = 0.05
tessera_lr_mult = 0.5
backbone_lr_mult = 0.1
neck_lr_mult = 0.1
bbox_head_lr_mult = 1.0
cls_contrasts_lr_mult = 0.1

# The inherited smoke config keeps the official 80-way head and samples the
# five dataset classes into it.  Keep that contract while matching the UAV
# stage-B augmentation family and preserving small targets.
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='YOLOv5KeepRatioResize', scale=img_scale),
    dict(
        type='LetterResize',
        scale=img_scale,
        allow_scale_up=True,
        pad_val=dict(img=114.0)),
    dict(
        type='YOLOv5RandomAffine',
        max_rotate_degree=0.0,
        max_translate_ratio=0.1,
        scaling_ratio_range=(0.8, 1.2),
        max_shear_degree=0.0,
        max_aspect_ratio=100.0,
        border_val=(114, 114, 114),
        min_bbox_size=2,
        min_area_ratio=0.01,
        use_mask_refine=False),
    dict(type='YOLOv5HSVRandomAug'),
    dict(type='mmdet.RandomFlip', prob=0.5),
    dict(
        type='RandomLoadText',
        num_neg_samples=(num_dataset_classes, num_dataset_classes),
        max_num_samples=num_train_classes,
        padding_to_max=True,
        padding_value=''),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'flip', 'flip_direction',
                   'texts')),
]

# ``train_pipeline`` is evaluated while the parent config is executed, so
# update the nested dataset explicitly instead of only replacing the global
# variable above.
train_dataloader = dict(dataset=dict(pipeline=train_pipeline))

# The v1 adapter uses the Anti-UAV test split as a validation loop.  The
# production launcher evaluates that split only after training, so keep the
# full-adaptation run free of test-set validation and avoid a duplicate pass.
val_dataloader = None
val_evaluator = None
val_cfg = None

model = dict(
    test_cfg=dict(score_thr=1e-6),
    neck=dict(
        vlg_residual_mode='attention_gated',
        vlg_residual_gain=0.1))

# This is deliberately a complete replacement.  A shallow ``optimizer.lr``
# override would retain the smoke protocol's hidden backbone/neck/head
# ``lr_mult=0`` entries and would make this look like full fine-tuning while
# updating only classifier/Tessera parameters.
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    constructor='YOLOWv5OptimizerConstructor',
    clip_grad=dict(max_norm=10.0),
    optimizer=dict(
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu),
    paramwise_cfg=dict(
        base_total_batch_size=64,
        bias_decay_mult=0.0,
        norm_decay_mult=0.0,
        custom_keys={
            # Keep CLIP frozen as required by the Tessera-PAN weight contract.
            'backbone.text_model': dict(lr_mult=0.0, decay_mult=0.0),
            'backbone.image_model': dict(lr_mult=backbone_lr_mult),
            'neck': dict(lr_mult=neck_lr_mult),
            'bbox_head': dict(lr_mult=bbox_head_lr_mult),
            'cls_contrasts': dict(
                lr_mult=cls_contrasts_lr_mult, decay_mult=0.0),
            'toa_sag': dict(lr_mult=tessera_lr_mult, decay_mult=0.0),
            'cmb_reduce': dict(lr_mult=tessera_lr_mult),
            'tessera_text_anchor': dict(lr_mult=tessera_lr_mult),
            'txt_in': dict(lr_mult=tessera_lr_mult),
            'txt_blocks': dict(lr_mult=tessera_lr_mult),
            'out_proj': dict(lr_mult=tessera_lr_mult),
            'logit_scale': dict(decay_mult=0.0)}))

# The Objects365 smoke parent disables this default hook because its frozen
# probe does not use a schedule.  Re-enable it here so the declared warmup
# actually ramps every non-zero parameter group to its configured LR.
default_hooks = dict(
    param_scheduler=dict(_delete_=True, type='ParamSchedulerHook'))

experiment_protocol = dict(
    adaptation='full detector adaptation v2',
    initialization=locked_checkpoint,
    initialization_sha256=locked_checkpoint_sha256,
    architecture='TesseraPAN attention_gated residual_gain=0.1',
    optimizer=(
        'AdamW lr=1e-4; image_backbone=0.1x; inherited_neck=0.1x; '
        'tessera_paths=0.5x; bbox_head=1.0x; cls_contrasts=0.1x; '
        'CLIP frozen'),
    augmentation='1280 keep-ratio + bounded RandomAffine + HSV + flip',
    trainable='image backbone, inherited neck, Tessera paths, bbox head, classifier',
    seed=3407,
)
work_dir = './work_dirs/uav_ovd/anti_uav_tessera_pan_full_adapt_v2'
