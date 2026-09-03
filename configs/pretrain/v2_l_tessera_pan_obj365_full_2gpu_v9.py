# MAE-OVD Training Config — v9: v2-l, 1280x1280, **2 GPUs**, TesseraPAN neck.
# ─────────────────────────────────────────────────────────────────────────────
# v9 vs. v7 base config:
#   - Dataset: 50k Obj365 subset  →  full Objects365 (~609k images, 365 classes)
#   - data_root:  MAE-OVD/data/obj365_50k_subset  →  workspace/data/Train_dataset/Objects365/train
#   - ann_file:   annotations/annotations.json       →  butian_obj_train_v1only_clean.json
#
# Annotation format verified:
#   file_name in JSON: "images/patch8/objects365_v1_00420917.jpg"
#   data_prefix='' -> image path = data_root + file_name = /mnt/sdd/.../Objects365/train/images/patch8/... ✓
#
# All other settings identical to v7:
#   - TesseraPAN neck, lr=1.25e-4, warmup=2ep, cosine, grad_clip=1.0
#   - BaselineParamwiseFreeze: 1ep freeze + 4ep ramp
#   - TesseraParamwiseWarmup: 1ep freeze + 4ep ramp to lr_mult=0.01
#   - EMA momentum=1e-4, update_buffers=True
#
# Dataset size impact on training:
#   v7:  50k images, 6250 iters/epoch, ~600 iters shown in logs before epoch 1 ends
#   v9:  ~609k images, 152250 iters/epoch, epoch 1 will show very slow progress
#
# Launch:  bash tools/dist_train_v9.sh  (uses GPUs 1+2, explicit python path)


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

_base_ = '../pretrain/v2_l_tessera_pan_50k_50ep_2gpu.py'

# ── Pipeline: same as v7 ──────────────────────────────────────────────────────
# (mmengine _base_ may not pass pipeline var; redefine explicitly)
pre_transform = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, _scope_='mmdet'),
]

train_pipeline = [
    *_base_.pre_transform,
    dict(type='mmdet.LoadAnnotations', with_bbox=True, _scope_='mmdet'),
    dict(type='YOLOv5KeepRatioResize', scale=_base_.img_scale),
    dict(type='LetterResize',
         scale=_base_.img_scale,
         allow_scale_up=False,
         pad_val=dict(img=114)),
    dict(type='YOLOv5RandomAffine',
         border_val=(114, 114, 114),
         max_aspect_ratio=100,
         max_rotate_degree=0.0,
         max_shear_degree=0.0,
         scaling_ratio_range=(0.1, 1.9)),
    dict(type='YOLOv5HSVRandomAug'),
    dict(type='mmdet.RandomFlip', prob=0.5),
    dict(type='RandomLoadText',
         text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/obj365v1_class_texts.json',
         prompt_format='{}', num_neg_samples=(80, 80), max_num_samples=80),
    dict(type='mmdet.PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor', 'texts')),
]

# ── Data: FULL Objects365 (~609k images, 365 classes) ──────────────────────
obj365_full_dataset = dict(
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5Objects365V1Dataset',
        # file_name in JSON: "images/patch8/...jpg", data_prefix='' to use it directly
        data_root='workspace/data/Train_dataset/Objects365/train',
        ann_file='butian_obj_train_v1only_clean.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=False, min_size=16),
    ),
    class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/obj365v1_class_texts.json',
    pipeline=train_pipeline,
)

train_dataloader = dict(
    batch_size=4,  # same as _base_.train_batch_size_per_gpu
    collate_fn=dict(type='yolow_collate'),
    dataset=dict(
        _delete_=True,
        type='ConcatDataset',
        datasets=[obj365_full_dataset],
        ignore_keys=['classes', 'palette'],
    ),
    num_workers=4,
    persistent_workers=True,
)

work_dir = './work_dirs/mae_ovd_v2l_tessera_obj365_full_2gpu_v9'
