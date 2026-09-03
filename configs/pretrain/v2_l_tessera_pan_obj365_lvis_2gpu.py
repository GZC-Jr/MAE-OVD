# MAE-OVD Training Config — v8: TesseraPAN + Obj365 50k + LVIS-train (150k).
# ─────────────────────────────────────────────────────────────────────────────
#
# v8 is v7 + option A: replace the obj365-only training of v7 with
#   ConcatDataset([obj365_50k, lvis_v1_train])
#
# The key design questions answered by tools/probe_data_load.py (2026-07-14):
#
#   ✅ Both datasets load successfully under mmyolo's MultiModalDataset.
#   ✅ Their category-id spaces are disjoint (Obj365 1..365, LVIS 1..1203) so
#      ConcatDataset merging does not cause label collisions — each sub-dataset
#      re-maps to 0..N-1 internally via its own cat2label.
#   ✅ Each MultiModalDataset carries its own class_texts list; the text pool
#      is per-dataset so obj365 texts ≠ lvis texts, exactly as YOLO-World's
#      goldg recipe intended.
#   ✅ LVIS images share COCO train2017 storage; path resolves as
#        data_root='workspace/data/Train_dataset/LVIS' + coco_url strip
#      -> 'train2017/000000391895.jpg'.
#   ⚠️  LVIS has no image-level text captions (grounding), only class labels.
#      This is a known trade-off vs. the missing Flickr+MixedGrounding.
#      Expected: AP_c/f will improve (more data diversity); AP_r (337 rare
#      classes) may lag a full goldg recipe.
#
# Training mix: ~33% Obj365 / ~67% LVIS (50k vs 100k, equal weight per sample).
#
# OOM fixes (v8b):
#   batch_size: 4 → 2 per GPU (LVIS images are larger; original batch 4 hit
#     CPU OOM kills from 8 persistent workers × 2 × ~1.5 GB dataset = ~24 GB
#     CPU RAM for dataloaders alone, plus model + CUDA managed memory exceeding
#     system limits).
#   num_workers: 8 → 4 (reduces per-GPU dataloader CPU footprint).
#   persistent_workers: True → False (avoids cumulative memory pressure across
#     epochs; kills workers between epochs to release their dataset buffers).
#
# Launch: bash tools/dist_train.sh configs/pretrain/v2_l_tessera_pan_obj365_lvis_2gpu.py 2

import copy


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

# Bring key scalars into v8 namespace (needed because optim_wrapper has _delete_=True
# which severs reference to the base namespace's variable bindings).
base_lr = _base_.base_lr           # 1.25e-4
weight_decay = _base_.weight_decay  # 0.025

# ── Train pipeline (reused for both sub-datasets) ─────────────────────────
# NOTE: keep max_num_samples=80 and num_neg_samples=(80,80) for BOTH datasets.
# Using the full LVIS pool (1203) as neg pool would make the contrastive loss
# too sparse — 80 samples is enough for both and matches the M=80 online
# vocabulary used throughout the YOLO-World recipe.
_train_pipeline = [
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
         text_path=None,          # overridden per sub-dataset below
         prompt_format='{}',
         num_neg_samples=(80, 80),
         max_num_samples=80),
    dict(type='mmdet.PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor', 'texts')),
]

# ── Sub-dataset A: Obj365 50k ───────────────────────────────────────────
# Texts: Obj365 365-class pool.  max_num_samples=80 -> 80 texts per sample.
_obj365_pipeline = copy.deepcopy(_train_pipeline)
for t in _obj365_pipeline:
    if t.get('type') == 'RandomLoadText':
        t['text_path'] = str(WORKSPACE_CODE / 'YOLO-World'/data/texts/obj365v1_class_texts.json'
        break

obj365_50k_dataset = dict(
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5Objects365V1Dataset',
        data_root=str(WORKSPACE_CODE / 'MAE-OVD'/data/obj365_50k_subset',
        ann_file='annotations/annotations.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=False, min_size=16),
    ),
    class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/obj365v1_class_texts.json',
    pipeline=_obj365_pipeline,
)

# ── Sub-dataset B: LVIS-train (full 100k, 1203 classes) ─────────────────
# Texts: LVIS 1203-class pool.  max_num_samples=80 -> 80 texts per sample.
# LVIS images: mmdet rewrites coco_url -> 'train2017/<id>.jpg', so data_root
# must point to the directory containing 'train2017/'.
_lvis_pipeline = copy.deepcopy(_train_pipeline)
for t in _lvis_pipeline:
    if t.get('type') == 'RandomLoadText':
        t['text_path'] = str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json'
        break

lvis_train_dataset = dict(
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5LVISV1Dataset',
        data_root='workspace/data/Train_dataset/LVIS',
        ann_file='annotations/lvis_v1_train.json',
        data_prefix=dict(img=''),      # coco_url provides 'train2017/<id>.jpg'
        filter_cfg=dict(filter_empty_gt=False, min_size=16),
    ),
    class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json',
    pipeline=_lvis_pipeline,
)

# ── ConcatDataset ───────────────────────────────────────────────────────
# Effective mix: 50k Obj365 + 100k LVIS = 150k samples per epoch.
# Each sub-dataset contributes proportionally: ~33% / ~67%.
# ignore_keys prevents ConcatDataset from trying to reconcile the two
# datasets' 'classes' meta fields (they differ: Obj365 365 vs LVIS 1203).
# ── Optimizer: sync batch_size_per_gpu=2 with dataloader batch_size=2 ────
# This ensures YOLOWv5OptimizerConstructor's LR linear scaling is correct.
optim_wrapper = dict(
    type='OptimWrapper',
    _delete_=True,
    optimizer=dict(
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=2,            # synced with train_dataloader.batch_size=2
    ),
    clip_grad=dict(max_norm=1.0),
    constructor='YOLOWv5OptimizerConstructor',
    paramwise_cfg=_base_.optim_wrapper.paramwise_cfg,
)

train_dataloader = dict(
    batch_size=2,
    collate_fn=dict(type='yolow_collate'),
    dataset=dict(
        _delete_=True,
        type='ConcatDataset',
        datasets=[obj365_50k_dataset, lvis_train_dataset],
        ignore_keys=['classes', 'palette'],
    ),
    num_workers=4,
    persistent_workers=False,
)

# ── Checkpoint ───────────────────────────────────────────────────────────
work_dir = './work_dirs/mae_ovd_v2l_tessera_obj365_lvis_2gpu_v8'
