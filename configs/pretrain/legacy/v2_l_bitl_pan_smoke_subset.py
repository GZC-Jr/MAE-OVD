# MAE-OVD Baseline Config — v2-l, 1280x1280, 5 epoch smoke test.
#
# Single-line diff vs. YOLO-World v2-l 1280ft:
#   neck: YOLOWorldPAFPN -> BiTLPAN
#
# Reuses YOLO-World's backbone, CLIP, optimizer, EMA, ATSS, losses.
# Uses a tiny 100-image COCO-format subset for fast smoke testing.
# Mosaic is disabled here so the pipeline is deterministic and worker
# processes don't need full dataset access. Real training would re-enable
# it via _base_.train_pipeline.


from pathlib import Path
import os

def get_gzc_root():
    """获取 GZC 根目录"""
    if 'GZC_ROOT' in os.environ:
        return Path(os.environ['GZC_ROOT'])
    # 从当前文件推断 (向上 6 层)
    return Path(__file__).resolve().parents[6]

GZC_ROOT = get_gzc_root()
WORKSPACE_CODE = GZC_ROOT / "workspace" / "code"

_base_ = str(WORKSPACE_CODE / 'YOLO-World'/configs/pretrain/yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py'

custom_imports = dict(
    imports=['yolo_world', 'maeovd.models.necks.bitl_pan'],
    allow_failed_imports=False,
)

# ── Hyper-parameters ──────────────────────────────────────────────────────
max_epochs = 5
close_mosaic_epochs = 1
save_epoch_intervals = 1
train_batch_size_per_gpu = 4
base_lr = 2e-4
weight_decay = 0.025

# Official YOLO-World v2-l 1280ft checkpoint.
load_from = str(WORKSPACE_CODE / 'YOLO-World'/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'

# Local CLIP to avoid HuggingFace online.
text_model_name = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'

# ── *** The single architectural diff: BiTL-PAN *** ──────────────────────
model = dict(
    backbone=dict(
        text_model=dict(model_name=text_model_name),
    ),
    neck=dict(
        type='BiTLPAN',                      # was: YOLOWorldPAFPN
        guide_channels=512,
        embed_channels=[128, 256, 256],
        num_heads=[4, 8, 8],
    ),
)

# ── Pipeline: minimal, no mosaic (mosaic's pre_transform needs full
#    dataset access from worker processes, which complicates smoke test).
# img_scale is inherited from _base_.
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

# ── Data: COCO-format smoke subset (100 images) ──────────────────────────
obj365_smoke_dataset = dict(
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5Objects365V1Dataset',
        data_root=str(WORKSPACE_CODE / 'MAE-OVD'/data/smoke_subset',
        ann_file='annotations.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=False, min_size=16),
    ),
    class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/obj365v1_class_texts.json',
    pipeline=train_pipeline,
)

train_dataloader = dict(
    batch_size=train_batch_size_per_gpu,
    collate_fn=dict(type='yolow_collate'),
    dataset=dict(
        _delete_=True,
        type='ConcatDataset',
        datasets=[obj365_smoke_dataset],
        ignore_keys=['classes', 'palette'],
    ),
    num_workers=0,
    persistent_workers=False,
)

# Disable validation for smoke.
val_dataloader = None
test_dataloader = None
val_evaluator = None
test_evaluator = None
val_cfg = None
test_cfg = None

train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=2147483647,
    dynamic_intervals=[((max_epochs - close_mosaic_epochs), 2147483647)],
)

work_dir = './work_dirs/mae_ovd_v2l_5ep_smoke'
