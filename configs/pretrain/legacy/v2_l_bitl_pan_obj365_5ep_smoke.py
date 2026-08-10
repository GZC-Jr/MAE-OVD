# MAE-OVD Baseline Config — v2-l, 1280x1280, 5 epoch smoke.
#
# Single-line diff vs. YOLO-World v2-l 1280ft:
#   neck: YOLOWorldPAFPN -> BiTLPAN
#
# Full Objects365 training: 545k images, no validation (smoke).
# Reuses YOLO-World's backbone, CLIP, optimizer, EMA, ATSS.

_base_ = '/mnt/sdc/V4R/GZC/workspace/code/YOLO-World/configs/pretrain/yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py'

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
load_from = '/mnt/sdc/V4R/GZC/workspace/code/YOLO-World/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'

# Local CLIP to avoid HuggingFace online.
text_model_name = '/mnt/sdc/V4R/GZC/workspace/code/MAE-OVD/third_party/openai/clip-vit-base-patch32'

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

# ── Data: Objects365 full (545k images) ────────────────────────────────
obj365v1_train_dataset = dict(
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5Objects365V1Dataset',
        data_root='/mnt/sdd/DuskDataSet/Train_dataset/Objects365/train',
        ann_file='butian_obj_train_v1only_clean.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
    ),
    class_text_path='/mnt/sdd/DuskDataSet/Train_dataset/Objects365/obj365v1_class_texts.json',
)

train_dataloader = dict(
    batch_size=train_batch_size_per_gpu,
    collate_fn=dict(type='yolow_collate'),
    dataset=dict(
        _delete_=True,
        type='ConcatDataset',
        datasets=[obj365v1_train_dataset],
        ignore_keys=['classes', 'palette'],
    ),
    num_workers=4,
)

# Disable validation (smoke).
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
