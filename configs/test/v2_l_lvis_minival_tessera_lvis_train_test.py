# LVIS minival test config for MAE-OVD v2-L TesseraPAN checkpoint (LVIS-trained).
#
# Used to evaluate any checkpoint produced by
#   configs/pretrain/v2_l_tessera_pan_lvis_50k_50ep_2gpu.py
#
# Mirrors the structure of configs/test/v2_l_lvis_minival_tessera_test.py but
# points to the LVIS training work_dir and the same LVIS data root used during
# training, so vocabulary and category ids stay aligned.
#
# Expected baseline (right after init, before any LVIS training):
#   ~0.346 LVIS minival bbox AP -- matches the YOLO-World v2-l 1280ft baseline
#   because TesseraPAN's new sub-modules start with scale=0 / zero weights.
# After LVIS training, AP should improve on top of that baseline.
#
# Usage:
#   python tools/test.py \
#       configs/test/v2_l_lvis_minival_tessera_lvis_train_test.py \
#       work_dirs/mae_ovd_v2l_tessera_lvis_50k_50ep_2gpu/epoch_50.pth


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

_base_ = str(WORKSPACE_CODE / 'YOLO-World'/configs/pretrain/yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py'

custom_imports = dict(
    imports=['yolo_world', 'maeovd.models.necks.tessera_pan',
             'maeovd.engine_hooks.paramwise_warmup'],
    allow_failed_imports=False,
)

# Local CLIP model (avoid HuggingFace online).
text_model_name = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'

# ── Model: TesseraPAN neck with v2-L channels ─────────────────────────────
# num_test_classes=1203 (full LVIS vocab); num_train_classes=80 (head dim).
model = dict(
    backbone=dict(
        text_model=dict(
            type='HuggingCLIPLanguageBackbone',
            model_name=text_model_name,
            frozen_modules=['all'],
        ),
    ),
    neck=dict(
        type='TesseraPAN',
        guide_channels=512,
        embed_channels=[128, 256, 256],
        num_heads=[4, 8, 8],
        num_anchors=8,
        pool_sizes=(5, 3, 2),
        tia_embed=256,
        tia_num_heads=8,
        num_text_layers=1,
        txt_num_heads=4,
    ),
    num_test_classes=1203,
    num_train_classes=80,
)

# ── LVIS data path ────────────────────────────────────────────────────────
# Same root/ann used at training time so category ids stay consistent.
_lvis_data_root = 'workspace/data/Train_dataset/LVIS/'
_lvis_ann = 'lvis_v1_minival_inserted_image_name.json'

coco_val_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5LVISV1Dataset',
        data_root=_lvis_data_root,
        ann_file=_lvis_ann,
        data_prefix=dict(img=''),
        test_mode=True,
        batch_shapes_cfg=None,
    ),
    class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json',
    pipeline=_base_.test_pipeline,
)

test_batch_size = 2
val_dataloader = dict(dataset=coco_val_dataset, batch_size=test_batch_size)
test_dataloader = val_dataloader

val_evaluator = dict(
    type='mmdet.LVISMetric',
    ann_file=_lvis_data_root + _lvis_ann,
    metric='bbox',
)
test_evaluator = val_evaluator