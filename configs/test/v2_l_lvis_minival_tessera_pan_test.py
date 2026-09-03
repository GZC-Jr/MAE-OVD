# LVIS minival test config for MAE-OVD v2-L TesseraPAN checkpoint.
# ─────────────────────────────────────────────────────────────────────
# Drop-in replacement for v2_l_lvis_minival_bitlpan_test.py, but using the
# TesseraPAN neck. To use:
#
#   python tools/test.py \
#       configs/test/v2_l_lvis_minival_tessera_lvis_base_test.py \
#       work_dirs/mae_ovd_v2l_tessera_lvis_base_2gpu/epoch_20.pth
#
# Eval on LVIS minival (5k images, same as COCO val2017) using the FULL
# 1203-class vocabulary so we can score AP_r (rare) — the headline
# open-vocabulary metric in the YOLO-World paper §4.4 / Tab.7.
#
# The checkpoint is trained on LVIS-base (c+f, 866 classes) with paper
# §3.2 online vocabulary M=80. The eval head still has 1203 classes so
# the model can score all categories; AP_r is the zero-shot transfer
# metric.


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

# Register TesseraPAN (and its sub-modules).
custom_imports = dict(
    imports=['yolo_world', 'maeovd.models.necks.tessera_pan',
             'maeovd.engine_hooks.paramwise_warmup'],
    allow_failed_imports=False,
)

# Local CLIP model (avoid HuggingFace online).
text_model_name = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'

# Model: TesseraPAN neck with v2-L channels.
# num_train_classes=80 matches the M=80 online vocabulary used in
# training. num_test_classes=1203 lets LVISMetric score AP_r (rare).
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
    num_train_classes=80,
    num_test_classes=1203,
    bbox_head=dict(
        type='YOLOWorldHead',
        head_module=dict(
            type='YOLOWorldHeadModule',
            use_bn_head=True,
            embed_dims=512,
            num_classes=80,
        ),
    ),
    train_cfg=dict(assigner=dict(num_classes=80)),
)

# LVIS data path (using local copy).
_lvis_data_root = 'workspace/data/Train_dataset/LVIS/'
_lvis_ann = 'lvis_v1_minival_inserted_image_name.json'

# Update test dataset to use correct LVIS data root.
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
    # FULL 1203-class vocabulary for eval (paper §4.4).
    class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json',
    pipeline=_base_.test_pipeline,
)

# Dataloader with batch size 2 (LVIS images are 640x480 → 1280×1280 padded).
test_batch_size = 2
val_dataloader = dict(dataset=coco_val_dataset, batch_size=test_batch_size)
test_dataloader = val_dataloader

# Evaluator with correct path.
val_evaluator = dict(
    type='mmdet.LVISMetric',
    ann_file=_lvis_data_root + _lvis_ann,
    metric='bbox',
)
test_evaluator = val_evaluator