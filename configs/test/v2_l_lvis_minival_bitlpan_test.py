# LVIS minival test config for MAE-OVD v2-L checkpoint (epoch 10)
# Uses BiTLPAN neck trained in mae_ovd_v2l_50k_50ep_2gpu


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

# Register BiTLPAN neck
custom_imports = dict(
    imports=['yolo_world', 'maeovd.models.necks.bitl_pan'],
    allow_failed_imports=False,
)

# Use local CLIP model
text_model_name = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'

# Model: Use BiTLPAN neck with v2-L channels
model = dict(
    backbone=dict(
        text_model=dict(
            type='HuggingCLIPLanguageBackbone',
            model_name=text_model_name,
            frozen_modules=['all'],
        ),
    ),
    neck=dict(
        type='BiTLPAN',
        guide_channels=512,
        embed_channels=[128, 256, 256],
        num_heads=[4, 8, 8],
    ),
    num_test_classes=1203,
    num_train_classes=80,
)

# LVIS data path (using local copy)
_lvis_data_root = 'workspace/data/Train_dataset/LVIS/'
_lvis_ann = 'lvis_v1_minival_inserted_image_name.json'

# Update test dataset to use correct LVIS data root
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

# Dataloader with batch size 4
test_batch_size = 4
val_dataloader = dict(dataset=coco_val_dataset, batch_size=test_batch_size)
test_dataloader = val_dataloader

# Evaluator with correct path
val_evaluator = dict(
    type='mmdet.LVISMetric',
    ann_file=_lvis_data_root + _lvis_ann,
    metric='bbox',
)
test_evaluator = val_evaluator
