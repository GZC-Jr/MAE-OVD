# obj365 unseen 606-image validation test
# - Uses unseen_annotations.json (606 images, NOT in 50k training set)
# - Uses full 365 prompts from obj365v1_class_texts.json
# - Uses CocoMetric (not LVISMetric)
# - Epoch 10 checkpoint is loaded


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

# Model: same BiTLPAN neck, but num_test_classes=365 (full obj365 closed-vocab)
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
    num_test_classes=365,
    num_train_classes=80,
)

# Test on obj365 (not LVIS)
_obj365_data_root = str(WORKSPACE_CODE / 'MAE-OVD'/data/obj365_50k_subset'
_obj365_ann = str(WORKSPACE_CODE / 'MAE-OVD'/data/obj365_2k_subset/unseen_annotations.json'

# Override val/test dataloader to use CocoDataset on obj365
coco_val_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5Objects365V1Dataset',
        data_root=_obj365_data_root,
        ann_file=_obj365_ann,
        data_prefix=dict(img=''),
        test_mode=True,
        batch_shapes_cfg=None,
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
    ),
    class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/obj365v1_class_texts.json',
    pipeline=_base_.test_pipeline,
)

test_batch_size = 4
val_dataloader = dict(dataset=coco_val_dataset, batch_size=test_batch_size)
test_dataloader = val_dataloader

# Use CocoMetric (LVISMetric requires LVIS-style ann)
val_evaluator = dict(
    type='mmdet.CocoMetric',
    ann_file=_obj365_ann,
    metric='bbox',
    format_only=False,
    classwise=True,
)
test_evaluator = val_evaluator

load_from = str(WORKSPACE_CODE / 'MAE-OVD'/work_dirs/mae_ovd_v2l_50k_50ep_2gpu/epoch_20.pth'

work_dir = str(WORKSPACE_CODE / 'MAE-OVD'/work_dirs/mae_ovd_v2l_50k_50ep_2gpu/test_epoch20_obj365unseen'
