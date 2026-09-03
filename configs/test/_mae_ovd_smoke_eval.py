"""Evaluate combined MAE backbone on smoke_subset dataset using standard test.py."""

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

# Use combined MAE backbone + YOLO-World neck/head checkpoint
load_from = 'work_dirs/mae_pretrain_v2l_obj365/backbone_extracted/iter_239000.pth'

# Override text model to use local CLIP
model = dict(_base_.model)
model['backbone']['text_model']['model_name'] = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'

# Use smoke_subset dataset for quick eval
coco_val_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5LVISV1Dataset',
        data_root=str(WORKSPACE_CODE / 'MAE-OVD'/data/comparison/',
        ann_file='smoke_subset/smoke_ann.json',
        data_prefix=dict(img='smoke_subset/images/'),
        test_mode=True,
        batch_shapes_cfg=None),
    class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json',
    pipeline=_base_.test_pipeline)

val_dataloader = dict(dataset=coco_val_dataset, batch_size=1, num_workers=0)
test_dataloader = val_dataloader

val_evaluator = dict(
    _delete_=True,
    type='mmdet.LVISMetric',
    ann_file=str(WORKSPACE_CODE / 'MAE-OVD'/data/comparison/smoke_subset/smoke_ann.json',
    metric='bbox')
test_evaluator = val_evaluator
val_cfg = dict(_delete_=True)