"""Evaluate baseline YOLO-World on LVIS minival with local CLIP."""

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

# Override text model to use local CLIP (avoid HuggingFace download)
text_model_name = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'

# Override backbone text_model with local path
model = dict(_base_.model)
model['backbone']['text_model']['model_name'] = text_model_name

# Load YOLO-World pretrain checkpoint
load_from = str(WORKSPACE_CODE / 'YOLO-World'/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth'

# Override data paths to use DuskDataSet
coco_val_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5LVISV1Dataset',
        data_root='workspace/data/Train_dataset/LVIS/',
        ann_file='lvis_v1_minival_inserted_image_name.json',
        data_prefix=dict(img=''),
        test_mode=True,
        batch_shapes_cfg=None),
    class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json',
    pipeline=_base_.test_pipeline)

val_dataloader = dict(dataset=coco_val_dataset, batch_size=1, num_workers=2, persistent_workers=True)
test_dataloader = dict(dataset=coco_val_dataset, batch_size=1, num_workers=2, persistent_workers=True)

val_evaluator = dict(
    _delete_=True,
    type='mmdet.LVISMetric',
    ann_file='workspace/data/Train_dataset/LVIS/lvis_v1_minival_inserted_image_name.json',
    metric='bbox')

test_evaluator = val_evaluator

val_cfg = dict(_delete_=True)
val_num_workers = 2
