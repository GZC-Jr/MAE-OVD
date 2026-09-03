"""Diagnostic Anti-UAV baseline with class-preserving prompt ensembling."""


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

_base_ = './tessera_pan_anti_uav_detection_v1.py'

repo_root = str(WORKSPACE_CODE / 'MAE-OVD''
class_text_path = (
    f'{repo_root}/configs/tessera_pan/prompts/'
    'anti_uav_lvis_aliases_v1.json')

custom_imports = dict(
    imports=[
        'yolo_world',
        'maeovd.models.necks.tessera_pan',
        'maeovd.models.detectors.prompt_ensemble_yolo_world',
        'maeovd.datasets.transforms.prompt_ensemble',
        'maeovd.engine_hooks.freeze_batch_norm',
        'maeovd.engine_hooks.tessera_trainability',
    ],
    allow_failed_imports=False)

model = dict(type='PromptEnsembleYOLOWorldDetector')

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='YOLOv5KeepRatioResize', scale=(1280, 1280)),
    dict(
        type='LetterResize',
        scale=(1280, 1280),
        allow_scale_up=True,
        pad_val=dict(img=114.0)),
    dict(type='LoadAnnotations', with_bbox=True, _scope_='mmdet'),
    dict(type='LoadTextEnsemble'),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'texts')),
]

test_dataloader = dict(
    dataset=dict(
        class_text_path=class_text_path,
        pipeline=test_pipeline))
val_dataloader = test_dataloader

evaluation_protocol = dict(
    prompt_calibration='frozen CLIP mean of class-preserving LVIS/UAV aliases',
    prompt_calibration_uses_test_labels=False)

work_dir = './work_dirs/uav_ovd/anti_uav_prompt_ensemble_diagnostic_v1'
