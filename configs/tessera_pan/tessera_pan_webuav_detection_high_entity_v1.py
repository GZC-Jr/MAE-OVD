"""Primary TesseraPAN fine-tuning protocol for WebUAV whole-entity labels.

This configuration derives from the broader WebUAV conversion but replaces
only its training dataset.  It excludes labels inferred from full-video prose
and target-part boxes whose compact parent class would be geometrically
incorrect.  The image directory is a symlink to the immutable parent dataset.
"""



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

_base_ = './tessera_pan_webuav_detection_train_v1.py'

repo_root = str(WORKSPACE_CODE / 'MAE-OVD''
locked_checkpoint = (
    f'{repo_root}/work_dirs/tessera_pan_lvis_small_finetune_v2/'
    'iter_500.pth')
locked_checkpoint_sha256 = (
    '8aa5771cfc0305e26c7dc73202d599be048eb4a2335d6be9bb365d114615f6d5')

data_root = str(GZC_ROOT / 'workspace/data/UAVText-PTT/canonical/webuav_train_detection_high_entity_v1')
train_ann = f'{data_root}/coco/instances_train.json'
class_text_path = f'{data_root}/vocab/webuav_class_texts.json'

# This child keeps the exact locked Tessera-PAN architecture and only changes
# the training sidecar from the broader WebUAV adapter.
load_from = locked_checkpoint
checkpoint = locked_checkpoint

# The strict subset retains the parent vocabulary's 18 class names and order,
# so the 80-way online classifier and inherited pipeline remain compatible.
train_dataloader = dict(
    dataset=dict(
        class_text_path=class_text_path,
        dataset=dict(
            data_root=data_root,
            ann_file=train_ann,
        ),
    )
)

model = dict(
    neck=dict(
        vlg_residual_mode='attention_gated',
        vlg_residual_gain=0.1))

experiment_protocol = dict(
    dataset='WebUAV-3M high-confidence whole-entity detector conversion v1',
    source_dataset='webuav_train_detection_v1',
    train_sequences=3350,
    train_images=16750,
    max_valid_frames_per_sequence=5,
    target_prompt='compact class names and aliases only',
    native_tracking_text_used_as_model_input=False,
    excluded_text_fallback_sequences=64,
    excluded_target_part_sequences=52,
    initialization=locked_checkpoint,
    initialization_sha256=locked_checkpoint_sha256,
    architecture='TesseraPAN attention_gated residual_gain=0.1',
    trainable='shared classifier plus TesseraPAN-owned paths',
    seed=3407,
)
work_dir = './work_dirs/uav_ovd/webuav_high_entity_tessera_pan'
