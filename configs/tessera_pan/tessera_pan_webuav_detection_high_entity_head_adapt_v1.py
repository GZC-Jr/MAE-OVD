"""Controlled WebUAV head-adaptation probe for the locked Tessera-PAN.

This probe keeps the release checkpoint, prompt contract, Tessera-owned paths,
and frozen backbone unchanged.  It additionally gives the inherited detector
head a small learning-rate multiplier so UAV-specific localization and object
scale statistics can adapt without opening the high-capacity visual backbone.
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

_base_ = './tessera_pan_webuav_detection_high_entity_v1.py'

# The parent protocol freezes ``bbox_head`` through its generic custom key.
# Override only that key; the more specific ``cls_contrasts`` and Tessera keys
# retain their parent rates (0.1 and 0.01 respectively).
optim_wrapper = dict(
    paramwise_cfg=dict(
        custom_keys=dict(
            bbox_head=dict(lr_mult=0.1, decay_mult=0.0))))

experiment_protocol = dict(
    adaptation='inherited bbox_head at lr_mult=0.1; backbone and BN frozen',
    initialization=(
        str(WORKSPACE_CODE / 'MAE-OVD'/work_dirs/'
        'tessera_pan_lvis_small_finetune_v2/iter_500.pth'),
    initialization_sha256=(
        '8aa5771cfc0305e26c7dc73202d599be048eb4a2335d6be9bb365d114615f6d5'),
    architecture='TesseraPAN attention_gated residual_gain=0.1',
    trainable='bbox_head plus shared classifier plus TesseraPAN-owned paths',
)

work_dir = './work_dirs/uav_ovd/webuav_high_entity_head_adapt_probe'
