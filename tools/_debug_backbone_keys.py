"""Debug: compare MAE backbone vs standard backbone key names."""
import sys

from pathlib import Path
import os

def get_gzc_root():
    """获取 GZC 根目录"""
    if 'GZC_ROOT' in os.environ:
        return Path(os.environ['GZC_ROOT'])
    # 从当前文件推断 (向上 4 层)
    return Path(__file__).resolve().parents[4]

GZC_ROOT = get_gzc_root()
WORKSPACE_CODE = GZC_ROOT / "workspace" / "code"

sys.path.insert(0, '.')
sys.path.insert(0, 'third_party/mmyolo')

from mmyolo.utils.setup_env import register_all_modules
register_all_modules(init_default_scope=True)
import yolo_world

from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmyolo.registry import MODELS
import torch

LOCAL_CLIP = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'

# Build standard YOLOWorldDetector
cfg = Config.fromfile(
    str(WORKSPACE_CODE / 'YOLO-World'/configs/pretrain/'
    'yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py')
cfg.model.backbone.text_model.model_name = LOCAL_CLIP
cfg.model.backbone.text_model.frozen_modules = ['all']
init_default_scope('mmyolo')
model_std = MODELS.build(cfg.model)

# Build MAE detector
cfg2 = Config.fromfile("configs/pretrain/mae_pretrain_v2_l_obj365.py")
cfg2.model.backbone.text_model.frozen_modules = ['all']
mae_model = MODELS.build(cfg2.model)

# Load MAE checkpoint
mae_ckpt = torch.load("work_dirs/mae_pretrain_v2l_obj365/iter_245000.pth",
                        map_location='cpu', weights_only=False)
mae_sd = mae_ckpt.get('state_dict', mae_ckpt)
mae_model.load_state_dict(mae_sd, strict=False)

# Extract MAE backbone
mae_bb = mae_model.get_backbone_state_dict()

# Get standard model backbone keys
std_bb_keys = [k for k in model_std.state_dict().keys() if 'backbone.' in k]
mae_bb_keys = list(mae_bb.keys())

print("Standard backbone keys (first 10):")
for k in sorted(std_bb_keys)[:10]:
    print("  ", k)

print("\nMAE backbone keys (first 10):")
for k in sorted(mae_bb_keys)[:10]:
    print("  ", k)

print("\n--- Comparison ---")
print("Standard backbone key count:", len(std_bb_keys))
print("MAE backbone key count:", len(mae_bb_keys))

# Check overlap
std_short = set(k.replace('backbone.', '') for k in std_bb_keys)
mae_short = set(mae_bb_keys)
overlap = std_short & mae_short
only_std = std_short - mae_short
only_mae = mae_short - std_short

print("Overlapping keys:", len(overlap))
print("Only in standard:", len(only_std))
print("Only in MAE:", len(only_mae))

if only_std:
    print("\nOnly in standard (first 5):", list(only_std)[:5])
if only_mae:
    print("Only in MAE (first 5):", list(only_mae)[:5])
