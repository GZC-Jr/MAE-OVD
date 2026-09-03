"""Verify the MAE pretrain config: build model and check weight loading."""
import sys
import os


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

# Register all modules first (must run before any MODELS.build)
from mmyolo.utils.setup_env import register_all_modules
register_all_modules(init_default_scope=True)

# Import to trigger custom registrations
import yolo_world  # noqa
import maeovd.models.necks.tessera_pan  # noqa

from mmengine.config import Config
import torch


def main():
    # Load config
    cfg = Config.fromfile("configs/pretrain/mae_pretrain_v2_l_obj365.py")
    print("Config loaded OK")
    print(f"Model type: {cfg.model.type}")
    print(f"Max epochs: {cfg.train_cfg.max_epochs}")

    # Try to build the model
    from mmyolo.registry import MODELS
    model = MODELS.build(cfg.model)
    print(f"Model built OK: {model.__class__.__name__}")

    # Count params
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params/1e6:.2f}M")
    print(f"Trainable params: {trainable_params/1e6:.2f}M")

    # Print MAE component status
    if hasattr(model, 'mae_decoder'):
        print(f"MAE decoder: {model.mae_decoder.__class__.__name__}")
    if hasattr(model, 'mae_branch'):
        print("MAE branch present")

    # Try loading YOLO-World weights
    print("Loading YOLO-World weights...")
    state = torch.load(
        str(WORKSPACE_CODE / "YOLO-World/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth"),
        map_location="cpu"
    )
    if "state_dict" in state:
        sd = state["state_dict"]
    else:
        sd = state
    print(f"Checkpoint has {len(sd)} keys")

    # Check how many keys match
    model_sd = model.state_dict()
    matched = sum(1 for k in sd if k in model_sd)
    print(f"Matched keys: {matched}/{len(sd)}")

    # Now try to load
    result = model.load_state_dict(sd, strict=False)
    print(f"Missing keys: {len(result.missing_keys)}")
    print(f"Unexpected keys: {len(result.unexpected_keys)}")
    if result.missing_keys:
        print("First 5 missing keys:")
        for k in result.missing_keys[:5]:
            print(f"  - {k}")
    if result.unexpected_keys:
        print("First 5 unexpected keys:")
        for k in result.unexpected_keys[:5]:
            print(f"  - {k}")


if __name__ == "__main__":
    main()
