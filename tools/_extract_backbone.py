"""Extract MAE-pretrained backbone and save as a combined checkpoint.

Creates:
  work_dirs/mae_pretrain_v2l_obj365/backbone_extracted/{iter}.pth

The extracted checkpoint contains:
  - backbone: from MAE pretrain checkpoint
  - neck/head: from original YOLO-World pretrain weights

This lets us evaluate the MAE-backbone using the standard test.py pipeline.
"""
import sys
import os
import torch
import argparse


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

import yolo_world  # noqa
import maeovd.models.necks.tessera_pan  # noqa

from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmyolo.registry import MODELS


def extract_backbone(mae_ckpt_path):
    """Load MAE pretrain detector, extract backbone state dict."""
    cfg = Config.fromfile("configs/pretrain/mae_pretrain_v2_l_obj365.py")
    cfg.model.backbone.text_model.frozen_modules = ['all']
    init_default_scope('mmyolo')
    model = MODELS.build(cfg.model)

    ckpt = torch.load(mae_ckpt_path, map_location='cpu', weights_only=False)
    sd = ckpt.get('state_dict', ckpt)
    result = model.load_state_dict(sd, strict=False)
    print(f"  MAE model loaded: missing={len(result.missing_keys)}, "
          f"unexpected={len(result.unexpected_keys)}")

    bb_state = model.get_backbone_state_dict()
    print(f"  Backbone keys extracted: {len(bb_state)}")
    return bb_state


def build_combined_checkpoint(mae_ckpt_path, yolow_path, output_path):
    """Build combined checkpoint: MAE backbone + YOLO-World neck/head."""
    print(f"\n=== Building combined checkpoint ===")
    print(f"MAE ckpt: {mae_ckpt_path}")
    print(f"YOLO-World: {yolow_path}")
    print(f"Output: {output_path}")

    # Load MAE checkpoint and extract backbone
    bb_state = extract_backbone(mae_ckpt_path)

    # Load YOLO-World checkpoint
    print("\nLoading YOLO-World checkpoint...")
    yolow = torch.load(yolow_path, map_location='cpu', weights_only=False)
    if 'state_dict' in yolow:
        yolow_sd = yolow['state_dict']
    else:
        yolow_sd = yolow
    print(f"  YOLO-World keys: {len(yolow_sd)}")

    # Build combined state dict
    combined = {}
    missing_keys = []
    unexpected_keys = []

    # Start with MAE backbone - add 'backbone.' prefix
    # (get_backbone_state_dict strips it, but detector expects it)
    for k, v in bb_state.items():
        combined[f'backbone.{k}'] = v

    # Add YOLO-World neck and head
    for k, v in yolow_sd.items():
        if 'backbone' not in k:
            # Check if this key already exists (shouldn't for neck/head)
            if k in combined:
                unexpected_keys.append(k)
            else:
                combined[k] = v

    print(f"\n  Combined state dict: {len(combined)} keys")
    print(f"  Backbone keys: {len(bb_state)}")
    print(f"  Neck/head keys: {len(combined) - len(bb_state)}")
    if unexpected_keys:
        print(f"  Unexpected overlaps: {unexpected_keys}")

    # Save combined checkpoint
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(combined, output_path)
    print(f"\n  Saved to: {output_path}")
    print(f"  Size: {os.path.getsize(output_path) / 1e9:.2f} GB")

    return combined


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mae-ckpt', type=str,
                       default='work_dirs/mae_pretrain_v2l_obj365/iter_239000.pth')
    parser.add_argument('--yolow-path', type=str,
                       default=str(WORKSPACE_CODE / 'YOLO-World'/weights/'
                               'yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth')
    parser.add_argument('--output', type=str,
                       default='work_dirs/mae_pretrain_v2l_obj365/backbone_extracted/iter_239000.pth')
    args = parser.parse_args()

    build_combined_checkpoint(args.mae_ckpt, args.yolow_path, args.output)


if __name__ == "__main__":
    main()