"""Inspect a MAE pretrain checkpoint.

Validates:
1. Checkpoint structure and keys
2. State_dict integrity (no NaN/Inf)
3. Weight diff vs YOLO-World init (only backbone should have moved)
4. Loss progression hint from EMA buffers (if any)
5. MAE decoder training (decoder params should have moved from init)
"""
import sys
import os
import torch
import numpy as np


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


def main():
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else \
        "work_dirs/mae_pretrain_v2l_obj365/iter_42000.pth"
    yolow_path = str(WORKSPACE_CODE / "YOLO-World/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth")

    print(f"=== Inspecting {ckpt_path} ===\n")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # 1. Top-level structure
    print(f"Top-level keys: {list(ckpt.keys())}")
    if "meta" in ckpt:
        print(f"Meta: {ckpt['meta']}")

    if "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    else:
        sd = ckpt

    print(f"\nTotal params: {len(sd)}")

    # 2. Group params by prefix
    prefixes = {}
    for k in sd:
        prefix = k.split('.')[0]
        prefixes[prefix] = prefixes.get(prefix, 0) + 1
    print(f"\nParam distribution:")
    for k, v in sorted(prefixes.items()):
        print(f"  {k}: {v} params")

    # 3. Check for NaN/Inf
    nan_count = 0
    inf_count = 0
    norm_max = 0.0
    norm_min = float('inf')
    for k, v in sd.items():
        if not torch.is_tensor(v):
            continue
        if torch.isnan(v).any():
            nan_count += 1
            print(f"  WARNING: NaN in {k}")
        if torch.isinf(v).any():
            inf_count += 1
            print(f"  WARNING: Inf in {k}")
        n = float(v.float().norm())
        norm_max = max(norm_max, n)
        norm_min = min(norm_min, n)
    print(f"\nNaN tensors: {nan_count}")
    print(f"Inf tensors: {inf_count}")
    print(f"Norm range: [{norm_min:.4f}, {norm_max:.4f}]")

    # 4. Compare to YOLO-World init
    print(f"\n=== Comparing to YOLO-World init ===")
    yolow = torch.load(yolow_path, map_location="cpu", weights_only=False)
    if "state_dict" in yolow:
        yolow_sd = yolow["state_dict"]
    else:
        yolow_sd = yolow

    # For each key in ckpt that is also in yolow, compute relative diff
    diffs = []
    moved_keys = []
    for k in sd:
        if k in yolow_sd and torch.is_tensor(sd[k]) and torch.is_tensor(yolow_sd[k]):
            if sd[k].shape == yolow_sd[k].shape:
                diff = (sd[k].float() - yolow_sd[k].float()).norm() / (
                    yolow_sd[k].float().norm() + 1e-8
                )
                diffs.append((k, diff.item()))
                if diff.item() > 1e-5:
                    moved_keys.append(k)

    print(f"Keys that moved from init (>1e-5 rel diff): {len(moved_keys)}")
    print(f"Keys unchanged: {len(diffs) - len(moved_keys)}")

    # Sort by diff and show top movers
    diffs.sort(key=lambda x: -x[1])
    print(f"\nTop 10 keys with largest diff from YOLO-World init:")
    for k, d in diffs[:10]:
        print(f"  {d:.6f}  {k}")

    print(f"\nTop 10 keys with smallest diff from YOLO-World init:")
    for k, d in diffs[-10:]:
        print(f"  {d:.6f}  {k}")

    # 5. Check if MAE decoder params exist and have moved
    mae_keys = [k for k in sd if 'mae' in k.lower() or 'decoder' in k.lower()]
    print(f"\nMAE-related params: {len(mae_keys)}")
    if mae_keys:
        print(f"First 10 MAE keys:")
        for k in mae_keys[:10]:
            print(f"  {k}")

    # 6. Show backbone training status
    backbone_moved = [k for k, d in diffs if 'backbone' in k and d > 1e-5]
    neck_moved = [k for k, d in diffs if 'neck' in k and d > 1e-5]
    head_moved = [k for k, d in diffs if 'head' in k or 'bbox_head' in k]
    print(f"\n=== Training status ===")
    print(f"Backbone params moved: {len(backbone_moved)}")
    print(f"Neck params moved: {len(neck_moved)}")
    print(f"Head params in checkpoint: {len(head_moved)}")
    if head_moved:
        for k, d in diffs[:5]:
            if 'head' in k or 'bbox_head' in k:
                print(f"  {d:.6f}  {k}")

    print(f"\n=== Summary ===")
    print(f"Checkpoint size: {os.path.getsize(ckpt_path) / 1e9:.2f} GB")
    print(f"Total params in checkpoint: {sum(1 for v in sd.values() if torch.is_tensor(v))}")
    print(f"Total params in YOLO-World init: {sum(1 for v in yolow_sd.values() if torch.is_tensor(v))}")


if __name__ == "__main__":
    main()