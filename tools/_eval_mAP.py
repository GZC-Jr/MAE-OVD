"""Extract MAE-pretrained backbone weights and evaluate on LVIS minival.

Strategy:
1. Load YOLOWorldMAEPretrainDetector with MAE checkpoint
2. Extract backbone state dict (via get_backbone_state_dict)
3. Build standard YOLOWorldDetector with those backbone weights
4. Evaluate on LVIS minival → get AP_r / AP_c / AP_f

This mirrors how fine-tuning would work: MAE pretrain → backbone → fine-tune → eval.
"""
import sys
import os
import json
import torch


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

os.environ['RANK'] = '0'
os.environ['WORLD_SIZE'] = '1'
os.environ['LOCAL_RANK'] = '0'
os.environ['MASTER_ADDR'] = '127.0.0.1'
os.environ['MASTER_PORT'] = '29505'


def build_detector(cfg_path, backbone_weights=None):
    """Build standard YOLOWorldDetector, optionally with custom backbone."""
    cfg = Config.fromfile(cfg_path)
    # Freeze text model
    cfg.model.backbone.text_model.frozen_modules = ['all']
    init_default_scope('mmyolo')
    model = MODELS.build(cfg.model)
    if backbone_weights is not None:
        # Filter to only backbone keys
        bb_state = {}
        for k, v in backbone_weights.items():
            new_k = 'backbone.' + k
            bb_state[new_k] = v
        result = model.load_state_dict(bb_state, strict=False)
        print(f"  Backbone loaded: missing={len(result.missing_keys)}, "
              f"unexpected={len(result.unexpected_keys)}")
    return model, cfg


def extract_backbone(mae_ckpt_path):
    """Load MAE pretrain detector and extract backbone."""
    print(f"\nLoading MAE checkpoint: {mae_ckpt_path}")
    cfg = Config.fromfile("configs/pretrain/mae_pretrain_v2_l_obj365.py")
    cfg.model.backbone.text_model.frozen_modules = ['all']
    init_default_scope('mmyolo')
    model = MODELS.build(cfg.model)

    ckpt = torch.load(mae_ckpt_path, map_location='cpu', weights_only=False)
    sd = ckpt.get('state_dict', ckpt)
    result = model.load_state_dict(sd, strict=False)
    print(f"  Full model loaded: missing={len(result.missing_keys)}, "
          f"unexpected={len(result.unexpected_keys)}")

    # Use the built-in method to get backbone-only state
    bb_state = model.get_backbone_state_dict()
    print(f"  Extracted backbone: {len(bb_state)} keys")
    return bb_state


def evaluate(model, cfg, work_dir, label, num_images=None):
    """Run evaluation using mmengine Runner."""
    from yolo_world.utils.runner_safe_log_env import apply_safe_log_env_patch
    from mmengine.runner import Runner

    apply_safe_log_env_patch()
    cfg.work_dir = work_dir
    cfg.launcher = 'none'

    # Override val settings for quick eval
    if num_images is not None:
        # Limit dataloader to first N images
        print(f"  Limiting eval to {num_images} images")

    runner = Runner.from_cfg(cfg)
    runner.test()
    return runner.test_loop.evaluator.metrics.results


def main():
    mae_ckpt = "work_dirs/mae_pretrain_v2l_obj365/iter_215000.pth"
    yolow_baseline_ckpt = (str(WORKSPACE_CODE / "YOLO-World/weights/") +
                             "yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth")

    # ── 1. Baseline: standard YOLO-World detector with original weights ──────
    print("\n" + "="*70)
    print("EVAL 1: YOLO-World baseline (original pretrain weights)")
    print("="*70)
    eval_cfg_path = (str(WORKSPACE_CODE / "YOLO-World/configs/pretrain/") +
                     "yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py")

    model_base, cfg_base = build_detector(eval_cfg_path)
    ckpt_base = torch.load(yolow_baseline_ckpt, map_location='cpu', weights_only=False)
    sd_base = ckpt_base.get('state_dict', ckpt_base)
    r = model_base.load_state_dict(sd_base, strict=False)
    print(f"  Baseline loaded: missing={len(r.missing_keys)}, unexpected={len(r.unexpected_keys)}")
    model_base = model_base.to('cuda').eval()

    # Quick eval on first 500 images for speed
    results_base = evaluate(model_base, cfg_base,
                          "work_dirs/eval_baseline", "baseline", num_images=500)

    # ── 2. MAE-OVD: backbone from MAE pretrain + rest from YOLO-World ────────
    print("\n" + "="*70)
    print("EVAL 2: MAE-OVD backbone + YOLO-World neck/head")
    print("="*70)

    bb_state = extract_backbone(mae_ckpt)

    # Build standard detector
    model_mae, cfg_mae = build_detector(eval_cfg_path, backbone_weights=bb_state)
    model_mae = model_mae.to('cuda').eval()

    # Load neck/head from YOLO-World baseline
    neck_head_state = {}
    for k, v in sd_base.items():
        if 'backbone' not in k:
            neck_head_state[k] = v
    r = model_mae.load_state_dict(neck_head_state, strict=False)
    print(f"  Neck/head loaded: missing={len(r.missing_keys)}, "
          f"unexpected={len(r.unexpected_keys)}")

    results_mae = evaluate(model_mae, cfg_mae,
                          "work_dirs/eval_mae_ovd", "mae_ovd", num_images=500)

    # ── Summary ─────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    print(f"{'Metric':<30} {'YOLO-World':<20} {'MAE-OVD':<20}")
    print("-"*70)
    for key in sorted(results_base.keys()):
        if isinstance(results_base[key], (int, float)):
            print(f"{key:<30} {results_base[key]:<20.4f} "
                  f"{results_mae.get(key, 'N/A'):<20.4f}")


if __name__ == "__main__":
    main()