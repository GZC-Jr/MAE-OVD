"""Test using model.data_preprocessor for inference."""
import sys
import os
import torch
import time
import json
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

from mmyolo.utils.setup_env import register_all_modules
register_all_modules(init_default_scope=True)

import yolo_world  # noqa
import maeovd.models.necks.tessera_pan  # noqa

from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.dataset import Compose
from mmyolo.registry import MODELS


def build_and_load(ckpt_path):
    cfg = Config.fromfile("configs/pretrain/mae_pretrain_v2_l_obj365.py")
    cfg.model.backbone.text_model.frozen_modules = ['all']
    init_default_scope('mmyolo')
    model = MODELS.build(cfg.model)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = ckpt.get('state_dict', ckpt)
    result = model.load_state_dict(sd, strict=False)
    print(f"  Missing={len(result.missing_keys)}, Unexpected={len(result.unexpected_keys)}")
    model = model.to('cuda')
    model.eval()
    return model


def evaluate(ckpt_path, label, img_files, text_prompts):
    print(f"\n{'='*60}")
    print(f"=== {label} ===")
    print(f"{'='*60}")
    model = build_and_load(ckpt_path)

    pipeline_cfg = [
        dict(type='LoadImageFromFile'),
        dict(type='YOLOv5KeepRatioResize', scale=(640, 640)),
        dict(type='LetterResize', scale=(640, 640),
             pad_val=dict(img=114), allow_scale_up=False),
        dict(type='LoadText'),
        dict(type='mmdet.PackDetInputs',
             meta_keys=('img_id', 'img_path', 'ori_shape',
                        'img_shape', 'scale_factor', 'pad_param', 'texts'))
    ]
    pipeline = Compose(pipeline_cfg)

    total_dets = 0
    total_dets_high = 0
    all_scores = []
    successful = 0

    with torch.no_grad():
        for img_path in img_files:
            data = dict(img_path=img_path, texts=[text_prompts])
            data = pipeline(data)
            data['inputs'] = data['inputs'].unsqueeze(0)

            # Use model's data_preprocessor
            from torch.utils.data.dataloader import default_collate
            # Wrap in list to let data_preprocessor collate it
            data = model.data_preprocessor([data], training=False)

            try:
                output = model.forward(
                    data['inputs'],
                    data['data_samples'],
                    mode='predict')
            except Exception as e:
                print(f"  Error on {os.path.basename(img_path)}: {e}")
                continue

            successful += 1
            if hasattr(output, '__getitem__') and len(output) > 0:
                sample = output[0]
                if hasattr(sample, 'pred_instances'):
                    preds = sample.pred_instances
                    if hasattr(preds, 'scores') and len(preds.scores) > 0:
                        scores = preds.scores.cpu().numpy()
                        all_scores.extend(scores.tolist())
                        total_dets += len(scores)
                        total_dets_high += (scores > 0.3).sum()

    print(f"\n  Successful: {successful}/{len(img_files)}")
    print(f"  Total dets: {total_dets}, >0.3: {total_dets_high}")
    if all_scores:
        all_scores = np.array(all_scores)
        n = len(all_scores)
        over_03 = (all_scores > 0.3).sum()
        over_05 = (all_scores > 0.5).sum()
        over_07 = (all_scores > 0.7).sum()
        print(f"  Score dist (>0.3: {over_03}, >0.5: {over_05}, >0.7: {over_07} / {n})")
        print(f"  Mean: {all_scores.mean():.4f}, Median: {np.median(all_scores):.4f}")
    return {
        'label': label,
        'total_dets': total_dets,
        'high_conf_dets': total_dets_high,
        'mean_score': float(np.mean(all_scores)) if all_scores else 0,
    }


def main():
    img_dir = "data/smoke_subset/images"
    ann_path = "data/smoke_subset/annotations.json"
    with open(ann_path) as f:
        ann_data = json.load(f)
    text_prompts = sorted(set(c['name'] for c in ann_data['categories']))[:80]

    img_files = []
    for root, dirs, files in os.walk(img_dir):
        for f in files:
            if f.endswith(('.jpg', '.png', '.jpeg')):
                img_files.append(os.path.join(root, f))
    img_files = sorted(img_files)[:30]
    print(f"Test: {len(img_files)} images, {len(text_prompts)} prompts")

    yolow_path = (str(WORKSPACE_CODE / "YOLO-World/weights/") +
                  "yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth")
    r1 = evaluate(yolow_path, "YOLO-World baseline", img_files, text_prompts)
    r2 = evaluate("work_dirs/mae_pretrain_v2l_obj365/iter_39000.pth",
                  "MAE-OVD iter_39000", img_files, text_prompts)
    r3 = evaluate("work_dirs/mae_pretrain_v2l_obj365/iter_42000.pth",
                  "MAE-OVD iter_42000", img_files, text_prompts)

    print(f"\n{'='*60}")
    print("COMPARISON")
    print(f"{'='*60}")
    for r in [r1, r2, r3]:
        print(f"  {r['label']:<30} dets={r['total_dets']:>5} "
              f"hi-conf={r['high_conf_dets']:>4} "
              f"mean={r['mean_score']:.4f}")


if __name__ == "__main__":
    main()