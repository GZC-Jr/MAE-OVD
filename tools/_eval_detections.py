"""Simple detection comparison: count detections on a few images.

Uses model.predict() which should work if texts are properly set up.
This bypasses all the complex head forward issues by using the standard predict path.
"""
import sys, os, json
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

from mmyolo.utils.setup_env import register_all_modules
register_all_modules(init_default_scope=True)

import yolo_world
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmyolo.registry import MODELS
from yolo_world.utils.runner_safe_log_env import apply_safe_log_env_patch

os.environ.setdefault('RANK', '0')
os.environ.setdefault('WORLD_SIZE', '1')
os.environ.setdefault('LOCAL_RANK', '0')


def build_detector(ckpt_path, label):
    print("\nBuilding %s..." % label)
    LOCAL_CLIP = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'

    cfg = Config.fromfile(
        str(WORKSPACE_CODE / 'YOLO-World'/configs/pretrain/'
        'yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py')
    cfg.model.backbone.text_model.model_name = LOCAL_CLIP
    cfg.model.backbone.text_model.frozen_modules = ['all']

    init_default_scope('mmyolo')
    model = MODELS.build(cfg.model)

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = ckpt.get('state_dict', ckpt)
    r = model.load_state_dict(sd, strict=False)
    print("  Loaded: missing=%d, unexpected=%d" % (
        len(r.missing_keys), len(r.unexpected_keys)))

    model = model.to('cuda').eval()
    return model


def evaluate_detections(model, num_images=100):
    """Simple detection evaluation: count detections above threshold."""
    print("\nEvaluating detections on %d images..." % num_images)

    # LVIS texts
    with open(str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json') as f:
        class_texts = json.load(f)
    texts = [c[0] if isinstance(c, list) else c for c in class_texts]

    # Register text
    model.reparameterize([texts])
    model = model.to('cuda').eval()

    # Pipeline
    from mmengine.dataset import Compose
    pipeline = Compose([
        dict(type='LoadImageFromFile'),
        dict(type='YOLOv5KeepRatioResize', scale=(1280, 1280)),
        dict(type='LetterResize', scale=(1280, 1280),
             pad_val=dict(img=114), allow_scale_up=False),
        dict(type='LoadAnnotations', with_bbox=True, _scope_='mmdet'),
        dict(type='LoadText'),
        dict(type='mmdet.PackDetInputs',
             meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                        'scale_factor', 'pad_param', 'texts'))
    ])

    # Load LVIS images
    ann_path = 'workspace/data/Train_dataset/LVIS/lvis_v1_minival_inserted_image_name.json'
    with open(ann_path) as f:
        ann_data = json.load(f)
    img_root = 'workspace/data/Train_dataset/LVIS'
    img_infos = {}
    for img in ann_data['images']:
        img_infos[img['id']] = os.path.join(img_root, img['file_name'])

    img_ids = sorted(img_infos.keys())[:num_images]
    print("  Testing %d images..." % len(img_ids))

    # Use YOLO-World's predict() with the test pipeline
    # The pipeline includes LoadText which provides texts per image
    all_scores = []
    all_labels = []
    count = 0
    total_dets = 0

    for img_id in img_ids:
        img_path = img_infos[img_id]
        if not os.path.exists(img_path):
            continue

        try:
            # Use pipeline with image-specific texts (first 80 training classes)
            img_texts = texts[:80]
            data = dict(img_path=img_path, texts=[img_texts])
            data = pipeline(data)

            inputs = data['inputs'].unsqueeze(0).cuda().float()
            # BGR->RGB and subtract 114
            inputs = inputs[:, [2, 1, 0], :, :] - 114.0
            data_samples = data['data_samples']
            # Ensure list (pipeline returns single item for batch_size=1)
            if not isinstance(data_samples, list):
                data_samples = [data_samples]

            # Standard predict path
            with torch.no_grad():
                results = model.predict(inputs, data_samples, rescale=True)

            if results and len(results) > 0:
                sample = results[0]
                if hasattr(sample, 'pred_instances'):
                    inst = sample.pred_instances
                    if hasattr(inst, 'bboxes') and len(inst.bboxes) > 0:
                        scores = inst.scores.cpu().numpy()
                        labels = inst.labels.cpu().numpy()
                        total_dets += len(scores)
                        all_scores.extend(scores.tolist())
                        all_labels.extend(labels.tolist())

            count += 1
            if count % 20 == 0:
                print("  %d/%d: %d dets total" % (count, len(img_ids), total_dets))

        except Exception as e:
            if count < 3:
                import traceback
                traceback.print_exc()
            continue

    print("  Processed %d images, %d total detections" % (count, total_dets))

    if all_scores:
        scores_arr = np.array(all_scores)
        labels_arr = np.array(all_labels)
        print("  Score stats: mean=%.3f, std=%.3f, max=%.3f, min=%.3f" % (
            scores_arr.mean(), scores_arr.std(), scores_arr.max(), scores_arr.min()))
        print("  Score distribution:")
        for thresh in [0.1, 0.2, 0.3, 0.5]:
            n = (scores_arr >= thresh).sum()
            print("    >= %.1f: %d (%.1f%%)" % (thresh, n, 100*n/len(scores_arr)))

        # Per-class detection count (top 10 most detected classes)
        unique, counts = np.unique(labels_arr, return_counts=True)
        top_idx = np.argsort(counts)[::-1][:10]
        print("  Top detected classes:")
        for idx in top_idx:
            cls_id = unique[idx]
            name = texts[cls_id] if cls_id < len(texts) else 'unknown'
            print("    [%d] %s: %d" % (cls_id, name[:30], counts[idx]))

    return total_dets, all_scores


def main():
    apply_safe_log_env_patch()

    # Baseline
    yolow_path = (str(WORKSPACE_CODE / 'YOLO-World'/weights/'
                   'yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth')
    model_base = build_detector(yolow_path, "YOLO-World baseline")
    base_dets, base_scores = evaluate_detections(model_base, num_images=100)

    # MAE-OVD
    mae_path = 'work_dirs/mae_pretrain_v2l_obj365/backbone_extracted/iter_245000.pth'
    model_mae = build_detector(mae_path, "MAE-OVD")
    mae_dets, mae_scores = evaluate_detections(model_mae, num_images=100)

    # Summary
    print("\n" + "=" * 60)
    print("DETECTION SUMMARY (100 images)")
    print("=" * 60)
    print("%-25s %10s %10s" % ("Metric", "YOLO-World", "MAE-OVD"))
    print("-" * 50)
    print("%-25s %10d %10d" % ("Total detections", base_dets, mae_dets))
    if base_scores and mae_scores:
        print("%-25s %10.3f %10.3f" % (
            "Mean score", np.mean(base_scores), np.mean(mae_scores)))
        print("%-25s %10.3f %10.3f" % (
            "Score std", np.std(base_scores), np.std(mae_scores)))
        print("%-25s %10.3f %10.3f" % (
            "Max score", np.max(base_scores), np.max(mae_scores)))
        # Detection count at various thresholds
        for thresh in [0.2, 0.3, 0.5]:
            b = sum(1 for s in base_scores if s >= thresh)
            m = sum(1 for s in mae_scores if s >= thresh)
            print("%-25s %10d %10d" % (
                "Dets @ score>=%.1f" % thresh, b, m))


if __name__ == "__main__":
    main()
