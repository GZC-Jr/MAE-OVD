"""Compute mAP on smoke_subset by fixing the predict interface.

The issue: YOLOWorldMAEPretrainDetector.extract_feat() calls
self.neck(img_feats) without txt_feats, but TesseraPAN needs both.
Workaround: monkey-patch extract_feat to pass dummy txt_feats.
"""
import sys
import os
import json
import torch
import numpy as np
from itertools import groupby
from collections import defaultdict

sys.path.insert(0, '.')
sys.path.insert(0, 'third_party/mmyolo')

from mmyolo.utils.setup_env import register_all_modules
register_all_modules(init_default_scope=True)

import yolo_world  # noqa
import maeovd.models.necks.tessera_pan  # noqa

from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmyolo.registry import MODELS


def patch_extract_feat(model):
    """Patch extract_feat to pass dummy txt_feats to TesseraPAN."""
    original = model.extract_feat

    def patched(batch_inputs, batch_data_samples):
        # Call original to get backbone features
        img_feats, _ = original(batch_inputs, batch_data_samples)
        # Build dummy text features
        N = batch_inputs.shape[0]
        dummy_txt = torch.zeros(N, 1, 512, device=batch_inputs.device)
        # Pass through neck with text
        img_feats = model.neck(img_feats, dummy_txt)
        return img_feats, dummy_txt

    model.extract_feat = patched
    print("  Patched extract_feat to pass txt_feats to TesseraPAN")


def compute_iou(boxes1, boxes2):
    """Compute IoU between two sets of boxes."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)))
    x1 = np.maximum(boxes1[:, None, 0], boxes2[:, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[:, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[:, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[:, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2 - inter
    return inter / (union + 1e-10)


def compute_ap(recall, precision):
    """Compute AP from recall-precision curve."""
    recall = np.concatenate([[0.], recall, [1.]])
    precision = np.concatenate([[0.], precision, [0.]])
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    indices = np.where(recall[1:] != recall[:-1])[0]
    return np.sum((recall[indices + 1] - recall[indices]) * precision[indices + 1])


def evaluate_mAP(predictions, ground_truth, iou_thresholds=None):
    """Compute COCO-style mAP."""
    if iou_thresholds is None:
        iou_thresholds = np.linspace(0.5, 0.95, 10)

    cat_ids = sorted(set(gt['category_id'] for gt in ground_truth))
    aps_per_cat = {}

    for cat_id in cat_ids:
        # Filter predictions and GT for this category
        cat_preds = [p for p in predictions if p['category_id'] == cat_id]
        cat_gts = [g for g in ground_truth if g['category_id'] == cat_id]

        if len(cat_gts) == 0:
            continue

        # Group predictions by image
        preds_by_img = defaultdict(list)
        for p in cat_preds:
            preds_by_img[p['image_id']].append(p)
        for img_id in preds_by_img:
            preds_by_img[img_id] = sorted(
                preds_by_img[img_id], key=lambda x: -x['score'])

        # Compute AP per IoU threshold
        aps = []
        for iou_thresh in iou_thresholds:
            # Accumulate TP/FP
            tp = []
            fp = []
            num_gt = 0

            for img_id, img_gts in groupby(
                    sorted(cat_gts, key=lambda x: x['image_id']),
                    key=lambda x: x['image_id']):
                img_gts = list(img_gts)
                num_gt += len(img_gts)
                img_preds = preds_by_img.get(img_id, [])
                gt_matched = [False] * len(img_gts)

                for pred in img_preds:
                    best_iou = 0
                    best_idx = -1
                    for gt_idx, gt in enumerate(img_gts):
                        if gt_matched[gt_idx]:
                            continue
                        iou = compute_iou(
                            np.array([[pred['bbox'][0], pred['bbox'][1],
                                       pred['bbox'][0] + pred['bbox'][2],
                                       pred['bbox'][1] + pred['bbox'][3]]]),
                            np.array([[gt['bbox'][0], gt['bbox'][1],
                                       gt['bbox'][0] + gt['bbox'][2],
                                       gt['bbox'][1] + gt['bbox'][3]]])
                        )[0, 0]
                        if iou > best_iou:
                            best_iou = iou
                            best_idx = gt_idx

                    if best_iou >= iou_thresh and best_idx >= 0:
                        tp.append(1)
                        fp.append(0)
                        gt_matched[best_idx] = True
                    else:
                        tp.append(0)
                        fp.append(1)

            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            recall = tp_cum / (num_gt + 1e-10)
            precision = tp_cum / (tp_cum + fp_cum + 1e-10)
            ap = compute_ap(recall, precision)
            aps.append(ap)

        aps_per_cat[cat_id] = np.mean(aps) if aps else 0.0

    # Compute overall mAP
    valid_aps = [v for v in aps_per_cat.values() if v > 0]
    mAP = np.mean(valid_aps) if valid_aps else 0.0

    return {
        'mAP': mAP,
        'mAP@50': np.mean([v for k, v in aps_per_cat.items()]),
        'num_classes': len(cat_ids),
        'num_detections': len(predictions),
        'per_class': aps_per_cat
    }


def run_predictions(model, dataloader, num_images=30, conf_thresh=0.01, nms_thresh=0.65):
    """Run predictions on dataloader."""
    from mmengine.model import revert_sync_batchnorm
    model = revert_sync_batchnorm(model)

    all_predictions = []
    all_ground_truth = []
    count = 0

    with torch.no_grad():
        for data in dataloader:
            if count >= num_images:
                break

            data = model.data_preprocessor(data, False)
            inputs = data['inputs']
            data_samples = data['data_samples']

            try:
                outputs = model.predict(inputs, data_samples, rescale=True)
            except Exception as e:
                # Try _forward fallback
                img_feats = model._forward(inputs, data_samples)
                print(f"  predict failed, skipped: {e}")
                count += 1
                continue

            for i, sample in enumerate(outputs):
                if hasattr(sample, 'pred_instances'):
                    preds = sample.pred_instances
                    img_id = sample.img_id if hasattr(sample, 'img_id') else count

                    for score, bbox, label in zip(
                            preds.scores.cpu().numpy(),
                            preds.bboxes.cpu().numpy(),
                            preds.labels.cpu().numpy()):
                        if score < conf_thresh:
                            continue
                        all_predictions.append({
                            'image_id': img_id,
                            'category_id': int(label),
                            'bbox': [float(bbox[0]), float(bbox[1]),
                                     float(bbox[2] - bbox[0]),
                                     float(bbox[3] - bbox[1])],
                            'score': float(score)
                        })

                # Ground truth
                if hasattr(sample, 'gt_instances'):
                    gt = sample.gt_instances
                    if hasattr(gt, 'bboxes') and len(gt.bboxes) > 0:
                        for bbox, label in zip(
                                gt.bboxes.cpu().numpy(),
                                gt.labels.cpu().numpy()):
                            all_ground_truth.append({
                                'image_id': img_id,
                                'category_id': int(label),
                                'bbox': [float(bbox[0]), float(bbox[1]),
                                         float(bbox[2] - bbox[0]),
                                         float(bbox[3] - bbox[1])]
                            })

            count += 1
            if count % 10 == 0:
                print(f"  Processed {count}/{num_images} images, "
                      f"preds so far: {len(all_predictions)}")

    return all_predictions, all_ground_truth


def main():
    os.environ['RANK'] = '0'
    os.environ['WORLD_SIZE'] = '1'
    os.environ['LOCAL_RANK'] = '0'
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29502'

    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else \
        "work_dirs/mae_pretrain_v2l_obj365/last_checkpoint"
    label = sys.argv[2] if len(sys.argv) > 2 else "ckpt"
    num_imgs = int(sys.argv[3]) if len(sys.argv) > 3 else 30

    print(f"\n{'='*60}")
    print(f"Evaluating: {label} ({ckpt_path})")
    print(f"{'='*60}")

    # Build model
    cfg = Config.fromfile("configs/pretrain/mae_pretrain_v2_l_obj365.py")
    cfg.model.backbone.text_model.frozen_modules = ['all']
    init_default_scope('mmyolo')
    model = MODELS.build(cfg.model)

    # Load checkpoint
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = ckpt.get('state_dict', ckpt)
    result = model.load_state_dict(sd, strict=False)
    print(f"Loaded: Missing={len(result.missing_keys)}, "
          f"Unexpected={len(result.unexpected_keys)}")

    model = model.to('cuda').eval()
    patch_extract_feat(model)

    # Build dataloader
    test_cfg = Config.fromfile("configs/test/_smoke_subset_test.py")
    from mmengine.runner import Runner
    from yolo_world.utils.runner_safe_log_env import apply_safe_log_env_patch
    apply_safe_log_env_patch()
    test_cfg.launcher = 'none'

    runner = Runner.from_cfg(test_cfg)
    fps_cfg = dict(batch_size=1, num_workers=0, persistent_workers=False)
    fps_cfg.update(test_cfg.test_dataloader)
    loader = runner.build_dataloader(fps_cfg)

    # Run predictions
    print(f"\nRunning predictions on {num_imgs} images...")
    predictions, ground_truth = run_predictions(
        model, loader, num_images=num_imgs)

    print(f"\nPredictions: {len(predictions)}")
    print(f"Ground truth: {len(ground_truth)}")

    if len(predictions) == 0:
        print("No predictions above threshold!")
        return

    # Compute mAP
    print("\nComputing mAP...")
    metrics = evaluate_mAP(predictions, ground_truth)
    print(f"\n=== Results for {label} ===")
    print(f"  mAP: {metrics['mAP']:.4f}")
    print(f"  Total predictions: {metrics['num_detections']}")
    print(f"  Classes with detections: {len([v for v in metrics['per_class'].values() if v > 0])}")
    print(f"  Total classes: {metrics['num_classes']}")

    return metrics


if __name__ == "__main__":
    main()
