"""Proper LVIS mAP evaluation for MAE-OVD vs Baseline."""
import sys, os, json
import torch
import numpy as np
from collections import defaultdict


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
from tqdm import tqdm

os.environ.setdefault('RANK', '0')
os.environ.setdefault('WORLD_SIZE', '1')
os.environ.setdefault('LOCAL_RANK', '0')


def build_model(ckpt_path, label):
    """Build and load detector."""
    print(f"\n{'='*60}")
    print(f"Building {label}...")
    print(f"{'='*60}")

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
    result = model.load_state_dict(sd, strict=False)
    print(f"  Checkpoint loaded: missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)}")

    model = model.to('cuda').eval()
    return model


def run_lvis_eval(model, num_images=500, score_thresh=0.05):
    """Run LVIS-style evaluation and compute mAP."""
    print(f"\nRunning evaluation on {num_images} images...")

    # LVIS texts
    with open(str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json') as f:
        class_texts = json.load(f)
    texts = [c[0] if isinstance(c, list) else c for c in class_texts]

    # Reparameterize with all texts
    model.reparameterize([texts])
    print(f"  Text features shape: {model.text_feats.shape}")

    # Pipeline
    from mmengine.dataset import Compose
    pipeline = Compose([
        dict(type='LoadImageFromFile'),
        dict(type='YOLOv5KeepRatioResize', scale=(1280, 1280)),
        dict(type='LetterResize', scale=(1280, 1280),
             pad_val=dict(img=114), allow_scale_up=False),
        dict(type='LoadAnnotations', with_bbox=True, _scope_='mmdet'),
        dict(type='mmdet.PackDetInputs',
             meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                        'scale_factor', 'pad_param'))
    ])

    # Load LVIS images
    ann_path = 'workspace/data/Train_dataset/LVIS/lvis_v1_minival_inserted_image_name.json'
    with open(ann_path) as f:
        ann_data = json.load(f)
    img_root = 'workspace/data/Train_dataset/LVIS'

    # Build image info
    img_infos = {}
    for img in ann_data['images']:
        img_infos[img['id']] = {
            'path': os.path.join(img_root, img['file_name']),
            'width': img['width'],
            'height': img['height']
        }

    # Get annotations for computing AP
    ann_by_img = defaultdict(list)
    for ann in ann_data['annotations']:
        ann_by_img[ann['image_id']].append(ann)

    img_ids = sorted(img_infos.keys())[:num_images]
    print(f"  Testing {len(img_ids)} images...")

    # Collect predictions and ground truths
    all_predictions = []
    all_ground_truths = []
    total_dets = 0

    for img_id in tqdm(img_ids, desc="Evaluating"):
        info = img_infos[img_id]
        if not os.path.exists(info['path']):
            continue

        try:
            # Process image
            data = pipeline(dict(img_path=info['path']))
            inputs = data['inputs'].unsqueeze(0).cuda().float()
            inputs = inputs[:, [2, 1, 0], :, :] - 114.0  # BGR->RGB, subtract mean
            data_samples = [data['data_samples']]

            # Inference
            with torch.no_grad():
                results = model.predict(inputs, data_samples, rescale=True)

            # Collect predictions
            if results and len(results) > 0:
                result = results[0]
                if hasattr(result, 'pred_instances'):
                    inst = result.pred_instances
                    if hasattr(inst, 'bboxes') and len(inst.bboxes) > 0:
                        bboxes = inst.bboxes.cpu().numpy()
                        scores = inst.scores.cpu().numpy()
                        labels = inst.labels.cpu().numpy()

                        # Filter by score threshold
                        mask = scores >= score_thresh
                        bboxes = bboxes[mask]
                        scores = scores[mask]
                        labels = labels[mask]

                        for i in range(len(bboxes)):
                            x1, y1, x2, y2 = bboxes[i]
                            all_predictions.append({
                                'image_id': img_id,
                                'category_id': int(labels[i]),
                                'bbox': [float(x1), float(y1), float(x2-x1), float(y2-y1)],
                                'score': float(scores[i])
                            })
                        total_dets += len(bboxes)

            # Collect ground truths
            gts = ann_by_img.get(img_id, [])
            for gt in gts:
                all_ground_truths.append({
                    'image_id': gt['image_id'],
                    'category_id': gt['category_id'],
                    'bbox': gt['bbox'],
                    'area': gt.get('area', 0),
                    'iscrowd': gt.get('iscrowd', 0)
                })

        except Exception as e:
            print(f"Error on image {img_id}: {e}")
            continue

    print(f"\n  Total predictions: {total_dets}")
    print(f"  Total ground truths: {len(all_ground_truths)}")

    # Compute AP using simple VOC-style evaluation
    # Only evaluate on non-crowd, visible categories
    valid_gts = [gt for gt in all_ground_truths if gt['iscrowd'] == 0]
    categories = set(gt['category_id'] for gt in valid_gts)

    print(f"  Valid categories: {len(categories)}")

    # Simple mAP computation
    aps = []
    for cat_id in sorted(categories):
        # Get predictions for this category
        cat_preds = [p for p in all_predictions if p['category_id'] == cat_id]
        if not cat_preds:
            continue

        # Sort by score
        cat_preds.sort(key=lambda x: x['score'], reverse=True)

        # Get ground truths for this category
        cat_gts = [gt for gt in valid_gts if gt['category_id'] == cat_id]
        gt_matched = [False] * len(cat_gts)

        tp = []
        fp = []
        for pred in cat_preds:
            max_iou = 0
            max_idx = -1
            for i, gt in enumerate(cat_gts):
                if gt_matched[i]:
                    continue
                if gt['image_id'] != pred['image_id']:
                    continue
                # Compute IoU
                px1, py1, pw, ph = pred['bbox']
                gx1, gy1, gw, gh = gt['bbox']
                iou = compute_iou(
                    [px1, py1, px1+pw, py1+ph],
                    [gx1, gy1, gx1+gw, gy1+gh]
                )
                if iou > max_iou:
                    max_iou = iou
                    max_idx = i

            if max_iou >= 0.5:
                tp.append(1)
                fp.append(0)
                gt_matched[max_idx] = True
            else:
                tp.append(0)
                fp.append(1)

        if len(tp) == 0:
            continue

        # Compute precision-recall
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        recalls = tp_cumsum / len(cat_gts)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum)

        # AP = area under PR curve
        ap = compute_ap(recalls, precisions)
        aps.append(ap)

    if aps:
        mAP = np.mean(aps)
        print(f"\n  Results:")
        print(f"    mAP: {mAP:.4f}")
        print(f"    APs computed: {len(aps)}")
    else:
        mAP = 0.0
        print("\n  No AP computed!")

    return mAP, total_dets


def compute_iou(box1, box2):
    """Compute IoU between two boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter

    return inter / (union + 1e-6)


def compute_ap(recalls, precisions):
    """Compute AP from precision-recall curve."""
    recalls = np.concatenate([[0], recalls, [1]])
    precisions = np.concatenate([[0], precisions, [0]])

    # Smooth precision
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    # Compute area
    indices = np.where(recalls[1:] != recalls[:-1])[0]
    ap = np.sum((recalls[indices + 1] - recalls[indices]) * precisions[indices + 1])

    return ap


def main():
    apply_safe_log_env_patch()

    # Test images (use first 500 for quick evaluation)
    num_test = 500

    # 1. Baseline YOLO-World
    yolow_path = (str(WORKSPACE_CODE / 'YOLO-World'/weights/'
                   'yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth')
    model_base = build_model(yolow_path, "YOLO-World Baseline")
    base_map, base_dets = run_lvis_eval(model_base, num_images=num_test)

    # 2. MAE-OVD
    mae_path = 'work_dirs/mae_pretrain_v2l_obj365/backbone_extracted/iter_245000.pth'
    model_mae = build_model(mae_path, "MAE-OVD")
    mae_map, mae_dets = run_lvis_eval(model_mae, num_images=num_test)

    # Summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"{'Model':<20} {'mAP':>10} {'Dets':>10}")
    print("-" * 45)
    print(f"{'YOLO-World':<20} {base_map:>10.4f} {base_dets:>10}")
    print(f"{'MAE-OVD':<20} {mae_map:>10.4f} {mae_dets:>10}")
    print("=" * 60)
    if mae_map > base_map:
        print(f"MAE-OVD improves mAP by {100*(mae_map-base_map)/base_map:.1f}%")
    elif base_map > 0:
        print(f"Baseline is better by {100*(base_map-mae_map)/base_map:.1f}%")


if __name__ == "__main__":
    main()
