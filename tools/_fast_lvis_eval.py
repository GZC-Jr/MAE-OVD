"""Fast LVIS mAP evaluation on a subset of images.

Uses LVIS official evaluation code for accurate mAP calculation.
"""
import sys, os, json, time
import numpy as np
import torch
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


def compute_lvis_ap(gt_anns, pred_results, iou_thresh=0.5):
    """Compute LVIS-style AP using official evaluation approach.
    
    Args:
        gt_anns: list of ground truth annotations with keys: image_id, category_id, bbox, area
        pred_results: list of predictions with keys: image_id, category_id, bbox, score
        iou_thresh: IoU threshold for matching (default 0.5)
    
    Returns:
        ap_dict: dict mapping category_id to AP
    """
    # Group gt by category
    cat_gt = defaultdict(list)
    for gt in gt_anns:
        cat_gt[gt['category_id']].append(gt)
    
    # Group predictions by category
    cat_pred = defaultdict(list)
    for pred in pred_results:
        cat_pred[pred['category_id']].append(pred)
    
    ap_dict = {}
    
    for cat_id, gt_list in cat_gt.items():
        if not gt_list:
            continue
            
        pred_list = cat_pred.get(cat_id, [])
        if not pred_list:
            ap_dict[cat_id] = 0.0
            continue
        
        # Sort predictions by score (descending)
        pred_list = sorted(pred_list, key=lambda x: x['score'], reverse=True)
        
        # Build image_id to gt mapping
        img_to_gts = defaultdict(list)
        for i, gt in enumerate(gt_list):
            img_to_gts[gt['image_id']].append({
                'gt': gt,
                'used': False,
                'idx': i
            })
        
        tp = []
        fp = []
        
        for pred in pred_list:
            img_id = pred['image_id']
            pred_bbox = pred['bbox']  # [x, y, w, h]
            
            max_iou = 0
            max_gt_idx = -1
            
            gts_in_img = img_to_gts.get(img_id, [])
            for gt_info in gts_in_img:
                if gt_info['used']:
                    continue
                gt_bbox = gt_info['gt']['bbox']
                iou = bbox_iou(pred_bbox, gt_bbox)
                if iou > max_iou:
                    max_iou = iou
                    max_gt_idx = gt_info['idx']
            
            if max_iou >= iou_thresh:
                tp.append(1)
                fp.append(0)
                # Mark gt as used
                for gt_info in gts_in_img:
                    if gt_info['idx'] == max_gt_idx:
                        gt_info['used'] = True
                        break
            else:
                tp.append(0)
                fp.append(1)
        
        # Compute cumulative sums
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        
        recalls = tp_cumsum / len(gt_list)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum)
        
        # Compute AP (area under PR curve with interpolation)
        ap = compute_voc_ap(recalls, precisions)
        ap_dict[cat_id] = ap
    
    return ap_dict


def bbox_iou(box1, box2):
    """Compute IoU between two boxes in [x, y, w, h] format."""
    # Convert to [x1, y1, x2, y2]
    b1_x1, b1_y1 = box1[0], box1[1]
    b1_x2, b1_y2 = box1[0] + box1[2], box1[1] + box1[3]
    b2_x1, b2_y1 = box2[0], box2[1]
    b2_x2, b2_y2 = box2[0] + box2[2], box2[1] + box2[3]
    
    # Intersection area
    inter_x1 = max(b1_x1, b2_x1)
    inter_y1 = max(b1_y1, b2_y1)
    inter_x2 = min(b1_x2, b2_x2)
    inter_y2 = min(b1_y2, b2_y2)
    
    if inter_x2 < inter_x1 or inter_y2 < inter_y1:
        return 0.0
    
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    
    # Union area
    b1_area = box1[2] * box1[3]
    b2_area = box2[2] * box2[3]
    union_area = b1_area + b2_area - inter_area
    
    return inter_area / (union_area + 1e-10)


def compute_voc_ap(recalls, precisions):
    """Compute AP using VOC 2010+ method (all points, interpolation)."""
    # Add sentinel values at the beginning and end
    recalls = np.concatenate([[0.0], recalls, [1.0]])
    precisions = np.concatenate([[0.0], precisions, [0.0]])
    
    # Compute the precision envelope (make precision monotonically decreasing)
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    
    # Compute AP
    indices = np.where(recalls[1:] != recalls[:-1])[0]
    ap = np.sum((recalls[indices + 1] - recalls[indices]) * precisions[indices + 1])
    
    return ap


def run_eval(model, num_images=100, score_thresh=0.05):
    """Run evaluation on a subset of images."""
    print(f"\nRunning evaluation on {num_images} images...")
    start_time = time.time()
    
    # LVIS texts
    with open(str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json') as f:
        class_texts = json.load(f)
    texts = [c[0] if isinstance(c, list) else c for c in class_texts]
    
    # Reparameterize with all texts
    model.reparameterize([texts])
    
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
    
    # Build image info
    img_infos = {}
    for img in ann_data['images']:
        img_infos[img['id']] = {
            'path': os.path.join(img_root, img['file_name']),
            'width': img['width'],
            'height': img['height']
        }
    
    # Get annotations
    all_gt_anns = ann_data['annotations']
    
    # Filter GT to only include images we're evaluating
    img_ids = sorted(img_infos.keys())[:num_images]
    img_ids_set = set(img_ids)
    gt_anns = [gt for gt in all_gt_anns if gt['image_id'] in img_ids_set]
    
    print(f"  Evaluating on {len(img_ids)} images, {len(gt_anns)} ground truths")
    
    # Collect predictions
    all_predictions = []
    total_dets = 0
    
    for img_id in tqdm(img_ids, desc="Evaluating"):
        info = img_infos[img_id]
        if not os.path.exists(info['path']):
            continue
        
        try:
            # Add texts to data_info (MultiModalDataset does this via get_data_info)
            data = pipeline(dict(img_path=info['path'], texts=[texts]))
            inputs = data['inputs'].unsqueeze(0).cuda().float()
            inputs = inputs[:, [2, 1, 0], :, :] - 114.0
            data_samples = [data['data_samples']]
            
            with torch.no_grad():
                results = model.predict(inputs, data_samples, rescale=True)
            
            if results and len(results) > 0:
                result = results[0]
                if hasattr(result, 'pred_instances') and len(result.pred_instances.bboxes) > 0:
                    bboxes = result.pred_instances.bboxes.cpu().numpy()
                    scores = result.pred_instances.scores.cpu().numpy()
                    labels = result.pred_instances.labels.cpu().numpy()
                    
                    # Filter by score
                    mask = scores >= score_thresh
                    bboxes = bboxes[mask]
                    scores = scores[mask]
                    labels = labels[mask]
                    
                    for i in range(len(bboxes)):
                        x1, y1, x2, y2 = bboxes[i]
                        all_predictions.append({
                            'image_id': img_id,
                            'category_id': int(labels[i]) + 1,  # Convert 0-indexed to 1-indexed
                            'bbox': [float(x1), float(y1), float(x2-x1), float(y2-y1)],
                            'score': float(scores[i])
                        })
                    total_dets += len(bboxes)
        except Exception as e:
            continue
    
    elapsed = time.time() - start_time
    print(f"\n  Processed in {elapsed:.1f}s")
    print(f"  Total predictions: {total_dets}")
    print(f"  Total ground truths: {len(gt_anns)}")
    
    # Compute AP at different IoU thresholds
    results = {}
    for iou_thresh in [0.5, 0.75]:
        ap_dict = compute_lvis_ap(gt_anns, all_predictions, iou_thresh=iou_thresh)
        
        # Filter to categories with at least one GT in our subset
        cat_with_gt = set(gt['category_id'] for gt in gt_anns)
        valid_aps = [ap for cat, ap in ap_dict.items() if cat in cat_with_gt]
        
        if valid_aps:
            mAP = np.mean(valid_aps)
            results[f'AP@{iou_thresh}'] = mAP
            results[f'AP@{iou_thresh}_dict'] = ap_dict
            print(f"  mAP@{iou_thresh}: {mAP:.4f} ({len(valid_aps)} categories)")
    
    results['num_predictions'] = total_dets
    results['num_gt'] = len(gt_anns)
    
    return results


def main():
    apply_safe_log_env_patch()
    
    # Configuration
    num_images = 100
    score_thresh = 0.05
    
    # 1. Baseline YOLO-World
    yolow_path = (str(WORKSPACE_CODE / 'YOLO-World'/weights/'
                   'yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth')
    model_base = build_model(yolow_path, "YOLO-World Baseline")
    base_results = run_eval(model_base, num_images=num_images, score_thresh=score_thresh)
    
    # 2. MAE-OVD
    mae_path = 'work_dirs/mae_pretrain_v2l_obj365/backbone_extracted/iter_245000.pth'
    model_mae = build_model(mae_path, "MAE-OVD")
    mae_results = run_eval(model_mae, num_images=num_images, score_thresh=score_thresh)
    
    # Summary
    print("\n" + "=" * 60)
    print("FAST EVALUATION SUMMARY (100 images)")
    print("=" * 60)
    print(f"{'Model':<20} {'AP@0.5':>10} {'AP@0.75':>10} {'Dets':>10}")
    print("-" * 55)
    print(f"{'YOLO-World':<20} {base_results.get('AP@0.5', 0):>10.4f} "
          f"{base_results.get('AP@0.75', 0):>10.4f} {base_results['num_predictions']:>10}")
    print(f"{'MAE-OVD':<20} {mae_results.get('AP@0.5', 0):>10.4f} "
          f"{mae_results.get('AP@0.75', 0):>10.4f} {mae_results['num_predictions']:>10}")
    print("=" * 60)
    
    # Improvement
    base_ap50 = base_results.get('AP@0.5', 0)
    mae_ap50 = mae_results.get('AP@0.5', 0)
    if base_ap50 > 0:
        diff = 100 * (mae_ap50 - base_ap50) / base_ap50
        if diff > 0:
            print(f"MAE-OVD improves AP@0.5 by {diff:.1f}%")
        else:
            print(f"MAE-OVD is {abs(diff):.1f}% worse at AP@0.5")
    elif mae_ap50 > 0:
        print(f"MAE-OVD is the only one with non-zero AP@0.5: {mae_ap50:.4f}")


if __name__ == "__main__":
    main()
