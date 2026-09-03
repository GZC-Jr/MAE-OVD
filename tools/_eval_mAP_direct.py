"""Standalone LVIS mAP evaluation for MAE-OVD.

Strategy:
- Build standard YOLOWorldDetector
- Load YOLO-World pretrain weights (baseline)
- OR: load MAE pretrain backbone + YOLO-World neck/head
- Use reparameterize() to encode text embeddings once
- Evaluate on LVIS minival using bbox_head.predict() directly
"""
import sys, os, time, json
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
from mmdet.evaluation import LVISMetric
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmyolo.registry import MODELS
from yolo_world.utils.runner_safe_log_env import apply_safe_log_env_patch

os.environ.setdefault('RANK', '0')
os.environ.setdefault('WORLD_SIZE', '1')
os.environ.setdefault('LOCAL_RANK', '0')
os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
os.environ.setdefault('MASTER_PORT', '29514')


def build_detector(use_mae_backbone=False, label=""):
    print("\nBuilding %s..." % label)
    LOCAL_CLIP = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'

    cfg = Config.fromfile(
        str(WORKSPACE_CODE / 'YOLO-World'/configs/pretrain/'
        'yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py')
    cfg.model.backbone.text_model.model_name = LOCAL_CLIP
    cfg.model.backbone.text_model.frozen_modules = ['all']
    cfg.model.bbox_head.head_module.type = 'YOLOWorldHeadModule'

    init_default_scope('mmyolo')
    model = MODELS.build(cfg.model)

    if use_mae_backbone:
        mae_ckpt = "work_dirs/mae_pretrain_v2l_obj365/iter_239000.pth"
        cfg2 = Config.fromfile("configs/pretrain/mae_pretrain_v2_l_obj365.py")
        cfg2.model.backbone.text_model.frozen_modules = ['all']
        mae_model = MODELS.build(cfg2.model)
        mae_full = torch.load(mae_ckpt, map_location='cpu', weights_only=False)
        mae_full_sd = mae_full.get('state_dict', mae_full)
        mae_model.load_state_dict(mae_full_sd, strict=False)
        mae_bb = mae_model.get_backbone_state_dict()
        print("  MAE backbone keys: %d" % len(mae_bb))

        yolo_path = (str(WORKSPACE_CODE / 'YOLO-World'/weights/'
                     'yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth')
        yolo_sd = torch.load(yolo_path, map_location='cpu', weights_only=False)
        yolo_sd = yolo_sd.get('state_dict', yolo_sd)

        combined = {}
        for k, v in yolo_sd.items():
            if 'backbone' in k:
                bb_key = k.replace('backbone.', '')
                if bb_key in mae_bb:
                    combined[k] = mae_bb[bb_key]
                else:
                    combined[k] = v
            else:
                combined[k] = v

        r = model.load_state_dict(combined, strict=False)
    else:
        yolo_path = (str(WORKSPACE_CODE / 'YOLO-World'/weights/'
                     'yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth')
        yolo_sd = torch.load(yolo_path, map_location='cpu', weights_only=False)
        yolo_sd = yolo_sd.get('state_dict', yolo_sd)
        r = model.load_state_dict(yolo_sd, strict=False)

    print("  Loaded: missing=%d, unexpected=%d" % (
        len(r.missing_keys), len(r.unexpected_keys)))
    model = model.to('cuda').eval()
    return model


def normalize_input(inputs):
    """Normalize BGR uint8 image: BGR->RGB, subtract 114."""
    if inputs.dim() == 3:
        inputs = inputs.unsqueeze(0)
    inp = inputs.float()
    inp = inp[:, [2, 1, 0], :, :]
    inp = inp - 114.0
    return inp


def evaluate(model, label, num_images=500):
    print("\nEvaluating %s..." % label)

    with open(str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json') as f:
        class_texts = json.load(f)
    texts = [c[0] if isinstance(c, list) else c for c in class_texts]
    print("  Classes: %d" % len(texts))

    model.reparameterize([texts])
    # text_feats from reparameterize is (C, 512), expand to (B, C, 512)
    model.text_feats = model.text_feats.unsqueeze(0).expand(1, len(texts), -1)
    model.reparameterized = False
    model = model.to('cuda').eval()

    from mmengine.dataset import Compose
    pipeline = Compose([
        dict(type='LoadImageFromFile'),
        dict(type='YOLOv5KeepRatioResize', scale=(1280, 1280)),
        dict(type='LetterResize', scale=(1280, 1280),
             pad_val=dict(img=114), allow_scale_up=False),
        dict(type='LoadAnnotations', with_bbox=True, _scope_='mmdet'),
        dict(type='mmdet.PackDetInputs',
             meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                        'scale_factor', 'pad_param', 'texts'))
    ])

    ann_path = 'workspace/data/Train_dataset/LVIS/lvis_v1_minival_inserted_image_name.json'
    with open(ann_path) as f:
        ann_data = json.load(f)
    img_root = 'workspace/data/Train_dataset/LVIS'
    img_infos = {}
    for img in ann_data['images']:
        img_infos[img['id']] = os.path.join(img_root, img['file_name'])

    img_ids = sorted(img_infos.keys())[:num_images]
    print("  Images: %d" % len(img_ids))

    lvis_metric = LVISMetric(ann_file=ann_path, metric='bbox', classwise=True)

    results_list = []
    times = []
    count = 0
    total_dets = 0

    for img_id in img_ids:
        img_path = img_infos[img_id]
        if not os.path.exists(img_path):
            continue

        start = time.time()
        try:
            data = dict(img_path=img_path, texts=[texts])
            data = pipeline(data)
            inputs_raw = data['inputs']
            data_sample = data['data_samples']

            inputs = normalize_input(inputs_raw).cuda()

            with torch.no_grad():
                neck_out, txt_feats = model.extract_feat(inputs, None)

                # Debug: check txt_feats shape
                if count < 1:
                    print("  DEBUG: inputs.shape=%s" % (inputs.shape,))
                    print("  DEBUG: txt_feats=%s" % (type(txt_feats),))
                    if txt_feats is not None:
                        print("  DEBUG: txt_feats.shape=%s" % (txt_feats.shape,))
                        print("  DEBUG: neck_out[0].shape=%s" % (neck_out[0].shape,))

                # Ensure txt_feats is (B, C, 512)
                if txt_feats is None:
                    raise RuntimeError("extract_feat returned None txt_feats")
                if txt_feats.dim() == 2:
                    txt_feats = txt_feats.unsqueeze(0).expand(inputs.shape[0], -1, -1)
                elif txt_feats.dim() == 3 and txt_feats.shape[0] == 1:
                    txt_feats = txt_feats.expand(inputs.shape[0], -1, -1)

                model.bbox_head.num_classes = len(texts)
                bbox_results = model.bbox_head.predict(
                    neck_out, txt_feats, [data_sample], rescale=True)

            elapsed = time.time() - start
            times.append(elapsed)

            if bbox_results and len(bbox_results) > 0:
                sample = bbox_results[0]
                if hasattr(sample, 'pred_instances'):
                    inst = sample.pred_instances
                    if hasattr(inst, 'bboxes') and len(inst.bboxes) > 0:
                        bboxes = inst.bboxes.cpu().numpy()
                        scores = inst.scores.cpu().numpy()
                        labels_arr = inst.labels.cpu().numpy()
                        total_dets += len(bboxes)
                        for i in range(len(bboxes)):
                            x1, y1, x2, y2 = bboxes[i]
                            results_list.append({
                                'image_id': int(img_id),
                                'category_id': int(labels_arr[i] + 1),
                                'bbox': [float(x1), float(y1),
                                         float(x2 - x1), float(y2 - y1)],
                                'score': float(scores[i]),
                            })

            count += 1
            if count % 100 == 0:
                t = np.mean(times[-100:]) * 1000
                print("  %d/%d: %d dets, %.0fms/img" % (
                    count, len(img_ids), total_dets, t))

        except Exception as e:
            times.append(time.time() - start)
            if count < 3:
                import traceback
                traceback.print_exc()
            continue

    t_avg = np.mean(times) * 1000 if times else 0
    print("  Done: %d imgs, %d dets, %.0fms/img" % (
        count, total_dets, t_avg))

    if results_list:
        lvis_metric.process([], results_list)
        return lvis_metric.compute_metrics(lvis_metric.results)
    return {}


def main():
    apply_safe_log_env_patch()

    model_base = build_detector(use_mae_backbone=False, label="YOLO-World baseline")
    results_base = evaluate(model_base, "YOLO-World baseline", num_images=500)

    model_mae = build_detector(use_mae_backbone=True, label="MAE-OVD")
    results_mae = evaluate(model_mae, "MAE-OVD", num_images=500)

    print("\n" + "=" * 70)
    print("LVIS MINIVAL mAP COMPARISON (500 images)")
    print("=" * 70)
    keys = ['bbox_mAP', 'bbox_mAP_50', 'bbox_mAP_75',
            'bbox_mAP_r', 'bbox_mAP_c', 'bbox_mAP_f']
    print("%-20s %12s %12s %10s" % ("Metric", "YOLO-World", "MAE-OVD", "Diff"))
    print("-" * 60)
    for k in keys:
        v_b = results_base.get(k, 0.0)
        v_m = results_mae.get(k, 0.0)
        diff = v_m - v_b
        sign = '+' if diff >= 0 else ''
        print("%-20s %10.4f %10.4f %s%.6f" % (k, v_b, v_m, sign, diff))
    print("-" * 60)
    for k in sorted(results_base.keys()):
        if k not in keys and isinstance(results_base[k], (int, float)):
            v_b = results_base.get(k, 0.0)
            v_m = results_mae.get(k, 0.0)
            print("%-20s %10.4f %10.4f" % (k, v_b, v_m))


if __name__ == "__main__":
    main()
