"""Debug: check if the model correctly classifies different classes."""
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


def test_classification():
    """Test if the model can correctly classify different text classes."""
    LOCAL_CLIP = str(WORKSPACE_CODE / 'MAE-OVD'/third_party/openai/clip-vit-base-patch32'

    # Build model
    cfg = Config.fromfile(
        str(WORKSPACE_CODE / 'YOLO-World'/configs/pretrain/'
        'yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py')
    cfg.model.backbone.text_model.model_name = LOCAL_CLIP
    cfg.model.backbone.text_model.frozen_modules = ['all']

    init_default_scope('mmyolo')
    model = MODELS.build(cfg.model)

    # Load MAE-OVD checkpoint
    ckpt_path = 'work_dirs/mae_pretrain_v2l_obj365/backbone_extracted/iter_245000.pth'
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = ckpt.get('state_dict', ckpt)
    r = model.load_state_dict(sd, strict=False)
    print("Loaded: missing=%d, unexpected=%d" % (len(r.missing_keys), len(r.unexpected_keys)))

    model = model.to('cuda').eval()

    # LVIS texts
    with open(str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json') as f:
        class_texts = json.load(f)
    texts = [c[0] if isinstance(c, list) else c for c in class_texts]
    print(f"\nTotal classes: {len(texts)}")
    print(f"First 5 classes: {texts[:5]}")

    # Reparameterize with all texts
    model.reparameterize([texts])

    # Check the text_feats shape
    print(f"\nmodel.text_feats shape: {model.text_feats.shape}")
    print(f"Expected: ({len(texts)}, 512)")

    # Load one image and run inference
    from mmengine.dataset import Compose
    pipeline = Compose([
        dict(type='LoadImageFromFile'),
        dict(type='YOLOv5KeepRatioResize', scale=(640, 640)),
        dict(type='LetterResize', scale=(640, 640),
             pad_val=dict(img=114), allow_scale_up=False),
        dict(type='mmdet.PackDetInputs',
             meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                        'scale_factor', 'pad_param'))
    ])

    img_path = 'workspace/data/Train_dataset/LVIS/images/sweater.jpg'
    if not os.path.exists(img_path):
        # Find any existing image
        ann_path = 'workspace/data/Train_dataset/LVIS/lvis_v1_minival_inserted_image_name.json'
        with open(ann_path) as f:
            ann_data = json.load(f)
        img_root = 'workspace/data/Train_dataset/LVIS'
        for img in ann_data['images'][:100]:
            p = os.path.join(img_root, img['file_name'])
            if os.path.exists(p):
                img_path = p
                break

    print(f"\nUsing image: {img_path}")

    data = pipeline(dict(img_path=img_path))
    inputs = data['inputs'].unsqueeze(0).cuda().float()
    # BGR->RGB and subtract 114
    inputs = inputs[:, [2, 1, 0], :, :] - 114.0
    data_samples = [data['data_samples']]

    with torch.no_grad():
        results = model.predict(inputs, data_samples, rescale=True)

    if results:
        r = results[0]
        print(f"\nResults:")
        print(f"  pred_instances: {r.pred_instances}")
        if hasattr(r.pred_instances, 'bboxes') and len(r.pred_instances.bboxes) > 0:
            scores = r.pred_instances.scores.cpu().numpy()
            labels = r.pred_instances.labels.cpu().numpy()
            print(f"  Num detections: {len(scores)}")
            print(f"  Score range: {scores.min():.3f} - {scores.max():.3f}")
            print(f"  Label range: {labels.min()} - {labels.max()}")
            print(f"  Unique labels: {np.unique(labels)}")

            # Show top 5 detections with class names
            top_idx = np.argsort(scores)[::-1][:5]
            for idx in top_idx:
                cls_id = labels[idx]
                cls_name = texts[cls_id] if cls_id < len(texts) else 'unknown'
                print(f"    [{cls_id}] {cls_name[:30]:30s} score={scores[idx]:.3f}")
        else:
            print("  No detections")


if __name__ == "__main__":
    apply_safe_log_env_patch()
    test_classification()
