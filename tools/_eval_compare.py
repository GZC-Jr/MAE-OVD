"""Compare YOLO-World vs MAE-OVD using model._forward (avoids predict bug)."""
import sys
import os
import time
import torch
import copy
import numpy as np
import json

sys.path.insert(0, '.')
sys.path.insert(0, 'third_party/mmyolo')

from mmyolo.utils.setup_env import register_all_modules
register_all_modules(init_default_scope=True)

import yolo_world  # noqa
import maeovd.models.necks.tessera_pan  # noqa

from mmengine.config import Config
from mmengine.runner import Runner
from yolo_world.utils.runner_safe_log_env import apply_safe_log_env_patch


def main():
    apply_safe_log_env_patch()
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else \
        "work_dirs/mae_pretrain_v2l_obj365/iter_42000.pth"
    label = sys.argv[2] if len(sys.argv) > 2 else "ckpt"
    num_imgs = int(sys.argv[3]) if len(sys.argv) > 3 else 30

    # Set dummy dist env
    os.environ.setdefault('RANK', '0')
    os.environ.setdefault('WORLD_SIZE', '1')
    os.environ.setdefault('LOCAL_RANK', '0')
    os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
    os.environ.setdefault('MASTER_PORT', '29500')

    cfg = Config.fromfile("configs/test/_smoke_subset_test.py")
    cfg.launcher = 'none'
    cfg.load_from = ckpt_path
    cfg.work_dir = f"work_dirs/_eval_{label}"

    runner = Runner.from_cfg(cfg)
    # Some mmengine versions return None for model.cuda()
    model = runner.model
    if model is None:
        # Force move manually
        from mmyolo.registry import MODELS
        model = MODELS.build(cfg.model)
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        sd = ckpt.get('state_dict', ckpt)
        result = model.load_state_dict(sd, strict=False)
        print(f"Loaded: Missing={len(result.missing_keys)}, "
              f"Unexpected={len(result.unexpected_keys)}")
    model = model.to('cuda')
    model.eval()

    fps_dataloader_cfg = copy.deepcopy(cfg.test_dataloader)
    fps_dataloader_cfg['num_workers'] = 0
    fps_dataloader_cfg['batch_size'] = 1
    fps_dataloader_cfg['persistent_workers'] = False
    fps_loader = runner.build_dataloader(fps_dataloader_cfg)

    num_warmup = 3
    pure_inf_time = 0.0
    count = 0
    max_iter = num_imgs

    all_scores = []
    all_dets = 0
    print(f"Evaluating {label}...")

    with torch.no_grad():
        for i, data in enumerate(fps_loader):
            if count >= max_iter:
                break
            data = model.data_preprocessor(data, False)
            batch_inputs = data['inputs']
            batch_data_samples = data['data_samples']

            torch.cuda.synchronize()
            start = time.perf_counter()
            try:
                img_feats = model._forward(batch_inputs, batch_data_samples)
                elapsed = time.perf_counter() - start
                success = True
            except Exception as e:
                elapsed = time.perf_counter() - start
                success = False
                if count < 3:
                    print(f"  Forward error: {e}")

            if i >= num_warmup:
                pure_inf_time += elapsed
                count += 1

                if success and isinstance(img_feats, (list, tuple)):
                    print(f"  Image {i+1}: forward OK, "
                          f"feats type: {type(img_feats).__name__}, "
                          f"len: {len(img_feats)}")
                else:
                    print(f"  Image {i+1}: forward FAILED")

    n = max(1, count)
    fps = n / pure_inf_time
    print(f"\n=== {label} ===")
    print(f"FPS: {fps:.1f} img/s, {1000.0 / fps:.1f} ms/img")
    print(f"Successful: {n}/{max_iter}")


if __name__ == "__main__":
    main()