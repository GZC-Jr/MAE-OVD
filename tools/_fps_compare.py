"""Compare YOLO-World vs MAE-OVD checkpoints using FPS mode test."""
"""Reference: tools/test.py lines 89-118 uses model._forward directly."""
import sys
import os
import time
import torch
import copy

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

    cfg = Config.fromfile("configs/test/_smoke_subset_test.py")
    cfg.load_from = ckpt_path
    cfg.work_dir = f"work_dirs/_fps_test_{label}"

    runner = Runner.from_cfg(cfg)
    model = runner.model.cuda().eval()

    fps_dataloader_cfg = copy.deepcopy(cfg.test_dataloader)
    fps_dataloader_cfg['num_workers'] = 0
    fps_dataloader_cfg['batch_size'] = 1
    fps_dataloader_cfg['persistent_workers'] = False
    fps_loader = runner.build_dataloader(fps_dataloader_cfg)

    num_warmup = 3
    pure_inf_time = 0.0
    count = 0
    max_iter = 20

    print(f"Running FPS benchmark for {label}...")

    for i, data in enumerate(fps_loader):
        if count >= max_iter:
            break
        with torch.no_grad():
            data = model.data_preprocessor(data, False)
        batch_inputs = data['inputs']
        batch_data_samples = data['data_samples']
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            model._forward(batch_inputs, batch_data_samples)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if i >= num_warmup:
            pure_inf_time += elapsed
            count += 1

    n = max(1, count)
    fps = n / pure_inf_time
    print(f"FPS (forward only): {fps:.1f} img/s, "
          f"{1000.0 / fps:.1f} ms/img (batch=1, {n} iters)")


if __name__ == "__main__":
    main()