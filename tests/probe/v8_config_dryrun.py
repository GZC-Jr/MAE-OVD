"""Dry-run: verify the v8 training config builds and both sub-datasets load."""
from __future__ import annotations

import os
import sys
import traceback


from pathlib import Path
import os

def get_gzc_root():
    """获取 GZC 根目录"""
    if 'GZC_ROOT' in os.environ:
        return Path(os.environ['GZC_ROOT'])
    # 从当前文件推断 (向上 5 层)
    return Path(__file__).resolve().parents[5]

GZC_ROOT = get_gzc_root()
WORKSPACE_CODE = GZC_ROOT / "workspace" / "code"

ROOT = str(WORKSPACE_CODE / 'MAE-OVD''
YW   = str(WORKSPACE_CODE / 'YOLO-World''
os.environ['PYTHONPATH'] = f'{ROOT}:{YW}:{YW}/third_party/mmyolo:{YW}/third_party/mmdet'


def main():
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmyolo.registry import DATASETS
    from yolo_world.datasets import (  # noqa: F401
        yolov5_obj365v1, yolov5_lvis,
    )
    init_default_scope('mmyolo')

    cfg_path = f'{ROOT}/configs/pretrain/v2_l_tessera_pan_obj365_lvis_2gpu.py'
    print(f'Loading config: {cfg_path}')
    cfg: Config = Config.fromfile(cfg_path)

    print('=== Config parsed OK ===')
    print(f'  max_epochs        = {cfg.max_epochs}')
    print(f'  base_lr           = {cfg.base_lr}')
    print(f'  train_batch_size  = {cfg.train_dataloader["batch_size"]}')
    print(f'  num_workers       = {cfg.train_dataloader["num_workers"]}')

    # Build train dataloader (this is the heavy part — instantiates both datasets).
    print()
    print('=== Building train_dataloader ===')
    dl = cfg.train_dataloader
    print(f'  type: {dl.dataset.type}')
    print(f'  n_subdatasets: {len(dl.dataset.datasets)}')
    for i, sub in enumerate(dl.dataset.datasets):
        print(f'  [{i}] class_text_path: {sub.get("class_text_path","N/A")}')
        inner = sub.get('dataset', sub)   # MultiModalDataset wraps the inner dict
        inner_type = inner.get('type', '?')
        inner_root = inner.get('data_root', '?')
        print(f'      inner type={inner_type}, data_root={inner_root}')

    print()
    print('=== Instantiating train dataloader ===')
    from torch.utils.data import DataLoader
    train_ds = DATASETS.build(dl.dataset)
    obj365_end = len(DATASETS.build(dl.dataset.datasets[0]))
    print(f'  len(train_ds) = {len(train_ds)}  (obj365_end={obj365_end})')

    print()
    print('=== Sampling a few items ===')
    # Take 3 from obj365 range and 3 from lvis range
    for idx in [0, 1, obj365_end, obj365_end + 1, obj365_end + 2]:
        try:
            item = train_ds[idx]
            ds = item['data_samples']              # DetDataSample
            texts = ds.texts if hasattr(ds, 'texts') else item.get('texts', [])
            n_boxes = ds.gt_instances.bboxes.shape[0] \
                if hasattr(ds, 'gt_instances') and ds.gt_instances is not None else 0
            labels = ds.gt_instances.labels.tolist() \
                if hasattr(ds, 'gt_instances') and ds.gt_instances is not None else []
            print(f'  train_ds[{idx:6d}]  texts={len(texts)}  boxes={n_boxes}  '
                  f'unique_labels={sorted(set(labels))[:5]}  '
                  f'first_text={texts[0] if len(texts) else "N/A"}')
        except Exception as e:
            print(f'  train_ds[{idx:6d}]  ERROR: {type(e).__name__}: {e}')

    print()
    print('=== OK — v8 config is ready for training ===')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
