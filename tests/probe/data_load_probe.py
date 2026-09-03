"""Dry-run probe: load LVIS train + Obj365 train with mmyolo pipelines
to confirm both datasets can be wrapped into a ConcatDataset, fed through
RandomLoadText, and produce batches compatible with the MAE-OVD v7 cfg.

This is the gating check before proposing "use Obj365 + LVIS train as a
replacement for the missing Flickr + MixedGrounding in v8".

We do NOT spin up DDP or the full Trainer. We build the datasets by hand
with the exact same configs the training script uses, then iterate over
a few samples from each.
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from typing import Any, Dict

# Project paths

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
YW = str(WORKSPACE_CODE / 'YOLO-World''
os.environ['PYTHONPATH'] = (
    f'{ROOT}:{YW}:{YW}/third_party/mmyolo:{YW}/third_party/mmdet')


def setup() -> Dict[str, Any]:
    import mmengine  # noqa
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmyolo.registry import DATASETS
    from mmdet.registry import TRANSFORMS as PIPELINES
    from yolo_world.datasets import (  # noqa: F401  registers custom datasets
        yolov5_obj365v1, yolov5_lvis, yolov5_mixed_grounding,
    )
    init_default_scope('mmyolo')
    return {'Config': Config, 'DATASETS': DATASETS, 'PIPELINES': PIPELINES}


def build_pipeline(PIPELINES, mode: str = 'lvis'):
    """The training-mode pipeline used in v7 cfg, adapted for either dataset."""
    # We re-use exactly the obj365 training pipeline from v7 but switch the
    # class_text_path & num_neg_samples at runtime.
    if mode == 'lvis':
        text_path = str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json'
        num_neg = (1203, 1203)
        max_n = 80
    elif mode == 'obj365':
        text_path = str(WORKSPACE_CODE / 'YOLO-World'/data/texts/obj365v1_class_texts.json'
        num_neg = (80, 80)
        max_n = 80
    elif mode == 'obj365_1203':
        text_path = str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json'
        # We use obj365 images but LVIS negative pool — this is the interesting
        # cross-mix test for text alignment.
        num_neg = (1203, 1203)
        max_n = 80
    else:
        raise ValueError(mode)

    return [
        dict(type='LoadImageFromFile'),
        dict(type='LoadAnnotations', with_bbox=True),
        dict(scale=(640, 640), type='YOLOv5KeepRatioResize'),
        dict(allow_scale_up=False,
             pad_val=dict(img=114),
             scale=(640, 640),
             type='LetterResize'),
        dict(scale=(320, 320), type='YOLOv5KeepRatioResize'),
        dict(allow_scale_up=False,
             pad_val=dict(img=114),
             scale=(320, 320),
             type='LetterResize'),
        dict(scale=(960, 960), type='YOLOv5KeepRatioResize'),
        dict(allow_scale_up=False,
             pad_val=dict(img=114),
             scale=(960, 960),
             type='LetterResize'),
        dict(max_num_samples=max_n,
             num_neg_samples=num_neg,
             padding_to_max=True,
             padding_value='',
             text_path=text_path,
             type='RandomLoadText'),
    ]


def build_dataset(DATASETS, mode: str, ann_file: str, data_root: str,
                  data_prefix: str, pipeline):
    """Build a single dataset using the v7 MultiModalDataset wrapper pattern."""
    if mode == 'obj365':
        inner = dict(type='YOLOv5Objects365V1Dataset',
                     data_root=data_root,
                     ann_file=ann_file,
                     data_prefix=dict(img=data_prefix),
                     filter_cfg=dict(filter_empty_gt=False, min_size=16))
    elif mode == 'lvis':
        inner = dict(type='YOLOv5LVISV1Dataset',
                     data_root=data_root,
                     ann_file=ann_file,
                     data_prefix=dict(img=data_prefix),
                     filter_cfg=dict(filter_empty_gt=False, min_size=16))
    else:
        raise ValueError(mode)

    return DATASETS.build(
        dict(type='MultiModalDataset',
             class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json',
             dataset=inner,
             pipeline=pipeline))


def main():
    s = setup()
    Config = s['Config']
    DATASETS = s['DATASETS']
    PIPELINES = s['PIPELINES']

    # 1) Obj365 (the one v7 already loads successfully)
    print('=== building obj365 train (50k subset) ===')
    obj365_pl = build_pipeline(PIPELINES, 'obj365')
    obj365_ds = build_dataset(
        DATASETS, 'obj365',
        ann_file='annotations/annotations.json',
        data_root=str(WORKSPACE_CODE / 'MAE-OVD'/data/obj365_50k_subset',
        data_prefix='',
        pipeline=obj365_pl)
    print(f'  len={len(obj365_ds)}  classes(head 3)={obj365_ds.dataset.metainfo["classes"][:3]}')
    sample0 = obj365_ds[0]
    print(f'  sample0 keys: {list(sample0.keys())}')
    print(f'  sample0 texts len: {len(sample0["texts"])}  head: {sample0["texts"][:3]}')
    print(f'  sample0 gt_bboxes_labels shape: {sample0["gt_bboxes_labels"].shape}  '
          f'unique={sorted(set(sample0["gt_bboxes_labels"].tolist()))[:5]}')

    # 2) LVIS train (full 100k, full 1203 classes)
    print()
    print('=== building lvis train (full, 1203 classes) ===')
    lvis_pl = build_pipeline(PIPELINES, 'lvis')
    lvis_ds = build_dataset(
        DATASETS, 'lvis',
        ann_file='annotations/lvis_v1_train.json',
        # mmdet's LVISV1Dataset rewrites coco_url -> 'train2017/<id>.jpg'
        # so data_root must point to the directory that contains train2017/
        data_root='workspace/data/Train_dataset/LVIS',
        data_prefix='',
        pipeline=lvis_pl)
    print(f'  len={len(lvis_ds)}  classes_count={len(lvis_ds.dataset.metainfo["classes"])}')
    print(f'  classes(head 3)={lvis_ds.dataset.metainfo["classes"][:3]}')
    sample1 = lvis_ds[0]
    print(f'  sample0 keys: {list(sample1.keys())}')
    print(f'  sample0 texts len: {len(sample1["texts"])}  head: {sample1["texts"][:3]}')
    print(f'  sample0 gt_bboxes_labels shape: {sample1["gt_bboxes_labels"].shape}  '
          f'unique={sorted(set(sample1["gt_bboxes_labels"].tolist()))[:5]}')

    # 3) ConcatDataset mix — exactly what v8 would do
    from torch.utils.data import ConcatDataset
    mix = ConcatDataset([obj365_ds, lvis_ds])
    print()
    print(f'=== ConcatDataset [obj365 + lvis] len={len(mix)} ===')
    # Check that samples around the boundary are from different sources
    s_a = mix[0]
    s_b = mix[len(obj365_ds)]  # first lvis
    print(f'  mix[0]              texts[:3]={s_a["texts"][:3]}')
    print(f'  mix[{len(obj365_ds)}]          texts[:3]={s_b["texts"][:3]}')

    # 4) Confirm the obj365 annotations actually use the same category IDs as
    #    the LVIS classes where they overlap (so that we can later mix them
    #    under a single 1203-dim cls_contrasts head without label collisions).
    print()
    print('=== overlap check: obj365 category_ids vs LVIS classes ===')
    obj365_ann = json.load(open(str(WORKSPACE_CODE / 'MAE-OVD'/data/obj365_50k_subset/annotations/annotations.json'))
    obj365_cat_ids = sorted({c['id'] for c in obj365_ann['categories']})
    obj365_cat_names = {c['id']: c['name'].lower().replace(' ', '_').replace('/', '_')
                        for c in obj365_ann['categories']}
    print(f'  obj365 ncat = {len(obj365_cat_ids)}')

    lvis_ann = json.load(open('workspace/data/Train_dataset/LVIS/annotations/lvis_v1_train.json'))
    lvis_cat_ids = sorted({c['id'] for c in lvis_ann['categories']})
    lvis_cat_names = {c['id']: c['name'].lower() for c in lvis_ann['categories']}
    print(f'  lvis  ncat = {len(lvis_cat_ids)}')

    # Are they on the SAME id-space?  Or do we have to remap?
    obj365_names_set = set(obj365_cat_names.values())
    lvis_names_set = set(lvis_cat_names.values())
    overlap = obj365_names_set & lvis_names_set
    print(f'  name overlap (case/sep-normalized): {len(overlap)} / 365')
    print(f'  obj365 ids range: {obj365_cat_ids[0]}..{obj365_cat_ids[-1]}')
    print(f'  lvis  ids range: {lvis_cat_ids[0]}..{lvis_cat_ids[-1]}')

    # Look for the trickiest question: do obj365 and lvis share label-id
    # *values* (e.g. "person" might be id 1 in both)?  If yes and we mix
    # them under a single ConcatDataset, the cls_contrasts head needs to be
    # careful.
    print()
    print('=== name->id first 5 in each ===')
    for nm in sorted(overlap)[:8] if overlap else []:
        oid = next(k for k, v in obj365_cat_names.items() if v == nm)
        lid = next(k for k, v in lvis_cat_names.items() if v == nm)
        print(f'  {nm!r:<35}  obj365 id={oid:5d}  lvis id={lid:5d}')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)