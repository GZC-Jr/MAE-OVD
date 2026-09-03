"""Evaluation-only config for the fixed LVIS 512-image smoke subset."""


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

_base_ = './tessera_pan_lvis_replacement_frozen_10k.py'

repo_root = str(WORKSPACE_CODE / 'MAE-OVD''
lvis_subset_ann = (
    f'{repo_root}/data/tessera_pan_lvis_finetune/lvis_minival_512_seed3407.json')

test_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(dataset=dict(ann_file=lvis_subset_ann)))
test_evaluator = dict(ann_file=lvis_subset_ann)
val_dataloader = None
val_evaluator = None
val_cfg = None
test_cfg = dict(_delete_=True, type='TestLoop')
train_dataloader = None
train_cfg = None
optim_wrapper = None
param_scheduler = None
work_dir = './work_dirs/tessera_pan_lvis_small_eval'
