"""Evaluation-only config for the fixed LVIS 512-image smoke subset."""

_base_ = './tessera_pan_lvis_replacement_frozen_10k.py'

repo_root = '/mnt/sdc/V4R/GZC/workspace/code/MAE-OVD'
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
