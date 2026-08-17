"""Conservative 100-iteration calibration of Tessera-owned parameters."""

_base_ = './tessera_pan_obj365_new_params_finetune_2k.py'

max_iters = 100
validation_interval = 100

recovery_protocol = {
    'status': 'locked_conservative_calibration_candidate',
    'max_iters': max_iters,
    'validation_interval': validation_interval,
    'base_lr': 1e-5,
    'effective_tessera_lr': 1e-7,
    'selection_rationale': (
        'the 1e-6 new-parameter LR lost 0.006 AP by iter 250 while all '
        'inherited tensors remained exact; reduce the residual update tenfold'),
}

optim_wrapper = {
    'optimizer': {'lr': 1e-5},
}

train_cfg = {
    'max_iters': max_iters,
    'val_interval': validation_interval,
}
default_hooks = {
    'checkpoint': {
        'interval': validation_interval,
        'max_keep_ckpts': 1,
        'save_last': True,
        'save_best': 'coco/bbox_mAP',
        'rule': 'greater',
    },
}

work_dir = (
    './work_dirs/tessera_pan_finetune_recovery/'
    'calibration_new_params_lr1e-7_iter100')
