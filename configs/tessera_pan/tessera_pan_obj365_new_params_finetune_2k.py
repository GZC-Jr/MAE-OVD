"""Recover RepVL-PAN quality by tuning only Tessera-owned parameters.

The official YOLO-World v2-L checkpoint is the strict, output-equivalent
starting point. All 848 inherited tensors, the classifier contrast path, and
BatchNorm running statistics stay frozen. Only the 115 tensors owned by
ToA-SAG, CMB, VLG-CSP, and TIA receive a non-zero learning rate.

The reusable development2 split is evaluated every 250 iterations for model
selection. The reserved audit3 split is intentionally absent from this
configuration and must only be used once after the candidate is locked.
"""

_base_ = './tessera_pan_obj365_replacement_frozen_10k.py'

max_iters = 2000
validation_interval = 250

recovery_protocol = {
    'schema_version': 1,
    'status': 'development_tuning',
    'objective': 'recover_official_repvl_quality_with_tessera_new_params_only',
    'initialization': 'official_yolo_world_v2_l_obj365v1_checkpoint',
    'train_dataset': 'complete_local_objects365_v1_train',
    'trainable_tensors': '115_tessera_owned_tensors_only',
    'inherited_tensors': 'all_848_frozen',
    'classifier_contrasts': 'frozen',
    'batch_norm_stats': 'frozen_and_audited',
    'max_iters': max_iters,
    'validation_interval': validation_interval,
    'model_selection_split': 'development2',
    'final_audit_split': 'audit3_reserved_outside_this_config',
    'base_lr': 1e-4,
    'tessera_lr_mult': 0.01,
    'effective_tessera_lr': 1e-6,
    'seed': 3407,
}

# Keep the exact official detector/classifier state. Specific Tessera-owned
# keys are longer than ``neck`` and therefore receive the only non-zero LR.
optim_wrapper = {
    'paramwise_cfg': {
        'custom_keys': {
            'backbone': {'lr_mult': 0.0},
            'neck': {'lr_mult': 0.0},
            'bbox_head': {'lr_mult': 0.0},
            'logit_scale': {'lr_mult': 0.0, 'decay_mult': 0.0},
            'cls_contrasts': {'lr_mult': 0.0, 'decay_mult': 0.0},
            'toa_sag': {'lr_mult': 0.01},
            'cmb_reduce': {'lr_mult': 0.01},
            'tessera_text_anchor': {'lr_mult': 0.01},
            'neck.fuse_td_blocks.0.txt_in': {'lr_mult': 0.01},
            'neck.fuse_td_blocks.0.txt_blocks': {'lr_mult': 0.01},
            'neck.fuse_td_blocks.0.out_proj': {'lr_mult': 0.01},
            'neck.fuse_td_blocks.1.txt_in': {'lr_mult': 0.01},
            'neck.fuse_td_blocks.1.txt_blocks': {'lr_mult': 0.01},
            'neck.fuse_td_blocks.1.out_proj': {'lr_mult': 0.01},
            'neck.fuse_bu_blocks.0.txt_in': {'lr_mult': 0.01},
            'neck.fuse_bu_blocks.0.txt_blocks': {'lr_mult': 0.01},
            'neck.fuse_bu_blocks.0.out_proj': {'lr_mult': 0.01},
            'neck.fuse_bu_blocks.1.txt_in': {'lr_mult': 0.01},
            'neck.fuse_bu_blocks.1.txt_blocks': {'lr_mult': 0.01},
            'neck.fuse_bu_blocks.1.out_proj': {'lr_mult': 0.01},
        },
    },
}

# A constant 1e-6 effective LR already produced finite gradients for all four
# modules in the 100-iteration probe. Avoid an epoch-derived warmup on the
# approximately 600k-image training set.
param_scheduler = []

train_cfg = {
    'max_iters': max_iters,
    'val_interval': validation_interval,
}
val_dataloader = {
    '_delete_': True,
    'batch_size': _base_.test_dataloader.batch_size,
    'num_workers': _base_.test_dataloader.num_workers,
    'persistent_workers': _base_.test_dataloader.persistent_workers,
    'drop_last': _base_.test_dataloader.drop_last,
    'sampler': _base_.test_dataloader.sampler,
    'dataset': _base_.test_dataloader.dataset,
}
val_evaluator = {
    '_delete_': True,
    'type': _base_.test_evaluator.type,
    'ann_file': _base_.test_evaluator.ann_file,
    'metric': _base_.test_evaluator.metric,
    'format_only': _base_.test_evaluator.format_only,
    'classwise': _base_.test_evaluator.classwise,
}
val_cfg = {'_delete_': True, 'type': 'ValLoop'}

default_hooks = {
    'checkpoint': {
        'interval': validation_interval,
        'max_keep_ckpts': 8,
        'save_last': True,
        'save_best': 'coco/bbox_mAP',
        'rule': 'greater',
    },
}

work_dir = './work_dirs/tessera_pan_finetune_recovery/train_new_params_2k'
