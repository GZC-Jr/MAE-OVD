"""TesseraPAN arm for stable, fixed-budget LVIS replacement fine-tuning."""

_base_ = './_lvis_replacement_frozen_common.py'

custom_imports = dict(
    imports=[
        'yolo_world',
        'maeovd.models.necks.tessera_pan',
        'maeovd.engine_hooks.freeze_batch_norm',
        'maeovd.engine_hooks.tessera_trainability',
    ],
    allow_failed_imports=False)

model = dict(
    neck=dict(
        _delete_=True,
        type='TesseraPAN',
        in_channels=[256, 512, 512],
        out_channels=[256, 512, 512],
        guide_channels=512,
        embed_channels=[128, 256, 256],
        num_heads=[4, 8, 8],
        deepen_factor=1.0,
        widen_factor=1.0,
        num_csp_blocks=3,
        num_anchors=8,
        pool_sizes=(5, 3, 2),
        tia_embed=256,
        tia_num_heads=8,
        num_text_layers=1,
        txt_num_heads=4,
        vlg_residual_mode='attention_gated',
        vlg_residual_gain=0.1,
        block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv'),
        norm_cfg=dict(type='BN', eps=0.001, momentum=0.03),
        act_cfg=dict(type='SiLU', inplace=True)))

# These are the same 115 Tessera-owned tensors as the Objects365 arm. Broad
# matches such as ``out_proj`` are intentionally absent because they would
# make inherited detector tensors trainable.
optim_wrapper = dict(
    paramwise_cfg=dict(
        custom_keys={
            'toa_sag': dict(lr_mult=_base_.tessera_lr_mult),
            'cmb_reduce': dict(lr_mult=_base_.tessera_lr_mult),
            'tessera_text_anchor': dict(lr_mult=_base_.tessera_lr_mult),
            'neck.fuse_td_blocks.0.txt_in': dict(
                lr_mult=_base_.tessera_lr_mult),
            'neck.fuse_td_blocks.0.txt_blocks': dict(
                lr_mult=_base_.tessera_lr_mult),
            'neck.fuse_td_blocks.0.out_proj': dict(
                lr_mult=_base_.tessera_lr_mult),
            'neck.fuse_td_blocks.1.txt_in': dict(
                lr_mult=_base_.tessera_lr_mult),
            'neck.fuse_td_blocks.1.txt_blocks': dict(
                lr_mult=_base_.tessera_lr_mult),
            'neck.fuse_td_blocks.1.out_proj': dict(
                lr_mult=_base_.tessera_lr_mult),
            'neck.fuse_bu_blocks.0.txt_in': dict(
                lr_mult=_base_.tessera_lr_mult),
            'neck.fuse_bu_blocks.0.txt_blocks': dict(
                lr_mult=_base_.tessera_lr_mult),
            'neck.fuse_bu_blocks.0.out_proj': dict(
                lr_mult=_base_.tessera_lr_mult),
            'neck.fuse_bu_blocks.1.txt_in': dict(
                lr_mult=_base_.tessera_lr_mult),
            'neck.fuse_bu_blocks.1.txt_blocks': dict(
                lr_mult=_base_.tessera_lr_mult),
            'neck.fuse_bu_blocks.1.out_proj': dict(
                lr_mult=_base_.tessera_lr_mult),
        }))

custom_hooks = [
    dict(
        type='FreezeBatchNormStatsHook',
        output_file='batch_norm_freeze.json',
        fail_on_changed=True),
    dict(
        type='TesseraTrainabilityHook',
        output_file='tessera_trainability.json',
        fail_on_inactive=True),
]

work_dir = './work_dirs/tessera_pan_replacement_final/lvis/seed_3407/tessera_pan'
