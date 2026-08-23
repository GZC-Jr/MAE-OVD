"""TesseraPAN arm for the paired Objects365 smoke protocol."""

_base_ = './_obj365_smoke_common.py'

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
        # Preserve the first smoke arm exactly for audit/reproduction. The
        # corrected gated candidate lives in the vlg_gate child config.
        vlg_residual_mode='additive',
        vlg_residual_gain=1.0,
        block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv'),
        norm_cfg=dict(type='BN', eps=0.001, momentum=0.03),
        act_cfg=dict(type='SiLU', inplace=True)))

# Override the frozen ``neck`` group only for Tessera-specific subtrees.
optim_wrapper = dict(
    paramwise_cfg=dict(
        custom_keys=dict(
            toa_sag=dict(lr_mult=0.01, decay_mult=0.0),
            cmb_reduce=dict(lr_mult=0.01),
            tessera_text_anchor=dict(lr_mult=0.01),
            txt_in=dict(lr_mult=0.01),
            txt_blocks=dict(lr_mult=0.01),
            out_proj=dict(lr_mult=0.01))))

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

work_dir = './work_dirs/tessera_pan_smoke_v1val_1280/tessera_pan'
