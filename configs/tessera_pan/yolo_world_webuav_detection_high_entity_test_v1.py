"""Official YOLO-World RepVL-PAN baseline for WebUAV evaluation."""

_base_ = './tessera_pan_webuav_detection_high_entity_test_v1.py'

official_checkpoint = (
    '/mnt/sdc/V4R/GZC/workspace/code/YOLO-World/weights/'
    'yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth')
official_checkpoint_sha256 = (
    '9babe3f6e2b73cd64f545b59de358fc7c47a85059cda9767f0a69f6bfae42d6d')
load_from = official_checkpoint
checkpoint = official_checkpoint

custom_imports = dict(
    imports=['yolo_world'],
    allow_failed_imports=False)

model = dict(
    neck=dict(
        _delete_=True,
        type='YOLOWorldPAFPN',
        in_channels=[256, 512, 512],
        out_channels=[256, 512, 512],
        guide_channels=512,
        embed_channels=[128, 256, 256],
        num_heads=[4, 8, 8],
        deepen_factor=1.0,
        widen_factor=1.0,
        num_csp_blocks=3,
        block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv'),
        norm_cfg=dict(type='BN', eps=0.001, momentum=0.03),
        act_cfg=dict(type='SiLU', inplace=True)))

train_dataloader = None
train_cfg = None
optim_wrapper = None
param_scheduler = None
val_dataloader = None
val_evaluator = None
val_cfg = None
test_cfg = dict(_delete_=True, type='TestLoop')
custom_hooks = []

evaluation_protocol = dict(
    baseline='official YOLO-World RepVL-PAN',
    initialization=official_checkpoint,
    initialization_sha256=official_checkpoint_sha256,
    architecture='YOLOWorldPAFPN / RepVL-PAN',
)
work_dir = './work_dirs/uav_ovd/webuav_repvl_baseline'
