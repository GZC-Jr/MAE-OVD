"""Evaluate a compact-vocabulary Anti-UAV Tessera-PAN checkpoint."""

_base_ = './tessera_pan_anti_uav_detection_v1.py'

model = dict(
    num_train_classes=5,
    num_test_classes=5,
    bbox_head=dict(head_module=dict(num_classes=5)),
    train_cfg=dict(assigner=dict(num_classes=5)))

evaluation_protocol = dict(
    adaptation='compact-vocabulary v3 checkpoint evaluation',
    online_training_classes=5,
    test_classes=5,
)

work_dir = './work_dirs/uav_ovd/anti_uav_large_scale_tessera_pan_lvis_v3'
