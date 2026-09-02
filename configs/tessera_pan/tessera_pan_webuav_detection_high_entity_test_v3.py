"""Evaluate a compact-vocabulary WebUAV Tessera-PAN checkpoint.

The v3 training run uses an 18-way online head.  Keep that head contract in
the test model while allowing the test-local vocabulary to contain its 12
classes; ``YOLOWorldDetector.predict`` narrows the active logits to the
number of prompts in each test sample.
"""

_base_ = './tessera_pan_webuav_detection_high_entity_test_v1.py'

model = dict(
    num_train_classes=18,
    num_test_classes=12,
    bbox_head=dict(head_module=dict(num_classes=18)),
    train_cfg=dict(assigner=dict(num_classes=18)))

evaluation_protocol = dict(
    adaptation='compact-vocabulary v3 checkpoint evaluation',
    online_training_classes=18,
    test_classes=12,
)

work_dir = './work_dirs/uav_ovd/webuav_large_scale_tessera_pan_lvis_v3'
