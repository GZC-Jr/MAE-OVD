"""High-resolution evaluation contract for the WebUAV dense50 run."""

_base_ = './tessera_pan_webuav_detection_high_entity_test_v4.py'

work_dir = './work_dirs/uav_ovd/webuav_large_scale_tessera_pan_lvis_v5_dense50'

evaluation_protocol = dict(
    adaptation='high-resolution canonical-prompt v5 dense50 evaluation',
    initialization=(
        '/mnt/sdc/V4R/GZC/workspace/code/MAE-OVD/work_dirs/'
        'tessera_pan_lvis_small_finetune_v2/iter_500.pth'),
    initialization_sha256=(
        '8aa5771cfc0305e26c7dc73202d599be048eb4a2335d6be9bb365d114615f6d5'),
    online_training_classes=18,
    test_classes=12,
    input_resolution=(2048, 2048),
    test_split='sequence-disjoint WebUAV high-confidence Test conversion v1',
)
