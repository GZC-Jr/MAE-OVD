"""High-resolution evaluation contract for the Anti-UAV dense50 run."""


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

_base_ = './tessera_pan_anti_uav_detection_v4.py'

data_root = str(GZC_ROOT / 'workspace/data/UAVText-PTT/canonical/anti_uav_detection_dense50_v1')
test_ann = f'{data_root}/coco/instances_test.json'

work_dir = './work_dirs/uav_ovd/anti_uav_large_scale_tessera_pan_lvis_v5_dense50'

# Evaluate the same dense-frame conversion used by the v5 training run.  The
# canonical Anti-UAV prompt file remains shared with the sparse protocol.
test_dataset = dict(
    dataset=dict(
        data_root=data_root,
        ann_file=test_ann,
    ),
)
test_dataloader = dict(dataset=test_dataset)
test_evaluator = dict(ann_file=test_ann, metric='bbox')

evaluation_protocol = dict(
    adaptation='high-resolution canonical-prompt v5 dense50 evaluation',
    initialization=(
        str(WORKSPACE_CODE / 'MAE-OVD'/work_dirs/'
        'tessera_pan_lvis_small_finetune_v2/iter_500.pth'),
    initialization_sha256=(
        '8aa5771cfc0305e26c7dc73202d599be048eb4a2335d6be9bb365d114615f6d5'),
    online_training_classes=5,
    test_classes=5,
    input_resolution=(2048, 2048),
    test_split='sequence-disjoint Anti-UAV Test conversion v1',
)
