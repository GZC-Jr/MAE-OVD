"""Locked TesseraPAN candidate evaluation on the untouched audit split."""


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

_base_ = './tessera_pan_obj365_smoke_vlg_attention_gate.py'

audit_ann = (
    str(WORKSPACE_CODE / 'MAE-OVD'/'
    'data/tessera_pan_smoke_v1val/audit_annotations.json')
heldout_ann = audit_ann

test_dataloader = dict(
    dataset=dict(dataset=dict(ann_file=audit_ann)))
test_evaluator = dict(ann_file=audit_ann)

work_dir = './work_dirs/tessera_pan_audit_v1val_1280/tessera_pan'
