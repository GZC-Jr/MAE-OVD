"""Fine-tuned RepVL-PAN evaluation on the untouched audit split."""

_base_ = './repvl_pan_obj365_smoke.py'

audit_ann = (
    '/mnt/sdc/V4R/GZC/workspace/code/MAE-OVD/'
    'data/tessera_pan_smoke_v1val/audit_annotations.json')
heldout_ann = audit_ann

test_dataloader = dict(
    dataset=dict(dataset=dict(ann_file=audit_ann)))
test_evaluator = dict(ann_file=audit_ann)

work_dir = './work_dirs/tessera_pan_audit_v1val_1280/repvl_pan'
