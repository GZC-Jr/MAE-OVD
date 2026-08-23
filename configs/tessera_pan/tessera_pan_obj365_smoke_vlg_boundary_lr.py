"""Tessera smoke candidate with a slower VLG-CSP zero boundary."""

_base_ = './tessera_pan_obj365_smoke.py'

# The development ablation isolates the AP50/APm regression to VLG-CSP's
# zero-initialised output projection. It has 131k--262k elements per block and
# opened much faster than the scalar residual boundaries in ToA-SAG/CMB.
# Reduce only that boundary from 1e-6 to 1e-7 actual LR. The text stream keeps
# its 1e-6 LR and all four module groups must still pass the trainability hook.
optim_wrapper = dict(
    paramwise_cfg=dict(
        custom_keys=dict(
            out_proj=dict(lr_mult=0.001),
        )))

work_dir = (
    './work_dirs/tessera_pan_smoke_v1val_1280/'
    'tessera_pan_vlg_boundary_lr1e7')
