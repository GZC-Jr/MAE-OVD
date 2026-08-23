"""Rejected candidate with a bounded gate over the whole CSP output."""

_base_ = './tessera_pan_obj365_smoke.py'

model = dict(
    neck=dict(
        vlg_residual_mode='gated',
        vlg_residual_gain=0.1,
    ))

work_dir = './work_dirs/tessera_pan_smoke_v1val_1280/tessera_pan_vlg_gate'
