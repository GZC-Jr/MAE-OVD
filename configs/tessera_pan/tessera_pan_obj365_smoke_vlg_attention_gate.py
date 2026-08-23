"""Tessera candidate gating only the CSP language-attention slice."""

_base_ = './tessera_pan_obj365_smoke.py'

model = dict(
    neck=dict(
        vlg_residual_mode='attention_gated',
        vlg_residual_gain=0.1,
    ))

work_dir = (
    './work_dirs/tessera_pan_smoke_v1val_1280/'
    'tessera_pan_vlg_attention_gate')
