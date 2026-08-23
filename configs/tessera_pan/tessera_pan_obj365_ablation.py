"""Inference-only Tessera module ablation on the smoke development split."""

_base_ = './tessera_pan_obj365_smoke.py'

custom_imports = dict(
    imports=[
        'yolo_world',
        'maeovd.models.necks.tessera_pan',
        'maeovd.engine_hooks.tessera_inference_ablation',
    ],
    allow_failed_imports=False)

# Override from the CLI, for example:
# --cfg-options custom_hooks.0.disabled_modules="['vlg_csp']"
custom_hooks = [
    dict(
        type='TesseraInferenceAblationHook',
        disabled_modules=(),
        output_file='tessera_inference_ablation.json'),
]

work_dir = './work_dirs/tessera_pan_smoke_v1val_1280/ablation'
