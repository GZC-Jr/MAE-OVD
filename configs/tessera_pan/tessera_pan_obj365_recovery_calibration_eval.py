"""Development2 evaluation with inference-only Tessera residual scaling."""

_base_ = './tessera_pan_obj365_replacement_frozen_10k.py'

custom_imports = {
    'imports': [
        'yolo_world',
        'maeovd.models.necks.tessera_pan',
        'maeovd.engine_hooks.tessera_inference_ablation',
    ],
    'allow_failed_imports': False,
}

# Override residual_scale from the CLI. The reusable development2 annotation
# remains inherited from the replacement config; audit3 is never referenced.
custom_hooks = [
    {
        'type': 'TesseraInferenceAblationHook',
        'disabled_modules': (),
        'residual_scale': 1.0,
        'output_file': 'tessera_inference_calibration.json',
    },
]

work_dir = './work_dirs/tessera_pan_finetune_recovery/calibration_eval'
