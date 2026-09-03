"""Label-audited Objects365 visualization for the locked Tessera candidate."""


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

repo_root = str(WORKSPACE_CODE / 'MAE-OVD''
release_root = f'{repo_root}/work_dirs/tessera_pan_finetune_recovery/release'
development2_ann = (
    f'{repo_root}/data/tessera_pan_replacement_v1val/'
    'development2_annotations.json')

# This checkpoint keeps the inherited detector frozen, activates all four
# Tessera modules, and records AP=0.380 on the fixed development2 split.
default_checkpoint = (
    f'{release_root}/tessera_pan_obj365_new_params_iter100_residual0p25.pth')
default_checkpoint_sha256 = (
    '785a421d7292eb8905ad8a769453097b1a13f8d6a7355e43bb25c4465d903f62')
metric_evidence = (
    f'{release_root}/development2_standard/20260823_004202/'
    '20260823_004202.json')
trainability_evidence = (
    f'{repo_root}/work_dirs/tessera_pan_finetune_recovery/'
    'calibration_new_params_lr1e-7_iter100/tessera_trainability.json')
checkpoint_audit_evidence = f'{release_root}/checkpoint_audit.json'
batch_norm_evidence = (
    f'{repo_root}/work_dirs/tessera_pan_finetune_recovery/'
    'calibration_new_params_lr1e-7_iter100/batch_norm_freeze.json')
semantic_evidence = (
    f'{release_root}/semantic_health_standard/semantic_health.json')
calibration_evidence = f'{release_root}/residual_calibration.json'
load_from = default_checkpoint

visualization_protocol = {
    'schema_version': 1,
    'dataset': 'objects365_v1_development2',
    'indices': (0, 1, 2, 3),
    'prompt_count': 365,
    'draw_score_threshold': 0.3,
    'match_iou_threshold': 0.5,
    'min_geometric_matches': 30,
    'min_semantic_accuracy': 0.75,
    'default_checkpoint': default_checkpoint,
    'default_checkpoint_sha256': default_checkpoint_sha256,
    'metric_evidence': metric_evidence,
    'trainability_evidence': trainability_evidence,
    'checkpoint_audit_evidence': checkpoint_audit_evidence,
    'batch_norm_evidence': batch_norm_evidence,
    'semantic_evidence': semantic_evidence,
    'calibration_evidence': calibration_evidence,
    'rejected_checkpoint': (
        f'{repo_root}/work_dirs/tessera_pan_full_probe_4k/'
        'tessera_pan/iter_4000.pth'),
    'rejected_checkpoint_sha256': (
        '687391ab75461d0af3552cb2bb9228918ca460223d89b3614f29486c26b02533'),
    'rejected_checkpoint_reason': (
        'full-model 4k probe has collapsed semantic classification; '
        'measured visualization-probe accuracy is 2/24'),
}

test_dataloader = {
    'dataset': {
        'dataset': {
            'ann_file': development2_ann,
            'indices': list(visualization_protocol['indices']),
        },
    },
}

# A four-image slice evaluated against all 606 development images produces a
# meaningless near-zero AP. The runner adds DumpResults during the preflight;
# semantic quality is gated directly from those four annotated samples.
test_evaluator = []

default_hooks = {
    'visualization': {
        'draw': False,
        'score_thr': visualization_protocol['draw_score_threshold'],
        'test_out_dir': 'predictions',
    },
}

log_level = 'WARNING'
work_dir = './work_dirs/tessera_pan_visualization'
