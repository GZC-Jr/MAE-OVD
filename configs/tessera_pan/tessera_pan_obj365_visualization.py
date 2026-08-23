"""Label-audited Objects365 visualization for the locked Tessera candidate."""

_base_ = './tessera_pan_obj365_smoke_vlg_attention_gate.py'

repo_root = '/mnt/sdc/V4R/GZC/workspace/code/MAE-OVD'
release_root = f'{repo_root}/work_dirs/tessera_pan_release'
development2_ann = (
    f'{repo_root}/data/tessera_pan_replacement_v1val/'
    'development2_annotations.json')

# This checkpoint keeps the inherited detector frozen, activates all four
# Tessera modules, and records AP=0.383 on the complete 606-image heldout set.
default_checkpoint = (
    f'{release_root}/tessera_pan_obj365_v1_attention_gate_iter100.pth')
default_checkpoint_sha256 = (
    'e374859531e491541a4c5d5c542d6615c03b7f18f852bd59604ecb4dc2bdbb44')
metric_evidence = (
    f'{release_root}/evidence/metric_audit.json')
trainability_evidence = (
    f'{release_root}/evidence/tessera_trainability.json')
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
