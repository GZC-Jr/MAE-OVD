import importlib.util
from pathlib import Path

import torch

TOOL_PATH = (Path(__file__).resolve().parents[1]
             / 'tools/audit_tessera_checkpoints.py')
SPEC = importlib.util.spec_from_file_location('tessera_checkpoint_audit',
                                               TOOL_PATH)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def _reference_state():
    return {
        'backbone.weight': torch.tensor([1.0, 2.0]),
        'neck.downsample_layers.0.weight': torch.tensor([3.0]),
        'neck.top_down_layers.0.main_conv.weight': torch.tensor([4.0]),
        'bbox_head.head_module.cls_contrasts.0.bias': torch.tensor([5.0]),
    }


def test_repvl_allows_only_shared_contrast_changes():
    reference = _reference_state()
    candidate = {key: value.clone() for key, value in reference.items()}
    candidate['bbox_head.head_module.cls_contrasts.0.bias'].add_(0.1)

    report = AUDIT.audit_state_dicts(reference, candidate, 'repvl')

    assert report['passed']
    assert report['inherited_tensors_unchanged'] == 3
    assert len(report['allowed_inherited_changes']) == 1


def test_repvl_rejects_frozen_weight_drift():
    reference = _reference_state()
    candidate = {key: value.clone() for key, value in reference.items()}
    candidate['backbone.weight'].add_(0.1)

    report = AUDIT.audit_state_dicts(reference, candidate, 'repvl')

    assert not report['passed']
    assert 'backbone.weight' in report['forbidden_inherited_changes']


def test_repvl_rejects_a_noop_shared_classifier():
    reference = _reference_state()
    candidate = {key: value.clone() for key, value in reference.items()}

    report = AUDIT.audit_state_dicts(reference, candidate, 'repvl')

    assert not report['passed']
    assert not report['shared_trainable_tensors_changed']


def test_new_parameter_only_protocol_allows_an_unchanged_shared_classifier():
    reference = _reference_state()
    candidate = {
        AUDIT.remap_reference_key(key, 'tessera'): value.clone()
        for key, value in reference.items()
    }
    candidate.update({
        'neck.fuse_td_blocks.0.toa_sag.scale': torch.ones(1),
        'neck.cmb_reduce.0.scale': torch.ones(2),
        'neck.fuse_td_blocks.0.txt_in.weight': torch.ones(2, 2),
        'neck.tessera_text_anchor.scale': torch.ones(1),
    })

    report = AUDIT.audit_state_dicts(
        reference, candidate, 'tessera',
        require_shared_trainable_change=False)

    assert report['passed']
    assert report['inherited_tensors_unchanged'] == len(reference)
    assert not report['shared_trainable_tensors_changed']
    assert not report['shared_trainable_change_required']


def test_tessera_remaps_neck_and_allows_only_four_new_module_groups():
    reference = _reference_state()
    candidate = {
        AUDIT.remap_reference_key(key, 'tessera'): value.clone()
        for key, value in reference.items()
    }
    candidate.update({
        'neck.fuse_td_blocks.0.toa_sag.scale': torch.zeros(1),
        'neck.cmb_reduce.0.scale': torch.zeros(2),
        'neck.fuse_td_blocks.0.txt_in.weight': torch.zeros(2, 2),
        'neck.tessera_text_anchor.scale': torch.tensor([0.01]),
    })
    candidate['bbox_head.head_module.cls_contrasts.0.bias'].add_(0.1)

    report = AUDIT.audit_state_dicts(reference, candidate, 'tessera')

    assert report['passed']
    assert report['inherited_tensors_unchanged'] == 3
    assert set(report['allowed_extra_tensors']) == {
        'ToA-SAG', 'CMB', 'VLG-CSP', 'TIA'
    }


def test_tessera_rejects_unknown_extra_tensor():
    reference = _reference_state()
    candidate = {
        AUDIT.remap_reference_key(key, 'tessera'): value.clone()
        for key, value in reference.items()
    }
    candidate.update({
        'neck.fuse_td_blocks.0.toa_sag.scale': torch.zeros(1),
        'neck.cmb_reduce.0.scale': torch.zeros(2),
        'neck.fuse_td_blocks.0.txt_in.weight': torch.zeros(2, 2),
        'neck.tessera_text_anchor.scale': torch.tensor([0.01]),
        'bbox_head.unexpected.weight': torch.ones(1),
    })

    report = AUDIT.audit_state_dicts(reference, candidate, 'tessera')

    assert not report['passed']
    assert report['unexpected_candidate_tensors'] == [
        'bbox_head.unexpected.weight'
    ]
