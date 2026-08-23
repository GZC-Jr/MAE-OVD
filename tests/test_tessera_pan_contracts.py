"""Structural and input-contract regressions for TesseraPAN."""
from __future__ import annotations

from collections import OrderedDict

import pytest
import torch

from maeovd.models.necks.tessera_pan import TIA, TesseraPAN, ToASAG
from yolo_world.models.necks.yolo_world_pafpn import YOLOWorldPAFPN

SMALL_NECK_KWARGS = dict(
    in_channels=[16, 32, 64],
    out_channels=[16, 32, 64],
    guide_channels=16,
    embed_channels=[8, 16, 32],
    num_heads=[1, 2, 4],
    deepen_factor=1.0,
    widen_factor=0.5,
    num_csp_blocks=1,
)


def _build_small_pair(*, freeze_all: bool = False):
    torch.manual_seed(20)
    reference = YOLOWorldPAFPN(
        **SMALL_NECK_KWARGS,
        block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv'),
    )
    torch.manual_seed(20)
    candidate = TesseraPAN(
        **SMALL_NECK_KWARGS,
        block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv'),
        pool_sizes=(3, 2, 1),
        tia_embed=16,
        tia_num_heads=4,
        txt_num_heads=2,
        freeze_all=freeze_all,
    )
    return reference, candidate


def _small_inputs():
    image_features = (
        torch.randn(1, 8, 16, 16),
        torch.randn(1, 16, 8, 8),
        torch.randn(1, 32, 4, 4),
    )
    text_features = torch.randn(1, 5, 16)
    return image_features, text_features


def test_toa_sag_bmm_matches_anchor_routing_definition() -> None:
    torch.manual_seed(21)
    module = ToASAG(visual_dim=8, text_dim=12, num_anchors=4)
    x = torch.randn(2, 8, 6, 5)
    text = torch.randn(2, 7, 12)
    with torch.no_grad():
        module.scale.fill_(0.7)
        anchor = module.anchor_proj(text.mean(dim=1)).view(2, 4, 8, 1, 1)
        affinity = module.visual_to_anchor(x).softmax(dim=1)
        expected = module.scale * (anchor * affinity.unsqueeze(2)).sum(dim=1)
        actual = module.residual(x, text)

    torch.testing.assert_close(actual, expected)


def test_width_multiplier_is_applied_once_and_keeps_epoch0_equivalence() -> None:
    reference, candidate = _build_small_pair()
    legacy_state = OrderedDict(
        (name, value.clone()) for name, value in reference.state_dict().items())
    original_keys = tuple(legacy_state)

    load_result = candidate.load_state_dict(legacy_state, strict=False)

    assert tuple(legacy_state) == original_keys
    assert load_result.unexpected_keys == []
    reference.eval()
    candidate.eval()
    image_features, text_features = _small_inputs()
    with torch.no_grad():
        reference_outputs = reference(image_features, text_features)
        candidate_outputs = candidate(image_features, text_features)
    for reference_output, candidate_output in zip(
            reference_outputs, candidate_outputs):
        torch.testing.assert_close(
            candidate_output, reference_output, rtol=0, atol=0)


def test_small_architecture_preserves_115_tessera_parameter_tensors() -> None:
    reference, candidate = _build_small_pair()
    inherited_names = {
        candidate._remap_key(name)
        for name, _ in reference.named_parameters()
    }
    candidate_names = {name for name, _ in candidate.named_parameters()}

    assert len(candidate_names - inherited_names) == 115


def test_direct_prefixed_load_does_not_mutate_caller_state_dict() -> None:
    _, candidate = _build_small_pair()
    value = torch.randn_like(candidate.down_proj[0].conv.weight)
    state_dict = OrderedDict([
        ('neck.downsample_layers.0.conv.weight', value),
    ])

    candidate.load_state_dict(state_dict, strict=False)

    assert tuple(state_dict) == ('neck.downsample_layers.0.conv.weight',)
    torch.testing.assert_close(state_dict[next(iter(state_dict))], value)
    torch.testing.assert_close(candidate.down_proj[0].conv.weight, value)


def test_recursive_load_hook_remaps_only_the_neck_root() -> None:
    _, candidate = _build_small_pair()
    wrapper = torch.nn.Module()
    wrapper.add_module('neck', candidate)
    expected = torch.randn_like(candidate.down_proj[0].conv.weight)
    state_dict = OrderedDict([
        ('neck.downsample_layers.0.conv.weight', expected),
    ])

    wrapper.load_state_dict(state_dict, strict=False)

    torch.testing.assert_close(candidate.down_proj[0].conv.weight, expected)
    assert tuple(state_dict) == ('neck.downsample_layers.0.conv.weight',)
    assert candidate._remap_key(
        'neck.not_reduce_layers.0.weight') == 'not_reduce_layers.0.weight'


def test_checkpoint_remap_rejects_ambiguous_legacy_and_native_keys() -> None:
    _, candidate = _build_small_pair()
    value = candidate.down_proj[0].conv.weight.detach().clone()
    state_dict = OrderedDict([
        ('downsample_layers.0.conv.weight', value),
        ('down_proj.0.conv.weight', value.clone()),
    ])

    with pytest.raises(RuntimeError, match='ambiguous TesseraPAN checkpoint'):
        candidate.load_state_dict(state_dict, strict=False)


def test_tessera_rejects_empty_text_and_wrong_feature_count() -> None:
    _, candidate = _build_small_pair()
    image_features, _ = _small_inputs()

    with pytest.raises(ValueError, match='at least one token'):
        candidate(image_features, torch.empty(1, 0, 16))
    with pytest.raises(ValueError, match='expected 3 image features'):
        candidate(image_features[:2], torch.randn(1, 5, 16))


def test_tia_rejects_truncated_multiscale_inputs() -> None:
    module = TIA(
        image_channels=(8, 12, 16),
        text_channels=16,
        embed_channels=8,
        pool_sizes=(3, 2, 1),
        num_heads=2,
    )
    text = torch.randn(2, 5, 16)
    image_features = (
        torch.randn(2, 8, 8, 8),
        torch.randn(2, 12, 4, 4),
    )

    with pytest.raises(ValueError, match='expected 3 image features'):
        module(text, image_features)


def test_tia_rejects_mismatched_pool_configuration() -> None:
    with pytest.raises(ValueError, match='must have equal length'):
        TIA(
            image_channels=(8, 12, 16),
            text_channels=16,
            embed_channels=8,
            pool_sizes=(3, 2),
            num_heads=2,
        )


def test_freeze_all_survives_train_mode_transitions() -> None:
    _, candidate = _build_small_pair(freeze_all=True)

    candidate.train()

    assert all(not parameter.requires_grad
               for parameter in candidate.parameters())
    batch_norms = [
        module for module in candidate.modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
    ]
    assert batch_norms
    assert all(not module.training for module in batch_norms)
