from types import SimpleNamespace

import pytest
import torch

from maeovd.engine_hooks.tessera_inference_ablation import (
    ablate_tessera_boundaries,
    normalise_disabled_modules,
    scale_tessera_boundaries,
)


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.toa_sag = SimpleNamespace(
            scale=torch.nn.Parameter(torch.ones(1)))
        self.out_proj = torch.nn.Linear(2, 2, bias=False)
        torch.nn.init.ones_(self.out_proj.weight)


class _Bridge(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(2))


class _Neck(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fuse_td_blocks = torch.nn.ModuleList([_Block(), _Block()])
        self.fuse_bu_blocks = torch.nn.ModuleList([_Block(), _Block()])
        self.cmb_reduce = torch.nn.ModuleList([_Bridge(), _Bridge()])
        self.tessera_text_anchor = SimpleNamespace(
            scale=torch.nn.Parameter(torch.full((1,), 0.01)))


def test_normalise_ablation_groups_is_ordered_and_strict():
    assert normalise_disabled_modules('tia,toa_sag') == ('toa_sag', 'tia')
    assert normalise_disabled_modules(['all']) == (
        'toa_sag', 'cmb', 'vlg_csp', 'tia')
    with pytest.raises(ValueError, match='unknown'):
        normalise_disabled_modules(['made_up'])


def test_selective_ablation_zeros_only_requested_boundaries():
    neck = _Neck()

    entries = ablate_tessera_boundaries(neck, ['vlg_csp'])

    assert len(entries) == 4
    assert {entry['group'] for entry in entries} == {'vlg_csp'}
    assert all(torch.count_nonzero(block.out_proj.weight) == 0
               for block in (*neck.fuse_td_blocks, *neck.fuse_bu_blocks))
    assert all(torch.count_nonzero(block.toa_sag.scale) == 1
               for block in (*neck.fuse_td_blocks, *neck.fuse_bu_blocks))
    assert all(torch.count_nonzero(bridge.scale) == 2
               for bridge in neck.cmb_reduce)
    assert torch.count_nonzero(neck.tessera_text_anchor.scale) == 1


def test_all_ablation_zeros_nine_residual_boundaries():
    neck = _Neck()

    entries = ablate_tessera_boundaries(neck, ['all'])

    assert len(entries) == 11
    assert {entry['group'] for entry in entries} == {
        'toa_sag', 'cmb', 'vlg_csp', 'tia'
    }
    assert all(entry['after_nonzero_elements'] == 0 for entry in entries)


def test_global_residual_scaling_preserves_nonzero_boundaries():
    neck = _Neck()

    entries = scale_tessera_boundaries(neck, ['all'], 0.25)

    assert len(entries) == 11
    assert all(entry['scale_factor'] == 0.25 for entry in entries)
    assert all(entry['after_l2'] == pytest.approx(entry['before_l2'] * 0.25)
               for entry in entries)
    assert all(torch.allclose(block.out_proj.weight,
                              torch.full_like(block.out_proj.weight, 0.25))
               for block in (*neck.fuse_td_blocks, *neck.fuse_bu_blocks))
    assert all(torch.allclose(bridge.scale,
                              torch.full_like(bridge.scale, 0.25))
               for bridge in neck.cmb_reduce)
    assert torch.allclose(
        neck.tessera_text_anchor.scale,
        torch.full_like(neck.tessera_text_anchor.scale, 0.0025))


@pytest.mark.parametrize('factor', [-0.1, float('nan'), 1.1])
def test_residual_scaling_rejects_unsafe_factors(factor):
    with pytest.raises(ValueError, match=r'\[0, 1\]'):
        scale_tessera_boundaries(_Neck(), ['all'], factor)
