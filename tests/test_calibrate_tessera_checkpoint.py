import importlib.util
from pathlib import Path

import pytest
import torch

TOOL_PATH = (Path(__file__).resolve().parents[1]
             / 'tools/calibrate_tessera_checkpoint.py')
SPEC = importlib.util.spec_from_file_location(
    'calibrate_tessera_checkpoint', TOOL_PATH)
CALIBRATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CALIBRATE)


def _state_dict():
    state = {'backbone.weight': torch.ones(2)}
    for direction in ('td', 'bu'):
        for index in range(2):
            prefix = f'neck.fuse_{direction}_blocks.{index}'
            state[f'{prefix}.toa_sag.scale'] = torch.full((1,), 0.4)
            state[f'{prefix}.out_proj.weight'] = torch.full((2, 2), 0.8)
            state[f'{prefix}.txt_blocks.0.self_attn.out_proj.weight'] = (
                torch.full((2, 2), 0.6))
    for index in range(2):
        state[f'neck.cmb_reduce.{index}.scale'] = torch.full((2,), 0.2)
    state['neck.tessera_text_anchor.scale'] = torch.full((1,), 0.1)
    return state


def test_calibration_scales_only_eleven_residual_boundaries():
    source = _state_dict()

    calibrated, report = CALIBRATE.calibrate_state_dict(source, 0.25)

    assert len(report) == 11
    assert torch.equal(calibrated['backbone.weight'], source['backbone.weight'])
    assert calibrated['backbone.weight'] is source['backbone.weight']
    internal_attention = (
        'neck.fuse_td_blocks.0.txt_blocks.0.self_attn.out_proj.weight')
    assert torch.equal(calibrated[internal_attention], source[internal_attention])
    for entry in report:
        name = entry['parameter']
        assert torch.allclose(calibrated[name], source[name] * 0.25)
        assert entry['after_l2'] == pytest.approx(entry['before_l2'] * 0.25)
        assert entry['after_nonzero_elements'] > 0


@pytest.mark.parametrize('factor', [0.0, -0.1, float('inf'), 1.1])
def test_calibration_rejects_invalid_scale(factor):
    with pytest.raises(ValueError, match=r'\(0, 1\]'):
        CALIBRATE.calibrate_state_dict(_state_dict(), factor)


def test_calibration_rejects_missing_or_inactive_boundaries():
    missing = _state_dict()
    missing.pop('neck.tessera_text_anchor.scale')
    with pytest.raises(ValueError, match='counts'):
        CALIBRATE.calibrate_state_dict(missing, 0.25)

    inactive = _state_dict()
    inactive['neck.tessera_text_anchor.scale'].zero_()
    with pytest.raises(ValueError, match='inactive'):
        CALIBRATE.calibrate_state_dict(inactive, 0.25)
