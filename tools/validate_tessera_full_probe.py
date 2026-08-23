#!/usr/bin/env python3
"""Validate architecture and learning-rate parity for the paired 4k probe."""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Dict, Tuple

from mmengine.config import Config
from mmengine.optim import build_optim_wrapper
from mmengine.utils import import_modules_from_strings
from mmyolo.registry import MODELS
from mmyolo.utils import register_all_modules


REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_CONFIG = (
    REPO_ROOT / 'configs/tessera_pan/repvl_pan_obj365_full_probe_4k.py')
CANDIDATE_CONFIG = (
    REPO_ROOT / 'configs/tessera_pan/tessera_pan_obj365_full_probe_4k.py')
NECK_REMAP: Tuple[Tuple[str, str], ...] = (
    ('reduce_layers', 'embedding_layers'),
    ('upsample_layers', 'up_interp'),
    ('downsample_layers', 'down_proj'),
    ('top_down_layers', 'fuse_td_blocks'),
    ('bottom_up_layers', 'fuse_bu_blocks'),
    ('out_layers', 'head_ready_proj'),
    ('text_enhancer', 'tessera_text_anchor'),
)


def _remap_reference_name(name: str) -> str:
    if not name.startswith('neck.'):
        return name
    for old, new in NECK_REMAP:
        name = name.replace(old, new)
    return name


def _is_tessera_parameter(name: str) -> bool:
    if '.toa_sag.' in name or '.cmb_reduce.' in name:
        return True
    if '.tessera_text_anchor.' in name:
        return True
    return any(marker in name for marker in (
        '.fuse_td_blocks.0.txt_in.',
        '.fuse_td_blocks.0.txt_blocks.',
        '.fuse_td_blocks.0.out_proj.',
        '.fuse_td_blocks.1.txt_in.',
        '.fuse_td_blocks.1.txt_blocks.',
        '.fuse_td_blocks.1.out_proj.',
        '.fuse_bu_blocks.0.txt_in.',
        '.fuse_bu_blocks.0.txt_blocks.',
        '.fuse_bu_blocks.0.out_proj.',
        '.fuse_bu_blocks.1.txt_in.',
        '.fuse_bu_blocks.1.txt_blocks.',
        '.fuse_bu_blocks.1.out_proj.',
    ))


def _parameter_lrs(model, optim_wrapper) -> Dict[str, float]:
    name_by_id = {id(parameter): name
                  for name, parameter in model.named_parameters()}
    lrs = {}
    for group in optim_wrapper.optimizer.param_groups:
        for parameter in group['params']:
            name = name_by_id[id(parameter)]
            if name in lrs:
                raise RuntimeError(f'parameter appears twice: {name}')
            lrs[name] = float(group['lr'])
    return lrs


def _build_and_audit(config_path: Path, candidate: bool):
    cfg = Config.fromfile(config_path)
    import_modules_from_strings(**cfg.custom_imports)
    model = MODELS.build(cfg.model)
    parameters = {
        name: (tuple(parameter.shape), bool(parameter.requires_grad))
        for name, parameter in model.named_parameters()
    }
    optim_wrapper = build_optim_wrapper(model, cfg.optim_wrapper)
    lrs = _parameter_lrs(model, optim_wrapper)
    base_lr = float(cfg.optim_wrapper.optimizer.lr)
    new_lr = base_lr * float(cfg.probe_protocol.tessera_new_parameter_lr_mult)

    trainable = 0
    new_trainable = 0
    for name, (_, requires_grad) in parameters.items():
        if not requires_grad:
            continue
        trainable += 1
        expected = new_lr if candidate and _is_tessera_parameter(name) \
            else base_lr
        if lrs[name] != expected:
            raise AssertionError(
                f'{name} has lr={lrs[name]:.12g}, expected={expected:.12g}')
        if candidate and _is_tessera_parameter(name):
            new_trainable += 1

    if candidate and new_trainable != 115:
        raise AssertionError(
            f'expected 115 trainable Tessera tensors, found {new_trainable}')
    summary = {
        'config': str(config_path),
        'parameters': parameters,
        'trainable_tensors': trainable,
        'new_trainable_tensors': new_trainable,
        'base_lr': base_lr,
        'new_lr': new_lr if candidate else None,
    }
    del optim_wrapper, model
    gc.collect()
    return summary


def main() -> None:
    register_all_modules(init_default_scope=True)
    reference = _build_and_audit(REFERENCE_CONFIG, candidate=False)
    candidate = _build_and_audit(CANDIDATE_CONFIG, candidate=True)

    expected_shared = {
        _remap_reference_name(name): value
        for name, value in reference['parameters'].items()
    }
    candidate_parameters = candidate['parameters']
    missing = sorted(set(expected_shared) - set(candidate_parameters))
    extra = sorted(set(candidate_parameters) - set(expected_shared))
    mismatched = sorted(
        name for name, value in expected_shared.items()
        if name in candidate_parameters and candidate_parameters[name] != value)
    misclassified_extra = sorted(
        name for name in extra if not _is_tessera_parameter(name))
    if missing or mismatched or misclassified_extra or len(extra) != 115:
        raise AssertionError(
            'paired model mismatch: '
            f'missing={len(missing)}, shape_or_grad={len(mismatched)}, '
            f'extra={len(extra)}, misclassified_extra={len(misclassified_extra)}')

    print('paired full-probe validation: PASS')
    print(
        f"reference trainable tensors: {reference['trainable_tensors']} at "
        f"lr={reference['base_lr']:.8g}")
    print(
        f"candidate inherited tensors: {candidate['trainable_tensors'] - 115} "
        f"at lr={candidate['base_lr']:.8g}")
    print(
        f"candidate new tensors: {candidate['new_trainable_tensors']} at "
        f"lr={candidate['new_lr']:.8g}")
    print(f'architecture-only extra tensors: {len(extra)}')


if __name__ == '__main__':
    main()
