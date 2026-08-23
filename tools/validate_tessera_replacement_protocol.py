#!/usr/bin/env python3
"""Validate architecture and frozen-learning-rate parity before final training."""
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
CONFIG_PAIRS = (
    (
        'objects365',
        REPO_ROOT / 'configs/tessera_pan/'
        'repvl_pan_obj365_replacement_frozen_10k.py',
        REPO_ROOT / 'configs/tessera_pan/'
        'tessera_pan_obj365_replacement_frozen_10k.py',
    ),
    (
        'lvis',
        REPO_ROOT / 'configs/tessera_pan/'
        'repvl_pan_lvis_replacement_frozen_10k.py',
        REPO_ROOT / 'configs/tessera_pan/'
        'tessera_pan_lvis_replacement_frozen_10k.py',
    ),
)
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


def _build(config_path: Path):
    cfg = Config.fromfile(config_path)
    import_modules_from_strings(**cfg.custom_imports)
    model = MODELS.build(cfg.model)
    optim_wrapper = build_optim_wrapper(model, cfg.optim_wrapper)
    return cfg, model, optim_wrapper


def _expected_lr(name: str, cfg, candidate: bool) -> float:
    base_lr = float(cfg.optim_wrapper.optimizer.lr)
    if candidate and _is_tessera_parameter(name):
        return base_lr * float(cfg.tessera_lr_mult)
    if 'cls_contrasts' in name:
        return base_lr * float(cfg.shared_classifier_lr_mult)
    return 0.0


def _validate_lrs(model, optim_wrapper, cfg, candidate: bool) -> dict:
    lrs = _parameter_lrs(model, optim_wrapper)
    failures = {}
    trainable = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        trainable += 1
        if name not in lrs:
            failures[name] = {'actual': None, 'expected': _expected_lr(
                name, cfg, candidate)}
            continue
        expected = _expected_lr(name, cfg, candidate)
        actual = lrs[name]
        if actual != expected:
            failures[name] = {'actual': actual, 'expected': expected}
    if failures:
        preview = list(failures.items())[:5]
        raise AssertionError(f'learning-rate boundary mismatch: {preview}')
    return {
        'trainable_tensors': trainable,
        'classifier_lr': _expected_lr('cls_contrasts', cfg, candidate),
        'tessera_lr': (float(cfg.optim_wrapper.optimizer.lr)
                       * float(cfg.tessera_lr_mult) if candidate else None),
    }


def _validate_pair(domain: str, reference_config: Path,
                   candidate_config: Path) -> dict:
    reference_cfg, reference_model, reference_optim = _build(reference_config)
    candidate_cfg, candidate_model, candidate_optim = _build(candidate_config)
    reference_summary = _validate_lrs(
        reference_model, reference_optim, reference_cfg, candidate=False)
    candidate_summary = _validate_lrs(
        candidate_model, candidate_optim, candidate_cfg, candidate=True)
    reference_parameters = {
        _remap_reference_name(name): tuple(parameter.shape)
        for name, parameter in reference_model.named_parameters()
    }
    candidate_parameters = {
        name: tuple(parameter.shape)
        for name, parameter in candidate_model.named_parameters()
    }
    missing = sorted(set(reference_parameters) - set(candidate_parameters))
    mismatched = sorted(
        name for name, shape in reference_parameters.items()
        if name in candidate_parameters and candidate_parameters[name] != shape)
    extra = sorted(set(candidate_parameters) - set(reference_parameters))
    unexpected = [name for name in extra if not _is_tessera_parameter(name)]
    if missing or mismatched or unexpected or len(extra) != 115:
        raise AssertionError(
            f'{domain} replacement architecture mismatch: '
            f'missing={len(missing)}, shape={len(mismatched)}, '
            f'extra={len(extra)}, unexpected={len(unexpected)}')
    summary = {
        'reference': reference_summary,
        'candidate': candidate_summary,
        'tessera_only_tensors': len(extra),
    }
    del reference_optim, candidate_optim, reference_model, candidate_model
    gc.collect()
    return summary


def main() -> None:
    register_all_modules(init_default_scope=True)
    summaries = {}
    for domain, reference_config, candidate_config in CONFIG_PAIRS:
        summaries[domain] = _validate_pair(
            domain, reference_config, candidate_config)

    print('replacement frozen-protocol validation: PASS')
    for domain, summary in summaries.items():
        reference_summary = summary['reference']
        candidate_summary = summary['candidate']
        print(f'{domain}:')
        print(
            f"  RepVL trainable tensors: {reference_summary['trainable_tensors']}; "
            f"classifier lr={reference_summary['classifier_lr']:.8g}")
        print(
            f"  Tessera trainable tensors: {candidate_summary['trainable_tensors']}; "
            f"classifier lr={candidate_summary['classifier_lr']:.8g}; "
            f"new-path lr={candidate_summary['tessera_lr']:.8g}")
        print(
            '  architecture-only Tessera tensors: '
            f"{summary['tessera_only_tensors']}")


if __name__ == '__main__':
    main()
