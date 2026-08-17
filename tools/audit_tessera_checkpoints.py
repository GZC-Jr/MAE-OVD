#!/usr/bin/env python3
"""Audit the frozen-weight boundary in paired RepVL/Tessera checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Mapping

import torch

TensorMap = Mapping[str, torch.Tensor]

TESSERA_NECK_REMAP: tuple[tuple[str, str], ...] = (
    ('reduce_layers', 'embedding_layers'),
    ('upsample_layers', 'up_interp'),
    ('downsample_layers', 'down_proj'),
    ('top_down_layers', 'fuse_td_blocks'),
    ('bottom_up_layers', 'fuse_bu_blocks'),
    ('out_layers', 'head_ready_proj'),
    ('text_enhancer', 'tessera_text_anchor'),
)
SHARED_TRAINABLE_PREFIX = 'bbox_head.head_module.cls_contrasts.'


def _artifact_record(path: Path) -> dict:
    path = path.resolve()
    digest = hashlib.sha256()
    with path.open('rb') as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b''):
            digest.update(chunk)
    return {
        'path': str(path),
        'sha256': digest.hexdigest(),
        'bytes': path.stat().st_size,
    }


def remap_reference_key(key: str, variant: str) -> str:
    """Map a reference key into the candidate checkpoint namespace."""
    if variant != 'tessera' or not key.startswith('neck.'):
        return key
    for old, new in TESSERA_NECK_REMAP:
        key = key.replace(old, new)
    return key


def tessera_extra_group(key: str):
    """Return the owning Tessera module for a permitted new tensor."""
    if key.startswith('neck.cmb_reduce.'):
        return 'CMB'
    if key.startswith('neck.tessera_text_anchor.'):
        return 'TIA'
    if key.startswith(('neck.fuse_td_blocks.', 'neck.fuse_bu_blocks.')):
        if '.toa_sag.' in key:
            return 'ToA-SAG'
        if any(marker in key for marker in (
                '.txt_in.', '.txt_blocks.', '.out_proj.')):
            return 'VLG-CSP'
    return None


def _delta_stats(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    delta = candidate.detach().to(torch.float64) \
        - reference.detach().to(torch.float64)
    return {
        'max_abs_change': float(delta.abs().max().item()),
        'l2_change': float(torch.linalg.vector_norm(delta).item()),
        'changed_elements': int(torch.count_nonzero(delta).item()),
    }


def audit_state_dicts(reference: TensorMap,
                      candidate: TensorMap,
                      variant: str,
                      require_shared_trainable_change: bool = True) -> dict:
    """Compare one candidate against the official RepVL reference.

    The RepVL arm may only change ``cls_contrasts``. The Tessera arm has the
    same allowance after remapping inherited neck names, plus tensors owned
    by ToA-SAG, CMB, VLG-CSP, and TIA.
    """
    if variant not in ('repvl', 'tessera'):
        raise ValueError(f'unknown checkpoint variant: {variant}')

    expected = {
        remap_reference_key(reference_key, variant): reference_key
        for reference_key in reference
    }
    if len(expected) != len(reference):
        raise RuntimeError('reference-to-candidate key remap is not one-to-one')

    missing = sorted(set(expected) - set(candidate))
    extras = sorted(set(candidate) - set(expected))
    allowed_extra_groups: dict[str, list] = {
        'ToA-SAG': [],
        'CMB': [],
        'VLG-CSP': [],
        'TIA': [],
    }
    unexpected = []
    for key in extras:
        group = tessera_extra_group(key) if variant == 'tessera' else None
        if group is None:
            unexpected.append(key)
        else:
            allowed_extra_groups[group].append(key)

    unchanged = []
    allowed_changed = {}
    forbidden_changed = {}
    shape_mismatches = {}
    for candidate_key, reference_key in expected.items():
        if candidate_key not in candidate:
            continue
        reference_tensor = reference[reference_key]
        candidate_tensor = candidate[candidate_key]
        if tuple(reference_tensor.shape) != tuple(candidate_tensor.shape):
            shape_mismatches[candidate_key] = {
                'reference_key': reference_key,
                'reference_shape': list(reference_tensor.shape),
                'candidate_shape': list(candidate_tensor.shape),
            }
            continue
        if torch.equal(reference_tensor, candidate_tensor):
            unchanged.append(candidate_key)
            continue
        change = {
            'reference_key': reference_key,
            **_delta_stats(reference_tensor, candidate_tensor),
        }
        if reference_key.startswith(SHARED_TRAINABLE_PREFIX):
            allowed_changed[candidate_key] = change
        else:
            forbidden_changed[candidate_key] = change

    missing_extra_groups = []
    if variant == 'tessera':
        missing_extra_groups = sorted(
            group for group, keys in allowed_extra_groups.items() if not keys)

    passed = not any((
        missing,
        unexpected,
        shape_mismatches,
        forbidden_changed,
        missing_extra_groups,
    )) and (bool(allowed_changed) or not require_shared_trainable_change)
    return {
        'variant': variant,
        'passed': passed,
        'reference_tensors': len(reference),
        'candidate_tensors': len(candidate),
        'inherited_tensors_expected': len(expected),
        'inherited_tensors_unchanged': len(unchanged),
        'allowed_inherited_changes': allowed_changed,
        'shared_trainable_tensors_changed': bool(allowed_changed),
        'shared_trainable_change_required': require_shared_trainable_change,
        'forbidden_inherited_changes': forbidden_changed,
        'shape_mismatches': shape_mismatches,
        'missing_inherited_tensors': missing,
        'unexpected_candidate_tensors': unexpected,
        'allowed_extra_tensors': {
            group: keys for group, keys in allowed_extra_groups.items() if keys
        },
        'missing_tessera_module_groups': missing_extra_groups,
    }


def _load_state_dict(path: Path) -> Mapping[str, torch.Tensor]:
    package = torch.load(path, map_location='cpu')
    state_dict = package.get('state_dict', package) \
        if isinstance(package, dict) else package
    if not isinstance(state_dict, dict):
        raise TypeError(f'{path} does not contain a state_dict mapping')
    if state_dict and all(key.startswith('module.') for key in state_dict):
        state_dict = {
            key[len('module.'):]: value for key, value in state_dict.items()
        }
    non_tensors = [
        key for key, value in state_dict.items()
        if not isinstance(value, torch.Tensor)
    ]
    if non_tensors:
        raise TypeError(
            f'{path} state_dict has non-tensor entries: {non_tensors[:5]}')
    return state_dict


def _summary(report: dict) -> str:
    allowed_extra = sum(
        len(keys) for keys in report['allowed_extra_tensors'].values())
    return (
        f"{report['variant']}: passed={report['passed']} "
        f"inherited={report['inherited_tensors_expected']} "
        f"unchanged={report['inherited_tensors_unchanged']} "
        f"allowed_changed={len(report['allowed_inherited_changes'])} "
        f"new={allowed_extra} "
        f"forbidden_changed={len(report['forbidden_inherited_changes'])} "
        f"missing={len(report['missing_inherited_tensors'])} "
        f"unexpected={len(report['unexpected_candidate_tensors'])}"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--repvl', type=Path)
    parser.add_argument('--tessera', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument(
        '--allow-unchanged-shared', action='store_true',
        help='accept candidates that intentionally freeze cls_contrasts')
    args = parser.parse_args()
    if args.repvl is None and args.tessera is None:
        parser.error('at least one of --repvl or --tessera is required')
    return args


def main() -> None:
    args = parse_args()
    reference = _load_state_dict(args.reference)
    reports = {}
    for variant in ('repvl', 'tessera'):
        path = getattr(args, variant)
        if path is None:
            continue
        report = audit_state_dicts(
            reference, _load_state_dict(path), variant=variant,
            require_shared_trainable_change=not args.allow_unchanged_shared)
        reports[variant] = report
        print(_summary(report))

    output = {
        'schema_version': 2,
        'reference': str(args.reference.resolve()),
        'candidates': {
            variant: str(getattr(args, variant).resolve()) for variant in reports
        },
        'artifacts': {
            'reference': _artifact_record(args.reference),
            'candidates': {
                variant: _artifact_record(getattr(args, variant))
                for variant in reports
            },
        },
        'passed': all(report['passed'] for report in reports.values()),
        'reports': reports,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2) + '\n',
                               encoding='utf-8')
        print(f'audit report: {args.output}')
    if not output['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
