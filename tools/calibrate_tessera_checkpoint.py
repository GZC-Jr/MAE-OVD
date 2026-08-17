#!/usr/bin/env python3
"""Bake a validated Tessera residual scale into a trained checkpoint."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Mapping

import torch

EXPECTED_BOUNDARIES = {
    'toa_sag': 4,
    'cmb': 2,
    'vlg_csp': 4,
    'tia': 1,
}


def boundary_group(name: str):
    if name.startswith(('neck.fuse_td_blocks.', 'neck.fuse_bu_blocks.')):
        if name.endswith('.toa_sag.scale'):
            return 'toa_sag'
        parts = name.split('.')
        if len(parts) == 5 and parts[3:] == ['out_proj', 'weight']:
            return 'vlg_csp'
    if name.startswith('neck.cmb_reduce.') and name.endswith('.scale'):
        return 'cmb'
    if name == 'neck.tessera_text_anchor.scale':
        return 'tia'
    return None


def calibrate_state_dict(state_dict: Mapping[str, torch.Tensor],
                         scale_factor: float):
    scale_factor = float(scale_factor)
    if not math.isfinite(scale_factor) or not 0.0 < scale_factor <= 1.0:
        raise ValueError('scale_factor must be finite and in (0, 1]')

    calibrated = dict(state_dict)
    boundaries = []
    counts = {name: 0 for name in EXPECTED_BOUNDARIES}
    for name, value in state_dict.items():
        group = boundary_group(name)
        if group is None:
            continue
        if not isinstance(value, torch.Tensor):
            raise TypeError(f'boundary is not a tensor: {name}')
        before = value.detach().to(torch.float64)
        before_nonzero = int(torch.count_nonzero(before).item())
        if before_nonzero == 0:
            raise ValueError(f'cannot calibrate an inactive boundary: {name}')
        after = value.detach().clone().mul_(scale_factor)
        calibrated[name] = after
        after64 = after.to(torch.float64)
        boundaries.append({
            'group': group,
            'parameter': name,
            'shape': list(value.shape),
            'scale_factor': scale_factor,
            'before_l2': float(torch.linalg.vector_norm(before).item()),
            'after_l2': float(torch.linalg.vector_norm(after64).item()),
            'before_max_abs': float(before.abs().max().item()),
            'after_max_abs': float(after64.abs().max().item()),
            'before_nonzero_elements': before_nonzero,
            'after_nonzero_elements': int(torch.count_nonzero(after64).item()),
        })
        counts[group] += 1

    if counts != EXPECTED_BOUNDARIES:
        raise ValueError(
            f'unexpected Tessera residual boundary counts: {counts}')
    return calibrated, boundaries


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact(path: Path) -> dict:
    path = path.resolve()
    return {
        'path': str(path),
        'sha256': _sha256(path),
        'bytes': path.stat().st_size,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--scale-factor', required=True, type=float)
    parser.add_argument('--report', required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.input.resolve()
    output = args.output.resolve()
    report_path = args.report.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    for destination in (output, report_path):
        if destination.exists():
            raise FileExistsError(destination)

    package = torch.load(source, map_location='cpu')
    if not isinstance(package, Mapping) \
            or not isinstance(package.get('state_dict'), Mapping):
        raise TypeError('input checkpoint does not contain a state_dict')
    calibrated, boundaries = calibrate_state_dict(
        package['state_dict'], args.scale_factor)

    meta = copy.deepcopy(package.get('meta', {}))
    if not isinstance(meta, dict):
        meta = {'source_meta': meta}
    meta['tessera_residual_calibration'] = {
        'scale_factor': float(args.scale_factor),
        'source_checkpoint': str(source),
        'optimizer_state_stripped': True,
    }
    output_package = {'meta': meta, 'state_dict': calibrated}

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(f'{output.suffix}.tmp')
    if temporary.exists():
        raise FileExistsError(temporary)
    torch.save(output_package, temporary)
    os.replace(temporary, output)

    report = {
        'schema_version': 1,
        'scale_factor': float(args.scale_factor),
        'source': _artifact(source),
        'output': _artifact(output),
        'optimizer_state_stripped': True,
        'state_dict_tensors': len(calibrated),
        'boundary_tensors_scaled': len(boundaries),
        'boundary_counts': EXPECTED_BOUNDARIES,
        'all_boundaries_remain_nonzero': all(
            entry['after_nonzero_elements'] > 0 for entry in boundaries),
        'boundaries': boundaries,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + '\n',
                           encoding='utf-8')
    print(f'calibrated checkpoint: {output}')
    print(f"sha256: {report['output']['sha256']}")
    print(f'calibration report: {report_path}')


if __name__ == '__main__':
    main()
