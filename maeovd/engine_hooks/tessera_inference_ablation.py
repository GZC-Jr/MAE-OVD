"""Inference-only boundary ablations for TesseraPAN diagnostics."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import torch
from mmengine.dist import is_main_process
from mmengine.hooks import Hook
from mmyolo.registry import HOOKS

VALID_MODULES = ('toa_sag', 'cmb', 'vlg_csp', 'tia')


def normalise_disabled_modules(disabled_modules) -> tuple:
    if isinstance(disabled_modules, str):
        disabled_modules = [
            item.strip() for item in disabled_modules.split(',') if item.strip()
        ]
    disabled = set(disabled_modules)
    if 'all' in disabled:
        disabled.remove('all')
        disabled.update(VALID_MODULES)
    unknown = disabled - set(VALID_MODULES)
    if unknown:
        raise ValueError(f'unknown Tessera ablation groups: {sorted(unknown)}')
    return tuple(name for name in VALID_MODULES if name in disabled)


def _boundary_entry(group: str, name: str,
                    parameter: torch.nn.Parameter,
                    scale_factor: float) -> dict:
    before = parameter.detach().to(torch.float64)
    entry = {
        'group': group,
        'parameter': name,
        'shape': list(parameter.shape),
        'scale_factor': scale_factor,
        'before_l2': float(torch.linalg.vector_norm(before).item()),
        'before_max_abs': float(before.abs().max().item()),
    }
    with torch.no_grad():
        parameter.mul_(scale_factor)
    after = parameter.detach().to(torch.float64)
    entry['after_l2'] = float(torch.linalg.vector_norm(after).item())
    entry['after_max_abs'] = float(after.abs().max().item())
    entry['after_nonzero_elements'] = int(torch.count_nonzero(parameter).item())
    return entry


def scale_tessera_boundaries(neck,
                             modules: Iterable[str],
                             scale_factor: float) -> list:
    """Scale only the residual boundary for selected Tessera groups."""
    selected = normalise_disabled_modules(modules)
    scale_factor = float(scale_factor)
    if not math.isfinite(scale_factor) or not 0.0 <= scale_factor <= 1.0:
        raise ValueError('Tessera residual scale must be finite and in [0, 1]')
    entries = []
    visual_blocks: Sequence[torch.nn.Module] = tuple(neck.fuse_td_blocks) \
        + tuple(neck.fuse_bu_blocks)

    if 'toa_sag' in selected:
        for index, block in enumerate(visual_blocks):
            entries.append(_boundary_entry(
                'toa_sag', f'visual_blocks.{index}.toa_sag.scale',
                block.toa_sag.scale, scale_factor))
    if 'cmb' in selected:
        for index, bridge in enumerate(neck.cmb_reduce):
            entries.append(_boundary_entry(
                'cmb', f'cmb_reduce.{index}.scale', bridge.scale,
                scale_factor))
    if 'vlg_csp' in selected:
        for index, block in enumerate(visual_blocks):
            entries.append(_boundary_entry(
                'vlg_csp', f'visual_blocks.{index}.out_proj.weight',
                block.out_proj.weight, scale_factor))
    if 'tia' in selected:
        entries.append(_boundary_entry(
            'tia', 'tessera_text_anchor.scale',
            neck.tessera_text_anchor.scale, scale_factor))

    found_groups = {entry['group'] for entry in entries}
    missing = set(selected) - found_groups
    if missing:
        raise RuntimeError(
            f'no residual boundary found for groups: {sorted(missing)}')
    return entries


def ablate_tessera_boundaries(neck, disabled_modules: Iterable[str]) -> list:
    """Zero only the residual boundary for each selected Tessera group."""
    return scale_tessera_boundaries(neck, disabled_modules, 0.0)


@HOOKS.register_module()
class TesseraInferenceAblationHook(Hook):
    """Disable selected Tessera residuals after checkpoint loading for test."""

    priority = 'VERY_HIGH'

    def __init__(self,
                 disabled_modules=(),
                 residual_scale: float = 1.0,
                 output_file: str = 'tessera_inference_ablation.json') -> None:
        self.disabled_modules = normalise_disabled_modules(disabled_modules)
        self.residual_scale = float(residual_scale)
        if not math.isfinite(self.residual_scale) \
                or not 0.0 <= self.residual_scale <= 1.0:
            raise ValueError(
                'Tessera residual_scale must be finite and in [0, 1]')
        self.output_file = output_file
        self._applied = False

    def before_train(self, runner) -> None:
        if self.disabled_modules:
            raise RuntimeError(
                'TesseraInferenceAblationHook is diagnostic-only and cannot '
                'be used during training')

    def before_test(self, runner) -> None:
        if self._applied:
            raise RuntimeError('Tessera inference ablation was applied twice')
        model = runner.model.module if hasattr(runner.model, 'module') \
            else runner.model
        if not hasattr(model, 'neck'):
            raise AttributeError('runner model has no neck')
        enabled_modules = tuple(
            name for name in VALID_MODULES
            if name not in self.disabled_modules)
        entries = []
        if self.residual_scale != 1.0:
            entries.extend(scale_tessera_boundaries(
                model.neck, enabled_modules, self.residual_scale))
        entries.extend(ablate_tessera_boundaries(
            model.neck, self.disabled_modules))
        self._applied = True
        report = {
            'disabled_modules': list(self.disabled_modules),
            'residual_scale': self.residual_scale,
            'boundary_tensors_modified': len(entries),
            'boundary_tensors_zeroed': sum(
                entry['scale_factor'] == 0.0 for entry in entries),
            'boundaries': entries,
        }
        if is_main_process():
            output = Path(runner.work_dir) / self.output_file
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2) + '\n',
                              encoding='utf-8')
            runner.logger.info(
                'Tessera inference calibration: residual_scale=%.6g '
                'disabled=%s boundaries=%d report=%s', self.residual_scale,
                list(self.disabled_modules), len(entries), output)


__all__ = [
    'TesseraInferenceAblationHook',
    'ablate_tessera_boundaries',
    'normalise_disabled_modules',
    'scale_tessera_boundaries',
]
