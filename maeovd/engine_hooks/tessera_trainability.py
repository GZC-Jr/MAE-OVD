"""Runtime audit for TesseraPAN gradient flow and parameter activation."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Optional

import torch
from mmengine.dist import is_main_process
from mmengine.hooks import Hook
from mmengine.registry import HOOKS


@HOOKS.register_module()
class TesseraTrainabilityHook(Hook):
    """Verify that every TesseraPAN module trains in a real detector run.

    The hook snapshots new-module parameters before training, observes their
    gradients, and writes ``tessera_trainability.json`` after training. With
    ``fail_on_inactive=True``, a missing/non-finite gradient or a module with
    no changed parameter fails the run instead of leaving a misleading
    checkpoint behind.
    """

    priority = 'LOWEST'
    MODULES = ('toa_sag', 'cmb', 'vlg_csp', 'tia')

    def __init__(self,
                 output_file: str = 'tessera_trainability.json',
                 fail_on_inactive: bool = True) -> None:
        self.output_file = output_file
        self.fail_on_inactive = bool(fail_on_inactive)
        self._parameters: Dict[str, torch.nn.Parameter] = {}
        self._module_for_parameter: Dict[str, str] = {}
        self._initial: Dict[str, torch.Tensor] = {}
        self._grad_nonzero: Dict[str, bool] = {}
        self._grad_finite: Dict[str, bool] = {}
        self._grad_max_abs: Dict[str, float] = {}
        self._handles = []

    @staticmethod
    def _unwrap_model(model):
        return model.module if hasattr(model, 'module') else model

    @classmethod
    def _module_name(cls, name: str) -> Optional[str]:
        if '.tessera_text_anchor.' in name:
            return 'tia'
        if '.cmb_reduce.' in name:
            return 'cmb'
        if '.toa_sag.' in name:
            return 'toa_sag'
        is_vlg_block = any(key in name for key in (
            '.fuse_td_blocks.', '.fuse_bu_blocks.'))
        if is_vlg_block and any(key in name for key in (
                '.txt_in.', '.txt_blocks.', '.out_proj.')):
            return 'vlg_csp'
        return None

    def _observe_gradient(self, name: str, grad: torch.Tensor) -> None:
        finite = bool(torch.isfinite(grad).all())
        self._grad_finite[name] = self._grad_finite[name] and finite
        if finite:
            maximum = float(grad.detach().abs().max().item())
            self._grad_max_abs[name] = max(
                self._grad_max_abs[name], maximum)
            self._grad_nonzero[name] = (
                self._grad_nonzero[name] or maximum > 0.0)

    def before_train(self, runner) -> None:
        model = self._unwrap_model(runner.model)
        for name, parameter in model.named_parameters():
            module_name = self._module_name(name)
            if module_name is None or not parameter.requires_grad:
                continue
            self._parameters[name] = parameter
            self._module_for_parameter[name] = module_name
            self._initial[name] = parameter.detach().cpu().clone()
            self._grad_nonzero[name] = False
            self._grad_finite[name] = True
            self._grad_max_abs[name] = 0.0
            self._handles.append(parameter.register_hook(
                lambda grad, parameter_name=name:
                self._observe_gradient(parameter_name, grad)))

        present = set(self._module_for_parameter.values())
        missing = sorted(set(self.MODULES) - present)
        if missing:
            raise RuntimeError(
                f'Tessera trainability audit found no parameters for: {missing}')

    def _build_report(self, runner) -> dict:
        modules = {}
        for module_name in self.MODULES:
            names = [name for name, owner in self._module_for_parameter.items()
                     if owner == module_name]
            changed = 0
            squared_l2 = 0.0
            max_abs_change = 0.0
            for name in names:
                delta = (self._parameters[name].detach().cpu()
                         - self._initial[name]).float()
                maximum = float(delta.abs().max().item())
                if maximum > 0.0:
                    changed += 1
                squared_l2 += float(delta.square().sum().item())
                max_abs_change = max(max_abs_change, maximum)

            gradient_seen = any(self._grad_nonzero[name] for name in names)
            gradients_finite = all(self._grad_finite[name] for name in names)
            max_abs_gradient = max(
                (self._grad_max_abs[name] for name in names), default=0.0)
            modules[module_name] = {
                'parameter_tensors': len(names),
                'changed_parameter_tensors': changed,
                'parameter_delta_l2': math.sqrt(squared_l2),
                'max_abs_parameter_change': max_abs_change,
                'nonzero_gradient_seen': gradient_seen,
                'gradients_finite': gradients_finite,
                'max_abs_gradient': max_abs_gradient,
                'active': bool(changed > 0 and gradient_seen
                               and gradients_finite),
            }

        return {
            'schema_version': 1,
            'iterations': int(runner.iter),
            'all_modules_active': all(
                result['active'] for result in modules.values()),
            'modules': modules,
        }

    def after_train(self, runner) -> None:
        report = self._build_report(runner)
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

        if is_main_process():
            output = Path(runner.work_dir) / self.output_file
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2) + '\n',
                              encoding='utf-8')
            runner.logger.info('Tessera trainability report: %s', output)
            for name, result in report['modules'].items():
                runner.logger.info(
                    'Tessera module %-8s active=%s changed=%d/%d '
                    'delta_l2=%.4e max_grad=%.4e finite=%s',
                    name, result['active'],
                    result['changed_parameter_tensors'],
                    result['parameter_tensors'],
                    result['parameter_delta_l2'],
                    result['max_abs_gradient'],
                    result['gradients_finite'])

        if self.fail_on_inactive and not report['all_modules_active']:
            inactive = [name for name, result in report['modules'].items()
                        if not result['active']]
            raise RuntimeError(
                f'Tessera modules failed trainability audit: {inactive}')
