"""Keep BatchNorm running statistics fixed during controlled fine-tuning."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Dict

import torch
from mmengine.dist import is_main_process
from mmengine.hooks import Hook
from mmengine.registry import HOOKS
from torch.nn.modules.batchnorm import _BatchNorm


@HOOKS.register_module()
class FreezeBatchNormStatsHook(Hook):
    """Freeze and audit every BatchNorm running-statistics buffer.

    Setting a parameter group's learning rate to zero does not freeze
    ``running_mean``, ``running_var``, or ``num_batches_tracked``. This hook
    keeps BatchNorm modules in eval mode before every training iteration and
    verifies at the end of training that all snapshotted buffers are exactly
    unchanged. Affine parameters remain trainable when their optimizer group
    has a non-zero learning rate.
    """

    priority = 'VERY_HIGH'

    def __init__(self,
                 output_file: str = 'batch_norm_freeze.json',
                 fail_on_changed: bool = True) -> None:
        self.output_file = output_file
        self.fail_on_changed = bool(fail_on_changed)
        self._initial: Dict[str, torch.Tensor] = {}
        self._module_count = 0

    @staticmethod
    def _unwrap_model(model):
        return model.module if hasattr(model, 'module') else model

    @staticmethod
    def _buffer_key(module_name: str, buffer_name: str) -> str:
        prefix = f'{module_name}.' if module_name else ''
        return f'{prefix}{buffer_name}'

    def _batch_norm_modules(self, runner):
        model = self._unwrap_model(runner.model)
        return [(name, module) for name, module in model.named_modules()
                if isinstance(module, _BatchNorm)]

    def _set_eval(self, runner) -> None:
        for _, module in self._batch_norm_modules(runner):
            module.eval()

    @staticmethod
    def _resolve_dataset_annotation(dataset) -> str:
        while isinstance(dataset, Mapping):
            annotation = dataset.get('ann_file')
            if annotation is not None:
                path = Path(annotation)
                if not path.is_absolute() and dataset.get('data_root'):
                    path = Path(dataset['data_root']) / path
                return str(path.resolve())
            dataset = dataset.get('dataset')
        raise ValueError('training dataset has no resolvable annotation')

    def _training_provenance(self, runner):
        cfg = getattr(runner, 'cfg', None)
        if cfg is None:
            return None
        return {
            'config': str(Path(cfg.filename).resolve()),
            'load_from': str(Path(cfg.load_from).resolve()),
            'train_annotation': self._resolve_dataset_annotation(
                cfg.train_dataloader.dataset),
            'seed': int(cfg.randomness.seed),
            'batch_size_per_gpu': int(cfg.train_dataloader.batch_size),
            'max_iters': int(cfg.train_cfg.max_iters),
            'base_lr': float(cfg.optim_wrapper.optimizer.lr),
            'work_dir': str(Path(runner.work_dir).resolve()),
        }

    def before_train(self, runner) -> None:
        modules = self._batch_norm_modules(runner)
        self._module_count = len(modules)
        for module_name, module in modules:
            for buffer_name in (
                    'running_mean', 'running_var', 'num_batches_tracked'):
                buffer = getattr(module, buffer_name, None)
                if buffer is None:
                    continue
                key = self._buffer_key(module_name, buffer_name)
                self._initial[key] = buffer.detach().cpu().clone()
        self._set_eval(runner)

    def before_train_epoch(self, runner) -> None:
        self._set_eval(runner)

    def before_train_iter(self,
                          runner,
                          batch_idx: int,
                          data_batch=None) -> None:
        # Some loops or model wrappers call ``train()`` again between epochs.
        self._set_eval(runner)

    def _build_report(self, runner) -> dict:
        current = {}
        for module_name, module in self._batch_norm_modules(runner):
            for buffer_name in (
                    'running_mean', 'running_var', 'num_batches_tracked'):
                buffer = getattr(module, buffer_name, None)
                if buffer is None:
                    continue
                current[self._buffer_key(module_name, buffer_name)] = buffer

        changed = {}
        missing = []
        for name, initial in self._initial.items():
            if name not in current:
                missing.append(name)
                continue
            value = current[name].detach().cpu()
            if torch.equal(value, initial):
                continue
            delta = value.to(torch.float64) - initial.to(torch.float64)
            changed[name] = {
                'max_abs_change': float(delta.abs().max().item()),
                'changed_elements': int(torch.count_nonzero(delta).item()),
            }

        return {
            'schema_version': 1,
            'iterations': int(runner.iter),
            'batch_norm_modules': self._module_count,
            'snapshotted_buffers': len(self._initial),
            'all_stats_unchanged': not changed and not missing,
            'changed_buffers': changed,
            'missing_buffers': missing,
            'training_provenance': self._training_provenance(runner),
        }

    def after_train(self, runner) -> None:
        report = self._build_report(runner)
        if is_main_process():
            output = Path(runner.work_dir) / self.output_file
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2) + '\n',
                              encoding='utf-8')
            runner.logger.info(
                'BatchNorm freeze report: %s (modules=%d, buffers=%d, '
                'unchanged=%s)', output, report['batch_norm_modules'],
                report['snapshotted_buffers'], report['all_stats_unchanged'])

        if self.fail_on_changed and not report['all_stats_unchanged']:
            names = sorted(set(report['changed_buffers'])
                           | set(report['missing_buffers']))
            preview = names[:5]
            raise RuntimeError(
                'Frozen BatchNorm statistics changed: '
                f'{preview}' + (' ...' if len(names) > len(preview) else ''))


__all__ = ['FreezeBatchNormStatsHook']
