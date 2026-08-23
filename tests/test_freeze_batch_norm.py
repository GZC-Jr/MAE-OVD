"""Regression tests for controlled BatchNorm-statistics freezing."""
from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from maeovd.engine_hooks.freeze_batch_norm import FreezeBatchNormStatsHook


class _ToyModel(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(4)
        self.proj = nn.Conv2d(4, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.bn(x))


def _runner(model: nn.Module, work_dir, iterations: int = 3, cfg=None):
    return SimpleNamespace(
        model=model,
        work_dir=str(work_dir),
        iter=iterations,
        cfg=cfg,
        logger=logging.getLogger('test_freeze_batch_norm'))


def test_hook_freezes_stats_but_keeps_affine_trainable(tmp_path) -> None:
    torch.manual_seed(20)
    model = _ToyModel()
    runner = _runner(model, tmp_path)
    hook = FreezeBatchNormStatsHook()
    initial_mean = model.bn.running_mean.clone()
    initial_var = model.bn.running_var.clone()
    initial_batches = model.bn.num_batches_tracked.clone()
    initial_weight = model.bn.weight.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    model.train()
    hook.before_train(runner)
    for batch_idx in range(3):
        # Exercise the guard against loops that re-enter train mode.
        model.train()
        assert model.bn.training
        hook.before_train_iter(runner, batch_idx)
        assert not model.bn.training
        loss = model(torch.randn(2, 4, 5, 5)).square().mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    hook.after_train(runner)
    torch.testing.assert_close(model.bn.running_mean, initial_mean,
                               rtol=0, atol=0)
    torch.testing.assert_close(model.bn.running_var, initial_var,
                               rtol=0, atol=0)
    torch.testing.assert_close(model.bn.num_batches_tracked, initial_batches,
                               rtol=0, atol=0)
    assert not torch.equal(model.bn.weight, initial_weight)

    report = json.loads(
        (tmp_path / 'batch_norm_freeze.json').read_text(encoding='utf-8'))
    assert report['batch_norm_modules'] == 1
    assert report['snapshotted_buffers'] == 3
    assert report['all_stats_unchanged']
    assert report['changed_buffers'] == {}


def test_hook_fails_if_a_buffer_changes(tmp_path) -> None:
    model = _ToyModel()
    runner = _runner(model, tmp_path, iterations=1)
    hook = FreezeBatchNormStatsHook(fail_on_changed=True)
    hook.before_train(runner)
    model.bn.running_var.add_(1)

    with pytest.raises(RuntimeError, match='statistics changed'):
        hook.after_train(runner)

    report = json.loads(
        (tmp_path / 'batch_norm_freeze.json').read_text(encoding='utf-8'))
    assert not report['all_stats_unchanged']
    assert 'bn.running_var' in report['changed_buffers']


def test_hook_records_resolved_training_provenance(tmp_path) -> None:
    config = tmp_path / 'replacement.py'
    checkpoint = tmp_path / 'official.pth'
    annotation = tmp_path / 'train.json'
    for path in (config, checkpoint, annotation):
        path.write_text('', encoding='utf-8')
    cfg = SimpleNamespace(
        filename=str(config),
        load_from=str(checkpoint),
        train_dataloader=SimpleNamespace(
            batch_size=1,
            dataset={
                'dataset': {
                    'ann_file': annotation.name,
                    'data_root': str(tmp_path),
                },
            }),
        train_cfg=SimpleNamespace(max_iters=10000),
        optim_wrapper=SimpleNamespace(
            optimizer=SimpleNamespace(lr=1e-4)),
        randomness=SimpleNamespace(seed=3407))
    runner = _runner(_ToyModel(), tmp_path, iterations=10000, cfg=cfg)
    hook = FreezeBatchNormStatsHook()

    hook.before_train(runner)
    hook.after_train(runner)

    report = json.loads(
        (tmp_path / 'batch_norm_freeze.json').read_text(encoding='utf-8'))
    assert report['training_provenance'] == {
        'config': str(config.resolve()),
        'load_from': str(checkpoint.resolve()),
        'train_annotation': str(annotation.resolve()),
        'seed': 3407,
        'batch_size_per_gpu': 1,
        'max_iters': 10000,
        'base_lr': 1e-4,
        'work_dir': str(tmp_path.resolve()),
    }
