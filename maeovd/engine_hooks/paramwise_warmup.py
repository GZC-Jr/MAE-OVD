"""Paramwise warmup hook for TesseraPAN's new modules.

Holds the **absolute ``lr``** of new TesseraPAN-specific parameters at 0
for the first ``warmup_epochs`` epochs (so they cannot drift the YOLO-World
text-visual alignment before they're meaningful), then ramps their ``lr``
linearly up to ``base_lr * lr_mult`` over ``ramp_epochs`` epochs.
After that the hook stops touching them and the main scheduler takes over.

Critical implementation note
----------------------------
``YOLOv5ParamSchedulerHook`` runs at ``LOW (70)`` priority in
``before_train_iter`` and **directly overwrites every param_group's ``lr``
field with ``np.interp``** -- it does NOT consult ``lr_mult``.

This hook (and ``BaselineParamwiseFreeze``) therefore both must override
the absolute ``lr`` (not just ``lr_mult``) and must run AFTER
``YOLOv5ParamSchedulerHook``. We achieve this by:

  1. setting ``priority = 'HIGHEST'`` (highest priority runs LAST in
     mmengine's numeric convention, where lower numbers run earlier),
  2. implementing ``before_train_iter`` so we re-apply our freeze /
     ramp value after the LR scheduler at every iteration.

Lr semantics
------------
Each new-module param group is constructed by the YOLO-World
optimizer constructor with:
    group['lr'] = base_lr * lr_mult
              =  base_lr * target_lr_mult  (for new modules)
              =  e.g. 1.25e-4 * 0.01 = 1.25e-6  (TesseraPAN default)

We capture this as ``orig_lr`` at ``before_train``. Each epoch we set:
    group['lr'] = orig_lr * ramp_fraction
where:
    ramp_fraction = 0                              during warmup_epochs
    ramp_fraction = (epoch - warmup_epochs) / ramp_epochs   during ramp
    ramp_fraction = 1                              after warmup+ramp

So at epoch 0 the lr is exactly 0 (the new modules don't move), and once
we exit the ramp it sits at the constructor's nominal lr.
"""
from __future__ import annotations

from typing import Dict

from mmengine.hooks import Hook
from mmengine.registry import HOOKS


@HOOKS.register_module()
class TesseraParamwiseWarmup(Hook):
    """Hold new-module lr at 0 for warmup_epochs, then ramp.

    Identifies TesseraPAN-specific parameters by substring matching
    against their fully-qualified names.
    """

    NEW_MODULE_KEYS = (
        'tessera_text_anchor',
        'cmb_reduce',
        'txt_in',
        'txt_blocks',
        'txt_self',
        'txt_q',
        'affinity_k',
        'affinity_v',
        'out_proj',
        'anchor_proj',
        'visual_to_anchor',
        'fuse_low',
        'fuse_high',
        'low_to_mid',
        'high_to_mid',
        'low_to_high',
        'high_to_low',
        'gate_low',
        'gate_high',
    )

    # We need to run AFTER YOLOv5ParamSchedulerHook (priority=LOW=70) so we
    # can overwrite the lr it just set in before_train_iter. LOWEST=100 is
    # the lowest priority (runs last) in mmengine's convention where lower
    # numeric priority values run first.
    priority = 'LOWEST'

    def __init__(self,
                 warmup_epochs: int = 5,
                 ramp_epochs: int = 5,
                 target_lr_mult: float = 0.1) -> None:
        if warmup_epochs < 0 or ramp_epochs < 0:
            raise ValueError('warmup_epochs and ramp_epochs must be >= 0')
        self.warmup_epochs = int(warmup_epochs)
        self.ramp_epochs = int(ramp_epochs)
        self.target_lr_mult = float(target_lr_mult)
        # Map id(tensor) -> fully-qualified name.
        self._param_id_to_name: Dict[int, str] = {}
        # Map group index -> the lr the YOLO-World constructor set for
        # this group (i.e. base_lr * lr_mult). The target_lr_mult arg is
        # retained only for backwards-compat documentation; the actual
        # ramp target is whatever the constructor wrote.
        self._orig_lr: Dict[int, float] = {}

    def _is_new_module_param(self, name: str) -> bool:
        return any(key in name for key in self.NEW_MODULE_KEYS)

    def _ensure_param_name_map(self, runner) -> None:
        if self._param_id_to_name:
            return
        model = runner.model
        if hasattr(model, 'module'):
            model = model.module
        for name, param in model.named_parameters(recurse=True):
            self._param_id_to_name[id(param)] = name

    def _name_of_group(self, group: dict) -> str:
        params = group.get('params', [])
        if not params:
            return ''
        return self._param_id_to_name.get(id(params[0]), '')

    def _ramp_fraction_for_epoch(self, epoch: int) -> float:
        """Return 0..1 fraction of nominal lr for new modules at this epoch."""
        if epoch < self.warmup_epochs:
            return 0.0
        if epoch < self.warmup_epochs + self.ramp_epochs:
            return (epoch - self.warmup_epochs) / max(self.ramp_epochs, 1)
        return 1.0

    def before_train(self, runner) -> None:
        self._ensure_param_name_map(runner)
        optim_wrapper = runner.optim_wrapper
        for i, group in enumerate(optim_wrapper.optimizer.param_groups):
            name = self._name_of_group(group)
            if self._is_new_module_param(name):
                self._orig_lr[i] = float(group.get('lr', 0.0))
        # Apply freeze for epoch 0 immediately.
        self._apply_warmup(runner, epoch=0)

    def before_train_epoch(self, runner) -> None:
        self._apply_warmup(runner, epoch=runner.epoch)

    def before_train_iter(self,
                          runner,
                          batch_idx: int,
                          data_batch=None) -> None:
        """Re-apply the warmup/ramp lr AFTER YOLOv5ParamSchedulerHook.

        The main scheduler runs first (priority=LOW=70) and resets
        ``group['lr']`` to its cosine ramp. We then overwrite that to
        the freeze / warmup target.
        """
        self._apply_warmup(runner, epoch=runner.epoch)

    def _apply_warmup(self, runner, epoch: int) -> None:
        """Set ``group['lr'] = orig_lr * ramp_fraction`` for new modules."""
        fraction = self._ramp_fraction_for_epoch(epoch)
        optim_wrapper = runner.optim_wrapper
        for i, group in enumerate(optim_wrapper.optimizer.param_groups):
            if i not in self._orig_lr:
                continue
            group['lr'] = fraction * self._orig_lr[i]

    def after_train(self, runner) -> None:
        # Restore the snapshot so re-runs from the same process get a
        # clean slate (defensive; not required for single-run training).
        for i, lr in self._orig_lr.items():
            runner.optim_wrapper.optimizer.param_groups[i]['lr'] = lr