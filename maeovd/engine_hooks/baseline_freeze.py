"""Baseline-param freeze hook — reverse mirror of TesseraParamwiseWarmup.

Stage A (epoch 0-3): holds BASELINE parameters (YOLO-World pretrained
weights) at ``lr=0`` so they are not updated, while the new
TesseraPAN modules (zero-initialised) learn the data distribution.

Stage B (epoch 3-13): linearly ramps baseline ``lr`` from 0 back to
``initial_lr`` (``base_lr * initial_lr_mult``), so the inherited
RepVL-PAN topology and the YOLO-World head blend back in gradually
instead of being jerked on at full lr.

Stage C (epoch 13+): baseline runs at its nominal lr (the one
recorded at ``before_train`` from the param_groups) and the
TesseraParamwiseWarmup / main scheduler take over.

Critical implementation note
----------------------------
``YOLOv5ParamSchedulerHook`` runs at ``LOW (70)`` priority in
``before_train_iter`` and **overwrites every param_group's ``lr``
field with ``np.interp``**, ignoring any ``lr_mult`` mutation.

Earlier versions of this hook (and ``TesseraParamwiseWarmup``) only
touched ``lr_mult`` — but ``YOLOv5ParamSchedulerHook`` does not look
at ``lr_mult`` at all, so those changes never reached the optimizer.

To be effective this hook must therefore run **after**
``YOLOv5ParamSchedulerHook`` at every iteration. We do that by:

  1. setting ``priority = HIGHEST (0)`` (highest hook priority runs
     *last* in mmengine's numeric priority convention), AND
  2. running in ``before_train_iter`` (per-iter, after the LR
     scheduler) to overwrite ``group['lr']`` to the freeze / ramp
     target.

We also run at ``before_train`` (so the lr is locked before the first
optimizer step) and at ``before_train_epoch`` (so freezing survives the
``before_train_iter`` overwrite without needing a per-iter hook).

Identifying baseline params
----------------------------
``mmengine``'s ``DefaultOptimWrapperConstructor`` does NOT add a ``name``
field to the param_group dicts. So we walk ``runner.model.named_parameters``
to build a ``id(tensor) → fq_name`` map. Unwrapping DDP via
``runner.model.module`` is required if the runner has wrapped the model.

Usage
-----
In any TesseraPAN config::

    custom_imports = dict(
        imports=['yolo_world', 'maeovd.models.necks.tessera_pan',
                 'maeovd.engine_hooks.paramwise_warmup',
                 'maeovd.engine_hooks.baseline_freeze'],
        allow_failed_imports=False,
    )

    custom_hooks = [
        dict(type='EMAHook', ...),
        dict(type='TesseraParamwiseWarmup',
             warmup_epochs=3, ramp_epochs=10, target_lr_mult=0.01),
        dict(type='BaselineParamwiseFreeze',
             freeze_epochs=3, ramp_epochs=10, priority='HIGHEST'),
    ]
"""
from __future__ import annotations

from typing import Dict, Optional

from mmengine.hooks import Hook
from mmengine.registry import HOOKS

from maeovd.engine_hooks.paramwise_warmup import TesseraParamwiseWarmup


@HOOKS.register_module()
class BaselineParamwiseFreeze(Hook):
    """Hold baseline (pretrained) parameters at lr=0, then ramp back.

    A parameter is considered "baseline" iff:

    * its fully-qualified name starts with one of the baseline roots
      (``backbone.image_model``, ``neck.``, ``bbox_head.``), AND
    * it is NOT inside one of the new-module sub-trees listed in
      ``TesseraParamwiseWarmup.NEW_MODULE_KEYS`` (those are the
      TesseraPAN-specific parameters that should learn first), AND
    * it is NOT inside ``backbone.text_model`` (already frozen by the
      backbone's own ``frozen_modules=['all']`` mechanism).
    """

    BASELINE_ROOTS = ('backbone.image_model', 'neck.', 'bbox_head.')
    # Sub-modules that ARE baseline roots but where we deliberately keep the
    # original custom-keys-defined lr_mult (slow learning) rather than freeze
    # them. cls_contrasts / logit_scale are the CLIP alignment side of the
    # YOLOWorld head -- they should keep their ``lr_mult`` settings and not
    # be overwritten by our freeze.
    BASELINE_EXCLUDE_KEYS = (
        'bbox_head.head_module.cls_contrasts',
        'bbox_head.head_module.logit_scale',
    )

    # We need to run AFTER YOLOv5ParamSchedulerHook (priority=LOW=70) so we
    # can overwrite the lr it just set in before_train_iter. LOWEST=100 is
    # the lowest priority (runs last) in mmengine's convention where lower
    # numeric priority values run first.
    priority = 'LOWEST'

    def __init__(self,
                 freeze_epochs: int = 3,
                 ramp_epochs: int = 10) -> None:
        if freeze_epochs < 0 or ramp_epochs < 0:
            raise ValueError('freeze_epochs and ramp_epochs must be >= 0')
        self.freeze_epochs = int(freeze_epochs)
        self.ramp_epochs = int(ramp_epochs)
        # Map id(tensor) -> fully-qualified name, populated lazily.
        self._param_id_to_name: Dict[int, str] = {}
        # Map group index -> base lr (the lr recorded before any freeze).
        self._orig_lr: Dict[int, float] = {}

    def _is_baseline_param(self, name: str) -> bool:
        if not name.startswith(self.BASELINE_ROOTS):
            return False
        if name.startswith('backbone.text_model'):
            return False
        if any(name.startswith(k) for k in self.BASELINE_EXCLUDE_KEYS):
            return False
        if any(k in name for k in TesseraParamwiseWarmup.NEW_MODULE_KEYS):
            return False
        return True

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

    def _target_lr_for_epoch(self, epoch: int, orig_lr: float) -> float:
        """Compute the target lr for a baseline param group at this epoch."""
        if epoch < self.freeze_epochs - 1:    # epoch 0,1,2 → freeze fully
            return 0.0
        if epoch < self.freeze_epochs + self.ramp_epochs - 1:
            # ramp_epochs = number of epochs actually ramping. Spread
            # across the epochs [freeze_epochs-1, freeze_epochs+ramp_epochs-2].
            progress = (epoch - (self.freeze_epochs - 1)) / max(
                self.ramp_epochs, 1)
            # Clamp in case epoch sits exactly on the boundary.
            progress = min(max(progress, 0.0), 1.0)
            return orig_lr * progress
        return orig_lr

    def before_train(self, runner) -> None:
        self._ensure_param_name_map(runner)
        optim_wrapper = runner.optim_wrapper
        # Snapshot the *current* lr as the baseline. YOLOv5ParamSchedulerHook
        # may have just set initial_lr via setdefault(); we capture whatever
        # the constructor computed (base_lr * lr_mult).
        for i, group in enumerate(optim_wrapper.optimizer.param_groups):
            name = self._name_of_group(group)
            if self._is_baseline_param(name):
                self._orig_lr[i] = float(group.get('lr', 0.0))
        # Apply freeze for epoch 0 immediately.
        self._apply_freeze_for_epoch(runner, epoch=0)

    def before_train_epoch(self, runner) -> None:
        self._apply_freeze_for_epoch(runner, epoch=runner.epoch)

    def before_train_iter(self, runner, batch_idx: int, data_batch=None) -> None:
        """Overwrite baseline lr AFTER YOLOv5ParamSchedulerHook.

        Without this, the lr the scheduler just set is what reaches
        the optimizer step. With this, we restore the freeze/ramp target.
        """
        self._apply_freeze_for_epoch(runner, epoch=runner.epoch)

    def _apply_freeze_for_epoch(self, runner, epoch: int) -> None:
        optim_wrapper = runner.optim_wrapper
        for i, group in enumerate(optim_wrapper.optimizer.param_groups):
            if i not in self._orig_lr:
                continue
            target_lr = self._target_lr_for_epoch(epoch, self._orig_lr[i])
            group['lr'] = target_lr

    def after_train(self, runner) -> None:
        # Restore the snapshot so re-runs from the same process get a
        # clean slate (defensive; not required for single-run training).
        for i, lr in self._orig_lr.items():
            runner.optim_wrapper.optimizer.param_groups[i]['lr'] = lr