#!/usr/bin/env python3
# MAE-OVD training entry — structural clone of YOLO-World/tools/train.py.
#
# Three customizations over YOLO-World:
#   1. Calls mmyolo.register_all_modules() so mmyolo transforms are reachable.
#      mmengine.Compose defaults to the mmengine parent registry; child
#      registry (mmyolo) registrations are invisible until DefaultScope is set.
#   2. Imports maeovd so BiTLPAN registers into mmyolo.MODELS.
#   3. Patches yolow_collate to be key-flexible and installs a custom
#      worker_init_fn that re-runs (1) inside every DataLoader subprocess.
#      Worker subprocesses start fresh — they need to re-register transforms
#      before Compose can resolve MultiModalMosaic / YOLOv5HSVRandomAug.
import argparse
import logging
import os
import os.path as osp

from mmengine.config import Config, DictAction
from mmengine.logging import print_log
from mmengine.runner import Runner

from yolo_world.utils.runner_safe_log_env import apply_safe_log_env_patch
from mmyolo.registry import RUNNERS
from mmyolo.utils import is_metainfo_lower


def _register_all():
    """Register all mmyolo + mmdet modules and set DefaultScope to 'mmyolo'."""
    from mmyolo.utils.setup_env import register_all_modules
    register_all_modules(init_default_scope=True)
    import maeovd.datasets.samplers.uav_class_balanced_sampler  # noqa: F401
    import maeovd.models.necks.bitl_pan    # noqa: F401
    import maeovd.models.necks.tessera_pan  # noqa: F401


# Run in the main process.
_register_all()


# ── Compatibility patch: key-flexible yolow_collate ────────────────────────────
def _patch_yolow_collate():
    """Make yolow_collate tolerant to mmdet version differences."""
    import torch
    import yolo_world.datasets.utils as utils_module
    from mmengine.dataset import COLLATE_FUNCTIONS

    def _safe_collate(data_batch, use_ms_training=False):
        batch_imgs, batch_bboxes_labels, batch_masks = [], [], []
        for i, item in enumerate(data_batch):
            img = None
            for key in ('inputs', 'img'):
                if key in item:
                    img = item[key]
                    break
            if img is None:
                raise KeyError(
                    f"Sample {i} has neither 'inputs' nor 'img'. "
                    f"Available keys: {list(item.keys())}"
                )
            if not isinstance(img, torch.Tensor):
                import numpy as np
                from mmcv.transforms import to_tensor
                if not img.flags.c_contiguous:
                    img = np.ascontiguousarray(img.transpose(2, 0, 1))
                    img = to_tensor(img)
                else:
                    img = to_tensor(img).permute(2, 0, 1).contiguous()
            batch_imgs.append(img)
            ds = item.get('data_samples') or item.get('data_sample')

            gt_bboxes = ds.gt_instances.bboxes.tensor
            gt_labels = ds.gt_instances.labels
            if 'masks' in ds.gt_instances:
                masks = ds.gt_instances.masks.to(
                    dtype=torch.bool, device=gt_bboxes.device)
                batch_masks.append(masks)
            batch_idx = gt_labels.new_full((len(gt_labels), 1), i)
            bboxes_labels = torch.cat(
                [batch_idx, gt_labels[:, None], gt_bboxes], dim=1)
            batch_bboxes_labels.append(bboxes_labels)

        collated = {
            'data_samples': {
                'bboxes_labels': torch.cat(batch_bboxes_labels, 0)
            }
        }
        if batch_masks:
            collated['data_samples']['masks'] = torch.cat(batch_masks, 0)

        if use_ms_training:
            inputs = batch_imgs
        else:
            inputs = torch.stack(batch_imgs, 0)
        collated['inputs'] = inputs

        ds0 = (data_batch[0].get('data_samples')
               or data_batch[0].get('data_sample'))
        if hasattr(ds0, 'texts'):
            collated['data_samples']['texts'] = [
                (x.get('data_samples') or x.get('data_sample')).texts
                for x in data_batch
            ]
        if hasattr(ds0, 'is_detection'):
            collated['data_samples']['is_detection'] = torch.tensor([
                getattr((x.get('data_samples') or x.get('data_sample')),
                        'is_detection', 1) for x in data_batch])
        return collated

    utils_module.yolow_collate = _safe_collate
    COLLATE_FUNCTIONS._module_dict.pop('yolow_collate', None)
    COLLATE_FUNCTIONS.register_module(
        name='yolow_collate', module=_safe_collate)


_patch_yolow_collate()


# ── Worker init: re-register modules in DataLoader worker subprocesses. ────────
def _worker_init_with_modules(worker_id, num_workers, rank, seed,
                              disable_subprocess_warning=False):
    """Worker init that re-runs module registration in each subprocess."""
    _register_all()
    _patch_yolow_collate()
    from mmengine.dataset.utils import worker_init_fn as _mmeng_init
    _mmeng_init(worker_id, num_workers, rank, seed,
                disable_subprocess_warning=disable_subprocess_warning)


# Expose as a FUNCTIONS-registry module so the runner can call it.
from mmengine.registry import FUNCTIONS  # noqa: E402
FUNCTIONS._module_dict.pop('worker_init_with_modules', None)
FUNCTIONS.register_module(
    name='worker_init_with_modules',
    module=_worker_init_with_modules,
)


def _worker_init_minimal(worker_id):
    """Minimal worker init: only the modules + collate patch, no seed.

    PyTorch DataLoader spawns workers via fork() with mp_start_method='fork'.
    With 'fork', the parent process state (registered modules, scope) IS
    inherited, so this fallback rarely fires. We still install it to be safe
    when 'spawn' is configured.
    """
    _register_all()
    _patch_yolow_collate()


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train MAE-OVD (YOLO-World + BiTL-PAN)')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument(
        '--amp', action='store_true', default=False,
        help='enable automatic-mixed-precision training')
    parser.add_argument(
        '--resume', nargs='?', type=str, const='auto',
        help='resume from checkpoint or auto from latest')
    parser.add_argument(
        '--cfg-options', nargs='+', action=DictAction,
        help='override settings in config, format: key=value')
    parser.add_argument(
        '--launcher', choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none', help='job launcher')
    parser.add_argument('--local-rank', '--local_rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join(
            './work_dirs', osp.splitext(osp.basename(args.config))[0])

    # Inject the worker_init_fn so DataLoader subprocesses re-register modules.
    # mmengine's runner partial-binds every kwarg we put here; it does NOT
    # auto-add rank/seed, so we set them to safe defaults.
    from mmengine.dist import get_rank
    cfg.train_dataloader['worker_init_fn'] = dict(
        type='worker_init_with_modules',
        num_workers=cfg.train_dataloader.get('num_workers', 0),
        rank=get_rank(),
        seed=0,
    )

    if args.amp:
        optim_wrapper = cfg.optim_wrapper.type
        if optim_wrapper == 'AmpOptimWrapper':
            print_log('AMP already enabled.',
                      logger='current', level=logging.WARNING)
        else:
            assert optim_wrapper == 'OptimWrapper', (
                '`--amp` requires OptimWrapper.')
            cfg.optim_wrapper.type = 'AmpOptimWrapper'
            cfg.optim_wrapper.loss_scale = 'dynamic'

    if args.resume == 'auto':
        cfg.resume = True
        cfg.load_from = None
    elif args.resume is not None:
        cfg.resume = True
        cfg.load_from = args.resume

    # is_metainfo_lower requires non-None val_dataloader; skip when disabled.
    if cfg.get('val_dataloader') is not None:
        is_metainfo_lower(cfg)
    apply_safe_log_env_patch()

    if 'runner_type' not in cfg:
        runner = Runner.from_cfg(cfg)
    else:
        runner = RUNNERS.build(cfg)

    runner.train()


if __name__ == '__main__':
    main()
