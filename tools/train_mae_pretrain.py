#!/usr/bin/env python
"""
MAE Pretrain Training Script for YOLO-World Backbone Enhancement.

This script performs MAE-based pretraining on the YOLO-World backbone
before detection fine-tuning.

Usage:
    # Single GPU
    PYTHONPATH=".:third_party/mmyolo:$PYTHONPATH" python tools/train_mae_pretrain.py

    # Multi GPU
    PYTHONPATH=".:third_party/mmyolo:$PYTHONPATH" bash tools/train.sh \
        configs/pretrain/mae_pretrain_v2_l_obj365.py 2
"""
import argparse
import os
import sys

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'third_party', 'mmyolo'))

from mmengine.config import Config, DictAction
from mmengine.runner import Runner
from mmengine.logging import print_log

import mmyolo
from mmyolo.utils import register_all_modules as mmyolo_register_all
from mmyolo.utils.collect_env import collect_env

import yolo_world
import maeovd  # noqa: F401 - register maeovd modules


def parse_args():
    parser = argparse.ArgumentParser(
        description='MAE Pretrain YOLO-World Backbone')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/pretrain/mae_pretrain_v2_l_obj365.py',
        help='train config file path')
    parser.add_argument(
        '--work-dir',
        type=str,
        default=None,
        help='the dir to save logs and models')
    parser.add_argument(
        '--resume',
        action='store_true',
        default=False,
        help='resume from the latest checkpoint in the work_dir')
    parser.add_argument(
        '--amp',
        action='store_true',
        default=False,
        help='enable automatic mixed precision training')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument(
        '--local_rank',
        type=int,
        default=0,
        help='used for distributed training')
    parser.add_argument(
        '--dump-backbone-only',
        action='store_true',
        default=False,
        help='dump only backbone weights from checkpoint after training')
    parser.add_argument(
        '--extract-backbone-from',
        type=str,
        default=None,
        help='extract backbone weights from a checkpoint')
    args = parser.parse_args()

    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args


def extract_backbone_weights(checkpoint_path: str, output_path: str = None):
    """
    Extract backbone weights from a checkpoint.

    Args:
        checkpoint_path: Path to the checkpoint file
        output_path: Path to save the backbone weights (default: <work_dir>/backbone_weights.pth)
    """
    import torch

    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    # Filter to only backbone keys
    backbone_state = {}
    for key, value in state_dict.items():
        if key.startswith('backbone.'):
            backbone_state[key] = value

    if not backbone_state:
        print("Warning: No backbone weights found in checkpoint!")
        return None

    if output_path is None:
        work_dir = os.path.dirname(checkpoint_path)
        output_path = os.path.join(work_dir, 'backbone_weights.pth')

    print(f"Saving backbone weights to {output_path}")
    torch.save(backbone_state, output_path)

    # Also save with epoch info if available
    if 'meta' in checkpoint and 'epoch' in checkpoint['meta']:
        epoch = checkpoint['meta']['epoch']
        output_with_epoch = output_path.replace('.pth', f'_epoch{epoch}.pth')
        print(f"Saving backbone weights (epoch {epoch}) to {output_with_epoch}")
        torch.save(backbone_state, output_with_epoch)

    print(f"Extracted {len(backbone_state)} backbone weight tensors")
    return output_path


def main():
    args = parse_args()

    # Register all modules
    mmyolo_register_all()
    register_all_modules()  # This is called inside yolo_world import too

    # Load config
    cfg = Config.fromfile(args.config)

    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = './work_dirs/mae_pretrain_v2l_obj365'

    # Handle AMP
    if args.amp:
        cfg.optim_wrapper.type = 'AmpOptimWrapper'
        cfg.optim_wrapper.loss_scale = 'dynamic'

    # Handle resume
    if args.resume:
        cfg.resume = True
        if cfg.get('resume_from', None) is None:
            import glob
            ckpt_pattern = os.path.join(cfg.work_dir, '*.pth')
            ckpts = sorted(glob.glob(ckpt_pattern))
            if ckpts:
                cfg.resume_from = ckpts[-1]
                print(f"Resuming from {cfg.resume_from}")

    # Launch training
    launcher = args.launcher
    if launcher != 'none':
        raise NotImplementedError("Distributed launcher not implemented. Use launcher='none'.")

    # Add worker init function
    cfg.train_dataloader['worker_init_fn'] = dict(
        type='worker_init_with_modules',
        num_workers=cfg.train_dataloader.get('num_workers', 0),
        rank=0,
        seed=0,
    )

    # Build and run
    runner = Runner.from_cfg(cfg)
    runner.train()

    # Extract backbone weights after training
    if args.dump_backbone_only or args.extract_backbone_from:
        ckpt_path = args.extract_backbone_from or os.path.join(
            cfg.work_dir, 'epoch_*.pth')
        if '*' in ckpt_path:
            import glob
            ckpts = sorted(glob.glob(ckpt_path))
            ckpt_path = ckpts[-1] if ckpts else None

        if ckpt_path and os.path.exists(ckpt_path):
            extract_backbone_weights(ckpt_path)
        else:
            print(f"Warning: Could not find checkpoint at {ckpt_path}")

    print("Training completed!")


def register_all_modules():
    """Register all custom modules."""
    # This ensures all custom modules are registered
    import maeovd.models.necks  # noqa: F401
    import maeovd.engine_hooks  # noqa: F401
    from maeovd.models.necks.tessera_pan import TesseraPAN  # noqa: F401
    from maeovd.models.necks.bitl_pan import BiTLPAN  # noqa: F401


if __name__ == '__main__':
    main()
