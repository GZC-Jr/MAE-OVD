#!/usr/bin/env python3
# MAE-OVD test entry (mirrors YOLO-World/tools/test.py).
import argparse
import copy
import os
import os.path as osp
import time
from collections.abc import Mapping
from pathlib import Path

import torch
from mmdet.engine.hooks.utils import trigger_visualization_hook
from mmengine.config import Config, ConfigDict, DictAction
from mmengine.evaluator import DumpResults
from mmengine.runner import Runner
from mmyolo.registry import RUNNERS
from mmyolo.utils import is_metainfo_lower

from yolo_world.utils.runner_safe_log_env import apply_safe_log_env_patch


def parse_args():
    parser = argparse.ArgumentParser(description='Test (and eval) MAE-OVD model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--work-dir', help='the directory to save the file containing evaluation metrics')
    parser.add_argument('--out', type=str, help='output result file (.pkl/.pickle)')
    parser.add_argument('--json-prefix', type=str, help='output json prefix (no eval)')
    parser.add_argument('--tta', action='store_true', help='test time augmentation')
    parser.add_argument('--show', action='store_true', help='show predictions')
    parser.add_argument('--deploy', action='store_true', help='switch to deploy mode')
    parser.add_argument('--show-dir', help='directory where painted images will be saved')
    parser.add_argument('--wait-time', type=float, default=2)
    parser.add_argument('--fps', action='store_true', help='measure inference FPS')
    parser.add_argument('--fps-max-iter', type=int, default=200)
    parser.add_argument(
        '--evidence-provenance',
        action='store_true',
        help='record effective evaluation inputs in the MMEngine config log')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm', 'mpi'], default='none')
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


def _resolve_annotation_path(annotation, data_root=None):
    path = Path(annotation)
    if not path.is_absolute() and data_root:
        path = Path(data_root) / path
    return path.resolve()


def _resolve_test_dataset_annotation(dataset):
    while isinstance(dataset, Mapping):
        annotation = dataset.get('ann_file')
        if annotation is not None:
            return _resolve_annotation_path(
                annotation, dataset.get('data_root'))
        dataset = dataset.get('dataset')
    raise ValueError(
        'evidence provenance requires one test dataset annotation')


def _record_evidence_provenance(cfg, args):
    evaluator = cfg.test_evaluator
    if not isinstance(evaluator, Mapping) or evaluator.get('ann_file') is None:
        raise ValueError(
            'evidence provenance requires one evaluator annotation')
    dataset_annotation = _resolve_test_dataset_annotation(
        cfg.test_dataloader.dataset)
    evaluator_annotation = _resolve_annotation_path(evaluator.ann_file)
    if dataset_annotation != evaluator_annotation:
        raise ValueError(
            'test dataset and evaluator annotations differ in evidence mode')

    # These top-level scalar assignments are emitted verbatim in the MMEngine
    # config log and are subsequently checked by the final evidence auditor.
    cfg.evidence_config_path = str(Path(args.config).resolve())
    cfg.evidence_checkpoint_path = str(Path(args.checkpoint).resolve())
    cfg.evidence_dataset_annotation = str(dataset_annotation)
    cfg.evidence_evaluator_annotation = str(evaluator_annotation)


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs', osp.splitext(osp.basename(args.config))[0])

    cfg.load_from = args.checkpoint

    if args.show or args.show_dir:
        cfg = trigger_visualization_hook(cfg, args)

    if args.deploy:
        cfg.custom_hooks.append(dict(type='SwitchToDeployHook'))

    if args.json_prefix is not None:
        cfg.merge_from_dict({
            'test_evaluator.format_only': True,
            'test_evaluator.outfile_prefix': args.json_prefix,
        })

    if args.evidence_provenance:
        _record_evidence_provenance(cfg, args)

    # mmyolo 0.6's helper does not accept an explicit ``None`` dataloader.
    # Test-only configs commonly disable training and validation, so check
    # only configured dataloaders instead of crashing before the runner is
    # built, then restore the semantic ``None`` values for Runner.
    train_dataloader = cfg.get('train_dataloader')
    val_dataloader = cfg.get('val_dataloader')
    if train_dataloader is None:
        cfg.train_dataloader = {}
    if val_dataloader is None:
        cfg.val_dataloader = {}
    is_metainfo_lower(cfg)
    if train_dataloader is None:
        cfg.train_dataloader = None
    if val_dataloader is None:
        cfg.val_dataloader = None
    apply_safe_log_env_patch()

    if args.tta:
        assert 'tta_model' in cfg, "Cannot find tta_model in config"
        cfg.model = ConfigDict(**cfg.tta_model, module=cfg.model)

    if 'runner_type' not in cfg:
        runner = Runner.from_cfg(cfg)
    else:
        runner = RUNNERS.build(cfg)

    if args.out is not None:
        assert args.out.endswith(('.pkl', '.pickle')), 'The dump file must be a pkl file.'
        runner.test_evaluator.metrics.append(DumpResults(out_file_path=args.out))

    runner.test()

    if args.fps:
        fps_dataloader_cfg = copy.deepcopy(cfg.test_dataloader)
        fps_dataloader_cfg['num_workers'] = 0
        fps_dataloader_cfg['batch_size'] = 1
        fps_dataloader_cfg['persistent_workers'] = False
        fps_loader = runner.build_dataloader(fps_dataloader_cfg)
        model = runner.model.cuda().eval()
        num_warmup = 5
        pure_inf_time = 0.0
        count_after_warmup = 0
        max_iter = args.fps_max_iter
        for i, data in enumerate(fps_loader):
            if count_after_warmup >= max_iter:
                break
            with torch.no_grad():
                data = model.data_preprocessor(data, False)
            batch_inputs = data['inputs']
            batch_data_samples = data['data_samples']
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.no_grad():
                model._forward(batch_inputs, batch_data_samples)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if i >= num_warmup:
                pure_inf_time += elapsed
                count_after_warmup += 1
        n = max(1, count_after_warmup)
        fps = n / pure_inf_time
        print(f'FPS (forward only): {fps:.1f} img/s, {1000.0 / fps:.1f} ms/img (batch=1, {n} iters)')


if __name__ == '__main__':
    main()
