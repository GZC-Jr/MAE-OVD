#!/usr/bin/env python3
"""Measure paired detector forward time without consuming the audit split."""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time
from pathlib import Path
from typing import Dict, Iterable, Tuple

import torch
from mmengine.config import Config
from mmengine.runner import Runner
from mmyolo.utils import is_metainfo_lower

from yolo_world.utils.runner_safe_log_env import apply_safe_log_env_patch

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEVELOPMENT2 = (
    REPO_ROOT / 'data/tessera_pan_replacement_v1val/'
    'development2_annotations.json')
RESERVED_AUDIT3 = (
    REPO_ROOT / 'data/tessera_pan_replacement_v1val/'
    'audit3_annotations.json')


def _percentile(values: Iterable[float], percentile: float) -> float:
    values = sorted(values)
    if not values:
        raise ValueError('cannot calculate a percentile of no values')
    index = round((len(values) - 1) * percentile)
    return values[index]


def _validate_annotation(path: Path,
                         forbidden_annotations: Iterable[Path]) -> Path:
    path = path.resolve()
    forbidden = {RESERVED_AUDIT3.resolve()}
    forbidden.update(item.resolve() for item in forbidden_annotations)
    if path in forbidden:
        raise ValueError(
            'forward benchmark must not use a registered final audit split')
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _build_runner(config_path: Path, checkpoint: Path,
                  annotation_path: Path) -> Runner:
    cfg = Config.fromfile(config_path)
    cfg.load_from = str(checkpoint.resolve())
    cfg.test_dataloader.dataset.dataset.ann_file = str(annotation_path)
    cfg.test_evaluator.ann_file = str(annotation_path)
    cfg.test_dataloader.num_workers = 0
    cfg.test_dataloader.persistent_workers = False
    cfg.test_dataloader.batch_size = 1
    val_dataloader = cfg.get('val_dataloader')
    if val_dataloader is None:
        cfg.val_dataloader = {}
    is_metainfo_lower(cfg)
    if val_dataloader is None:
        cfg.val_dataloader = None
    apply_safe_log_env_patch()
    runner = Runner.from_cfg(cfg)
    runner.load_or_resume()
    return runner


def benchmark_arm(*,
                  config_path: Path,
                  checkpoint: Path,
                  annotation_path: Path,
                  warmup: int,
                  samples: int) -> Dict[str, object]:
    if warmup < 0 or samples <= 0:
        raise ValueError('warmup must be non-negative and samples positive')
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    gc.collect()
    torch.cuda.empty_cache()
    runner = _build_runner(config_path, checkpoint, annotation_path)
    dataloader = runner.build_dataloader(runner.cfg.test_dataloader)
    model = runner.model.cuda().eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    elapsed_ms = []
    with torch.inference_mode():
        for index, data in enumerate(dataloader):
            if index >= warmup + samples:
                break
            data = model.data_preprocessor(data, False)
            inputs = data['inputs']
            data_samples = data['data_samples']
            torch.cuda.synchronize()
            started = time.perf_counter()
            model._forward(inputs, data_samples)
            torch.cuda.synchronize()
            if index >= warmup:
                elapsed_ms.append((time.perf_counter() - started) * 1000.0)

    if len(elapsed_ms) != samples:
        raise RuntimeError(
            f'only benchmarked {len(elapsed_ms)} images; expected {samples}')
    result = {
        'config': str(config_path.resolve()),
        'checkpoint': str(checkpoint.resolve()),
        'batch_size': 1,
        'warmup_images': warmup,
        'measured_images': samples,
        'mean_ms_per_image': statistics.mean(elapsed_ms),
        'median_ms_per_image': statistics.median(elapsed_ms),
        'p90_ms_per_image': _percentile(elapsed_ms, 0.9),
        'images_per_second': 1000.0 / statistics.mean(elapsed_ms),
        'peak_allocated_mib': torch.cuda.max_memory_allocated() / 1024**2,
        'peak_reserved_mib': torch.cuda.max_memory_reserved() / 1024**2,
    }
    del runner, model, dataloader
    gc.collect()
    torch.cuda.empty_cache()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repvl-config', required=True, type=Path)
    parser.add_argument('--repvl-checkpoint', required=True, type=Path)
    parser.add_argument('--tessera-config', required=True, type=Path)
    parser.add_argument('--tessera-checkpoint', required=True, type=Path)
    parser.add_argument('--annotation', type=Path, default=DEFAULT_DEVELOPMENT2)
    parser.add_argument(
        '--forbidden-annotation',
        action='append',
        default=[],
        type=Path,
        help='additional final audit annotation that this benchmark must not load')
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--samples', type=int, default=200)
    parser.add_argument('--output', required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    annotation_path = _validate_annotation(
        args.annotation, args.forbidden_annotation)
    arms: Tuple[Tuple[str, Path, Path], ...] = (
        ('repvl', args.repvl_config, args.repvl_checkpoint),
        ('tessera', args.tessera_config, args.tessera_checkpoint),
    )
    results = {}
    for name, config_path, checkpoint in arms:
        results[name] = benchmark_arm(
            config_path=config_path,
            checkpoint=checkpoint,
            annotation_path=annotation_path,
            warmup=args.warmup,
            samples=args.samples)

    reference = results['repvl']
    candidate = results['tessera']
    report = {
        'schema_version': 1,
        'scope': (
            'forward-only detector benchmark on a preregistered non-audit '
            'annotation; no registered final audit image or annotation is loaded'),
        'annotation_file': str(annotation_path),
        'forbidden_annotations': sorted(
            {str(path.resolve()) for path in
             [RESERVED_AUDIT3, *args.forbidden_annotation]}),
        'device': torch.cuda.get_device_name(),
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'torch_version': torch.__version__,
        'cuda_version': torch.version.cuda,
        'arms': results,
        'tessera_vs_repvl': {
            'mean_latency_ratio': (
                candidate['mean_ms_per_image'] /
                reference['mean_ms_per_image']),
            'median_latency_ratio': (
                candidate['median_ms_per_image'] /
                reference['median_ms_per_image']),
            'throughput_ratio': (
                candidate['images_per_second'] /
                reference['images_per_second']),
            'peak_allocated_mib_delta': (
                candidate['peak_allocated_mib'] -
                reference['peak_allocated_mib']),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n',
                           encoding='utf-8')
    print(json.dumps(report['tessera_vs_repvl'], indent=2))
    print(f'forward-only benchmark: {args.output}')


if __name__ == '__main__':
    main()
