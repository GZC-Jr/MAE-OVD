#!/usr/bin/env python3
"""Combine locked Objects365/LVIS replacement evidence into one verdict.

This tool does not run inference. It verifies that the immutable manifest is
unchanged, that each final metric report used the registered checkpoints and
audit work roots, and that both domains have a controlled forward-only report.
It intentionally reports efficiency rather than imposing an undisclosed speed
threshold: the replacement claim must disclose the measured cost alongside
accuracy, not hide an unfavorable ratio behind a post-hoc threshold.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Mapping

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from audit_tessera_smoke_metrics import (
    audit_multiseed_replacement,
    parse_metrics,
)
from pre_register_tessera_replacement import verify_manifest

METRIC_ORDERS = {
    'objects365': ['AP', 'AP50', 'AP75', 'APs', 'APm', 'APl'],
    'lvis': ['AP', 'AP50', 'AP75', 'APs', 'APm', 'APl', 'APr', 'APc', 'APf'],
}
METRIC_PROFILES = {
    'objects365': 'coco',
    'lvis': 'lvis',
}
FILE_LABELS = {
    'objects365': {
        'repvl': 'objects365_repvl_config',
        'tessera': 'objects365_tessera_config',
    },
    'lvis': {
        'repvl': 'lvis_repvl_config',
        'tessera': 'lvis_tessera_config',
    },
}
FORWARD_ANNOTATION_LABELS = {
    'objects365': 'objects365_development2_annotation',
    'lvis': 'lvis_train_annotation',
}
TRAIN_ANNOTATION_LABELS = {
    'objects365': 'objects365_train_annotation',
    'lvis': 'lvis_train_annotation',
}
FORWARD_SCOPE = (
    'forward-only detector benchmark on a preregistered non-audit '
    'annotation; no registered final audit image or annotation is loaded')


def _load_json(path: Path) -> dict:
    with path.open(encoding='utf-8') as input_file:
        return json.load(input_file)


def _write_new_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o664)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as output_file:
        json.dump(payload, output_file, indent=2)
        output_file.write('\n')


def _relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _literal_assignment(log_text: str, log_path: Path, name: str) -> object:
    pattern = re.compile(rf'^{re.escape(name)}\s*=\s*(.*)$')
    lines = log_text.splitlines()
    matches = [
        (index, match.group(1))
        for index, line in enumerate(lines)
        if (match := pattern.match(line)) is not None
    ]
    if len(matches) != 1:
        raise ValueError(
            f'expected one {name} record in {log_path}, found {len(matches)}')
    index, expression = matches[0]
    last_error = None
    for continuation in lines[index + 1:index + 21]:
        try:
            return ast.literal_eval(expression)
        except (SyntaxError, ValueError) as error:
            last_error = error
        expression += f'\n{continuation}'
    try:
        return ast.literal_eval(expression)
    except (SyntaxError, ValueError) as error:
        raise ValueError(f'invalid {name} record in {log_path}') from (
            last_error or error)


def _validate_log_provenance(log_path: Path, expected_checkpoint: Path,
                             expected_config: Path,
                             expected_annotation: Path) -> None:
    if not log_path.is_file():
        raise FileNotFoundError(log_path)
    log_text = log_path.read_text(encoding='utf-8')
    expected = {
        'load_from': expected_checkpoint,
        'evidence_checkpoint_path': expected_checkpoint,
        'evidence_config_path': expected_config,
        'evidence_dataset_annotation': expected_annotation,
        'evidence_evaluator_annotation': expected_annotation,
    }
    for name, expected_path in expected.items():
        recorded = _literal_assignment(log_text, log_path, name)
        if not isinstance(recorded, str):
            raise ValueError(f'{name} is not a path string in {log_path}')
        if Path(recorded).resolve() != expected_path.resolve():
            raise ValueError(
                f'evaluation used the wrong {name}: {log_path}')


def _normalise_metrics(metrics: Mapping[str, object], order: list) -> dict:
    if set(metrics) != set(order):
        raise ValueError('metric report has malformed metric values')
    values = {name: float(metrics[name]) for name in order}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError('metric report has non-finite metric values')
    return values


def _validate_logged_metrics(log_path: Path, metric_profile: str,
                             expected_metrics: Mapping[str, object],
                             order: list) -> None:
    parsed = parse_metrics(
        log_path.read_text(encoding='utf-8'), metric_profile)
    actual = {name: float(parsed[name]) for name in order}
    if actual != _normalise_metrics(expected_metrics, order):
        raise ValueError(f'metric report disagrees with its source log: {log_path}')


def _expected_evaluation_roots(manifest: Mapping[str, object],
                               domain: str) -> dict:
    evaluations = manifest.get('expected_evaluations', {})
    roots = evaluations.get(domain)
    if not isinstance(roots, Mapping):
        raise ValueError(f'manifest lacks expected {domain} evaluation roots')
    return roots


def _validate_metric_report(report_path: Path, manifest: Mapping[str, object],
                            domain: str) -> dict:
    report = _load_json(report_path)
    expected_report = Path(manifest['expected_metric_reports'][domain])
    if report_path.resolve() != expected_report.resolve():
        raise ValueError(f'{domain} metric report path is not preregistered')
    expected_profile = METRIC_PROFILES[domain]
    expected_order = METRIC_ORDERS[domain]
    seeds = [str(seed) for seed in manifest['protocol']['seeds']]
    if set(report.get('seeds', {})) != set(seeds):
        raise ValueError(f'{domain} metric report does not contain every seed')
    policy = manifest.get('protocol', {}).get('metric_audit', {})
    required_policy = {
        'reported_precision_tolerance',
        'minimum_seed_count',
        'bootstrap_samples',
        'bootstrap_confidence',
        'bootstrap_seed',
    }
    if set(policy) != required_policy:
        raise ValueError('manifest has a malformed metric-audit policy')

    roots = _expected_evaluation_roots(manifest, domain)
    logs = report.get('logs', {})
    initial_log = logs.get('official_initial')
    if not initial_log or not _relative_to(Path(initial_log), Path(roots['initial'])):
        raise ValueError(f'{domain} initial evaluation log is outside its lock root')
    audit_key = 'objects365_audit3' if domain == 'objects365' else 'lvis_minival'
    audit_annotation = Path(manifest['audits'][audit_key]['annotation_file'])
    official_checkpoint = Path(manifest['files']['official_checkpoint']['path'])
    repvl_config = Path(manifest['files'][FILE_LABELS[domain]['repvl']]['path'])
    _validate_log_provenance(
        Path(initial_log), official_checkpoint, repvl_config, audit_annotation)
    _validate_logged_metrics(
        Path(initial_log), expected_profile, report.get('official_initial', {}),
        expected_order)

    seed_logs = logs.get('seeds', {})
    seed_metrics = {}
    for seed in seeds:
        recorded = seed_logs.get(seed)
        expected = roots['seeds'].get(seed)
        if not isinstance(recorded, Mapping) or not isinstance(expected, Mapping):
            raise ValueError(f'{domain} lacks registered logs for seed {seed}')
        for arm in ('repvl', 'tessera'):
            log_path = recorded.get(arm)
            root = expected.get(arm)
            if not log_path or not root or not _relative_to(
                    Path(log_path), Path(root)):
                raise ValueError(
                    f'{domain} {seed} {arm} log is outside its lock root')
            expected_checkpoint = Path(
                manifest['expected_checkpoints'][domain][seed][arm])
            expected_config = Path(
                manifest['files'][FILE_LABELS[domain][arm]]['path'])
            _validate_log_provenance(
                Path(log_path), expected_checkpoint, expected_config,
                audit_annotation)
            metrics = report['seeds'][seed].get('metrics', {}).get(arm, {})
            _validate_logged_metrics(
                Path(log_path), expected_profile, metrics, expected_order)
        seed_metrics[seed] = report['seeds'][seed]['metrics']

    recomputed = audit_multiseed_replacement(
        official_initial=report.get('official_initial', {}),
        seed_runs=seed_metrics,
        tolerance=policy['reported_precision_tolerance'],
        bootstrap_samples=int(policy['bootstrap_samples']),
        bootstrap_confidence=policy['bootstrap_confidence'],
        bootstrap_seed=int(policy['bootstrap_seed']),
        min_seeds=int(policy['minimum_seed_count']),
        metric_names=tuple(expected_order),
        metric_profile=expected_profile)
    if set(report) != set(recomputed) | {'logs'}:
        raise ValueError(f'{domain} metric report has unexpected fields')
    for key, value in recomputed.items():
        if report.get(key) != value:
            raise ValueError(
                f'{domain} metric report failed deterministic recomputation: {key}')
    return {
        'report': str(report_path.resolve()),
        'decision': report['decision'],
        'passed': bool(report['passed']),
        'metric_profile': expected_profile,
        'metric_order': expected_order,
        'seed_count': len(seeds),
    }


def _validate_forward_report(report_path: Path, manifest: Mapping[str, object],
                             domain: str) -> dict:
    report = _load_json(report_path)
    expected_path = Path(manifest['expected_forward_benchmarks'][domain])
    if report_path.resolve() != expected_path.resolve():
        raise ValueError(f'{domain} forward report path is not preregistered')
    if report.get('schema_version') != 1 or report.get('scope') != FORWARD_SCOPE:
        raise ValueError(f'{domain} forward report has an unexpected schema')
    annotation = Path(report.get('annotation_file', ''))
    expected_annotation = Path(
        manifest['files'][FORWARD_ANNOTATION_LABELS[domain]]['path'])
    if annotation.resolve() != expected_annotation.resolve():
        raise ValueError(f'{domain} forward report used the wrong annotation')
    audit_key = 'objects365_audit3' if domain == 'objects365' else 'lvis_minival'
    audit_annotation = Path(manifest['audits'][audit_key]['annotation_file'])
    if expected_annotation.resolve() == audit_annotation.resolve():
        raise ValueError(f'{domain} benchmark annotation is a final audit split')
    forbidden_values = report.get('forbidden_annotations', [])
    if not isinstance(forbidden_values, list):
        raise ValueError(f'{domain} forward report has malformed forbidden paths')
    forbidden = {Path(path).resolve() for path in forbidden_values}
    if audit_annotation.resolve() not in forbidden:
        raise ValueError(f'{domain} forward report did not forbid its audit split')
    for key in ('device', 'cuda_visible_devices', 'torch_version',
                'cuda_version'):
        if not isinstance(report.get(key), str) or not report[key]:
            raise ValueError(f'{domain} forward report lacks hardware field {key}')
    arms = report.get('arms', {})
    if set(arms) != {'repvl', 'tessera'}:
        raise ValueError(f'{domain} forward report has malformed arms')
    benchmark_seed = str(manifest['protocol']['seeds'][0])
    expected_runs = manifest['expected_checkpoints'][domain][benchmark_seed]
    policy = manifest.get('protocol', {}).get('forward_benchmark', {})
    if set(policy) != {
            'batch_size', 'warmup_images_per_arm',
            'measured_images_per_arm'}:
        raise ValueError('manifest has a malformed forward-benchmark policy')
    for arm in ('repvl', 'tessera'):
        measured = arms.get(arm)
        if not isinstance(measured, Mapping):
            raise ValueError(f'{domain} forward report lacks the {arm} arm')
        expected_config = Path(
            manifest['files'][FILE_LABELS[domain][arm]]['path']).resolve()
        if Path(measured.get('config', '')).resolve() != expected_config:
            raise ValueError(f'{domain} forward report has the wrong {arm} config')
        if Path(measured.get('checkpoint', '')).resolve() != Path(
                expected_runs[arm]).resolve():
            raise ValueError(
                f'{domain} forward report has the wrong {arm} checkpoint')
        expected_counts = {
            'batch_size': policy['batch_size'],
            'warmup_images': policy['warmup_images_per_arm'],
            'measured_images': policy['measured_images_per_arm'],
        }
        for key, value in expected_counts.items():
            if int(measured.get(key, -1)) != int(value):
                raise ValueError(
                    f'{domain} forward report has the wrong {arm} {key}')
        for key in ('mean_ms_per_image', 'median_ms_per_image',
                    'p90_ms_per_image', 'images_per_second'):
            value = measured.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'{domain} forward report lacks {arm} {key}')
            if value <= 0:
                raise ValueError(f'{domain} forward report has non-positive {arm} {key}')
        for key in ('peak_allocated_mib', 'peak_reserved_mib'):
            value = measured.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'{domain} forward report lacks {arm} {key}')
            if value < 0:
                raise ValueError(f'{domain} forward report has negative {arm} {key}')
    comparison = report.get('tessera_vs_repvl', {})
    reference = arms['repvl']
    candidate = arms['tessera']
    expected_comparison = {
        'mean_latency_ratio': (
            candidate['mean_ms_per_image'] / reference['mean_ms_per_image']),
        'median_latency_ratio': (
            candidate['median_ms_per_image'] / reference['median_ms_per_image']),
        'throughput_ratio': (
            candidate['images_per_second'] / reference['images_per_second']),
        'peak_allocated_mib_delta': (
            candidate['peak_allocated_mib'] - reference['peak_allocated_mib']),
    }
    if set(comparison) != set(expected_comparison):
        raise ValueError(f'{domain} forward report has malformed comparisons')
    for key, expected_value in expected_comparison.items():
        value = comparison.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'{domain} forward report lacks {key}')
        if not math.isclose(value, expected_value, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f'{domain} forward report has an invalid {key}')
    return {
        'report': str(report_path.resolve()),
        'annotation_file': str(annotation.resolve()),
        'hardware': {
            key: report[key] for key in (
                'device', 'cuda_visible_devices', 'torch_version', 'cuda_version')
        },
        'tessera_vs_repvl': comparison,
    }


def _artifact_record(path: Path, cache: dict) -> dict:
    path = path.resolve()
    cache_key = str(path)
    if cache_key not in cache:
        digest = hashlib.sha256()
        with path.open('rb') as input_file:
            for chunk in iter(lambda: input_file.read(1024 * 1024), b''):
                digest.update(chunk)
        cache[cache_key] = {
            'path': cache_key,
            'sha256': digest.hexdigest(),
            'bytes': path.stat().st_size,
        }
    return cache[cache_key]


def _validate_artifact_record(record: object, expected_path: Path,
                              cache: dict) -> None:
    if not isinstance(record, Mapping):
        raise ValueError(f'checkpoint audit lacks an artifact: {expected_path}')
    if dict(record) != _artifact_record(expected_path, cache):
        raise ValueError(f'checkpoint artifact changed after audit: {expected_path}')


def _validate_checkpoint_arm_report(report: object, arm: str) -> None:
    if not isinstance(report, Mapping) or report.get('passed') is not True:
        raise ValueError(f'{arm} checkpoint audit failed')
    expected_variant = 'repvl' if arm == 'repvl' else 'tessera'
    if report.get('variant') != expected_variant:
        raise ValueError(f'{arm} checkpoint audit has the wrong variant')
    allowed_changes = report.get('allowed_inherited_changes', {})
    if report.get('shared_trainable_tensors_changed') is not True \
            or not isinstance(allowed_changes, Mapping) or not allowed_changes:
        raise ValueError(f'{arm} shared classifier did not change')
    if not all(name.startswith('bbox_head.head_module.cls_contrasts.')
               for name in allowed_changes):
        raise ValueError(f'{arm} audit allowed a non-classifier change')
    for key in ('forbidden_inherited_changes', 'shape_mismatches'):
        if report.get(key) != {}:
            raise ValueError(f'{arm} checkpoint audit has {key}')
    for key in ('missing_inherited_tensors', 'unexpected_candidate_tensors',
                'missing_tessera_module_groups'):
        if report.get(key) != []:
            raise ValueError(f'{arm} checkpoint audit has {key}')

    inherited = int(report.get('inherited_tensors_expected', -1))
    unchanged = int(report.get('inherited_tensors_unchanged', -1))
    reference_tensors = int(report.get('reference_tensors', -1))
    candidate_tensors = int(report.get('candidate_tensors', -1))
    if inherited <= 0 or reference_tensors != inherited:
        raise ValueError(f'{arm} checkpoint audit has invalid tensor counts')
    if unchanged + len(allowed_changes) != inherited:
        raise ValueError(f'{arm} checkpoint audit has inconsistent inherited counts')

    extras = report.get('allowed_extra_tensors', {})
    if arm == 'repvl':
        if extras != {} or candidate_tensors != inherited:
            raise ValueError('RepVL checkpoint contains extra tensors')
    else:
        required_groups = {'ToA-SAG', 'CMB', 'VLG-CSP', 'TIA'}
        if not isinstance(extras, Mapping) or set(extras) != required_groups:
            raise ValueError('Tessera checkpoint lacks an owned module group')
        extra_count = sum(len(names) for names in extras.values())
        if extra_count != 115 or candidate_tensors != inherited + extra_count:
            raise ValueError('Tessera checkpoint has the wrong owned tensor count')


def _validate_batch_norm_report(*,
                                path: Path,
                                config: Path,
                                official_checkpoint: Path,
                                train_annotation: Path,
                                seed: int,
                                batch_size: int,
                                max_iters: int,
                                base_lr: float,
                                work_dir: Path) -> None:
    report = _load_json(path)
    if report.get('schema_version') != 1:
        raise ValueError(f'BatchNorm audit has the wrong schema: {path}')
    if report.get('all_stats_unchanged') is not True:
        raise ValueError(f'BatchNorm freeze audit failed: {path}')
    if int(report.get('iterations', -1)) != max_iters:
        raise ValueError(f'BatchNorm audit has the wrong budget: {path}')
    if int(report.get('batch_norm_modules', 0)) <= 0:
        raise ValueError(f'BatchNorm audit found no modules: {path}')
    if int(report.get('snapshotted_buffers', 0)) <= 0:
        raise ValueError(f'BatchNorm audit found no buffers: {path}')
    if report.get('changed_buffers') != {} or report.get('missing_buffers') != []:
        raise ValueError(f'BatchNorm audit details are inconsistent: {path}')

    provenance = report.get('training_provenance')
    expected_paths = {
        'config': config,
        'load_from': official_checkpoint,
        'train_annotation': train_annotation,
        'work_dir': work_dir,
    }
    expected_integers = {
        'seed': seed,
        'batch_size_per_gpu': batch_size,
        'max_iters': max_iters,
    }
    expected_fields = set(expected_paths) | set(expected_integers) | {'base_lr'}
    if not isinstance(provenance, Mapping) \
            or set(provenance) != expected_fields:
        raise ValueError(
            f'BatchNorm audit has malformed training provenance: {path}')
    for name, expected in expected_paths.items():
        recorded = provenance.get(name)
        if not isinstance(recorded, str) \
                or Path(recorded).resolve() != expected.resolve():
            raise ValueError(
                f'BatchNorm audit has the wrong training {name}: {path}')
    for name, expected in expected_integers.items():
        recorded = provenance.get(name)
        if type(recorded) is not int or recorded != expected:
            raise ValueError(
                f'BatchNorm audit has the wrong training {name}: {path}')
    recorded_lr = provenance.get('base_lr')
    if isinstance(recorded_lr, bool) \
            or not isinstance(recorded_lr, (int, float)) \
            or not math.isfinite(recorded_lr) \
            or float(recorded_lr) != base_lr:
        raise ValueError(
            f'BatchNorm audit has the wrong training base_lr: {path}')


def _validate_trainability_report(path: Path, max_iters: int) -> None:
    report = _load_json(path)
    if report.get('schema_version') != 1:
        raise ValueError(f'Tessera trainability has the wrong schema: {path}')
    if report.get('all_modules_active') is not True:
        raise ValueError(f'Tessera trainability audit failed: {path}')
    if int(report.get('iterations', -1)) != max_iters:
        raise ValueError(f'Tessera trainability has the wrong budget: {path}')
    modules = report.get('modules', {})
    if set(modules) != {'toa_sag', 'cmb', 'vlg_csp', 'tia'}:
        raise ValueError(f'Tessera trainability has the wrong module set: {path}')
    for name, result in modules.items():
        if not isinstance(result, Mapping) or result.get('active') is not True:
            raise ValueError(
                f'Tessera trainability has an inactive module: {path}')
        parameter_tensors = int(result.get('parameter_tensors', 0))
        changed_tensors = int(result.get('changed_parameter_tensors', 0))
        if parameter_tensors <= 0 or not 0 < changed_tensors <= parameter_tensors:
            raise ValueError(
                f'Tessera trainability has invalid tensor counts for {name}')
        if result.get('nonzero_gradient_seen') is not True \
                or result.get('gradients_finite') is not True:
            raise ValueError(
                f'Tessera trainability has invalid gradients for {name}')
        for key in ('parameter_delta_l2', 'max_abs_parameter_change',
                    'max_abs_gradient'):
            value = result.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) \
                    or value <= 0:
                raise ValueError(
                    f'Tessera trainability has invalid {key} for {name}')


def _validate_training_audits(manifest: Mapping[str, object],
                              domain: str,
                              artifact_cache=None) -> dict:
    if artifact_cache is None:
        artifact_cache = {}
    audit_paths = manifest.get('expected_training_audits', {}).get(domain)
    if not isinstance(audit_paths, Mapping):
        raise ValueError(f'manifest lacks {domain} training audit paths')
    seeds = [str(seed) for seed in manifest['protocol']['seeds']]
    if set(audit_paths) != set(seeds):
        raise ValueError(f'{domain} training audit paths do not match the seeds')
    max_iters = int(manifest['protocol']['max_iters_per_arm'])
    batch_size = int(manifest['protocol']['batch_size_per_gpu'])
    base_lr = float(manifest['protocol']['base_lr'])
    official_checkpoint = Path(manifest['files']['official_checkpoint']['path'])
    train_annotation = Path(
        manifest['files'][TRAIN_ANNOTATION_LABELS[domain]]['path'])
    reports = {}
    for seed in seeds:
        paths = audit_paths[seed]
        required = {
            'checkpoint_audit',
            'repvl_batch_norm',
            'tessera_batch_norm',
            'tessera_trainability',
        }
        if set(paths) != required:
            raise ValueError(f'{domain} {seed} training audit paths are malformed')
        checkpoint_path = Path(paths['checkpoint_audit'])
        checkpoint_report = _load_json(checkpoint_path)
        if checkpoint_report.get('schema_version') != 2 \
                or checkpoint_report.get('passed') is not True:
            raise ValueError(f'{domain} {seed} checkpoint audit failed')
        if Path(checkpoint_report.get('reference', '')).resolve() != \
                official_checkpoint.resolve():
            raise ValueError(f'{domain} {seed} audit used the wrong reference')
        candidates = checkpoint_report.get('candidates', {})
        expected_checkpoints = manifest['expected_checkpoints'][domain][seed]
        if set(candidates) != {'repvl', 'tessera'}:
            raise ValueError(f'{domain} {seed} checkpoint candidates are malformed')
        checkpoint_reports = checkpoint_report.get('reports', {})
        if set(checkpoint_reports) != {'repvl', 'tessera'}:
            raise ValueError(f'{domain} {seed} checkpoint reports are malformed')
        artifacts = checkpoint_report.get('artifacts', {})
        artifact_candidates = artifacts.get('candidates', {}) \
            if isinstance(artifacts, Mapping) else {}
        if not isinstance(artifacts, Mapping) \
                or set(artifacts) != {'reference', 'candidates'} \
                or set(artifact_candidates) != {'repvl', 'tessera'}:
            raise ValueError(f'{domain} {seed} checkpoint artifacts are malformed')
        _validate_artifact_record(
            artifacts.get('reference'),
            official_checkpoint, artifact_cache)
        for arm in ('repvl', 'tessera'):
            if Path(candidates.get(arm, '')).resolve() != Path(
                    expected_checkpoints[arm]).resolve():
                raise ValueError(
                    f'{domain} {seed} audit used the wrong {arm} checkpoint')
            _validate_artifact_record(
                artifact_candidates.get(arm), Path(expected_checkpoints[arm]),
                artifact_cache)
        _validate_checkpoint_arm_report(checkpoint_reports.get(arm), arm)
        for arm in ('repvl', 'tessera'):
            batch_norm_path = Path(paths[f'{arm}_batch_norm'])
            expected_work_dir = Path(expected_checkpoints[arm]).parent
            if batch_norm_path.resolve().parent != expected_work_dir.resolve():
                raise ValueError(
                    f'{domain} {seed} {arm} BatchNorm audit is outside '
                    'the registered work directory')
            _validate_batch_norm_report(
                path=batch_norm_path,
                config=Path(
                    manifest['files'][FILE_LABELS[domain][arm]]['path']),
                official_checkpoint=official_checkpoint,
                train_annotation=train_annotation,
                seed=int(seed),
                batch_size=batch_size,
                max_iters=max_iters,
                base_lr=base_lr,
                work_dir=expected_work_dir)
        _validate_trainability_report(
            Path(paths['tessera_trainability']), max_iters)
        reports[seed] = {
            'checkpoint_audit': str(checkpoint_path.resolve()),
            'repvl_batch_norm': str(Path(paths['repvl_batch_norm']).resolve()),
            'tessera_batch_norm': str(Path(
                paths['tessera_batch_norm']).resolve()),
            'tessera_trainability': str(Path(
                paths['tessera_trainability']).resolve()),
        }
    return reports


def audit_final_evidence(*,
                         manifest_path: Path,
                         objects365_metrics: Path,
                         lvis_metrics: Path,
                         objects365_forward: Path,
                         lvis_forward: Path) -> dict:
    manifest = verify_manifest(manifest_path, require_checkpoints=True)
    audit_lock = Path(manifest['final_audits_lock'])
    if not audit_lock.is_dir():
        raise ValueError('the shared final-audits lock does not exist')
    metric_reports = {
        'objects365': _validate_metric_report(
            objects365_metrics, manifest, 'objects365'),
        'lvis': _validate_metric_report(lvis_metrics, manifest, 'lvis'),
    }
    forward_reports = {
        'objects365': _validate_forward_report(
            objects365_forward, manifest, 'objects365'),
        'lvis': _validate_forward_report(lvis_forward, manifest, 'lvis'),
    }
    if forward_reports['objects365']['hardware'] != \
            forward_reports['lvis']['hardware']:
        raise ValueError('the two forward reports did not use the same hardware')
    artifact_cache = {}
    training_audits = {
        'objects365': _validate_training_audits(
            manifest, 'objects365', artifact_cache),
        'lvis': _validate_training_audits(
            manifest, 'lvis', artifact_cache),
    }
    checks = {
        'objects365_training_audits_passed': True,
        'lvis_training_audits_passed': True,
        'objects365_multi_seed_gate_passed': metric_reports['objects365']['passed'],
        'lvis_multi_seed_gate_passed': metric_reports['lvis']['passed'],
        'objects365_forward_evidence_complete': True,
        'lvis_forward_evidence_complete': True,
    }
    passed = all(checks.values())
    return {
        'schema_version': 1,
        'manifest': str(manifest_path.resolve()),
        'final_audits_lock': str(audit_lock.resolve()),
        'scope': (
            'pre-registered multi-seed Objects365 and LVIS replacement '
            'evidence with paired forward-only efficiency disclosure'),
        'metric_reports': metric_reports,
        'forward_reports': forward_reports,
        'training_audits': training_audits,
        'checks': checks,
        'passed': passed,
        'decision': (
            'final_objects365_lvis_replacement_evidence_passed'
            if passed else 'final_objects365_lvis_replacement_evidence_failed'),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--objects365-metrics', type=Path)
    parser.add_argument('--lvis-metrics', type=Path)
    parser.add_argument('--objects365-forward', type=Path)
    parser.add_argument('--lvis-forward', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument(
        '--validate-training-only',
        action='store_true',
        help='verify all registered checkpoints and training audit artifacts')
    parser.add_argument('--fail-on-rejection', action='store_true')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.validate_training_only:
        if any((args.objects365_metrics, args.lvis_metrics,
                args.objects365_forward, args.lvis_forward, args.output,
                args.fail_on_rejection)):
            raise SystemExit(
                '--validate-training-only cannot be combined with final inputs')
        manifest = verify_manifest(args.manifest, require_checkpoints=True)
        artifact_cache = {}
        summaries = {
            domain: _validate_training_audits(
                manifest, domain, artifact_cache)
            for domain in ('objects365', 'lvis')
        }
        print(json.dumps({
            'training_audits_valid': True,
            'seeds_per_domain': {
                domain: len(reports) for domain, reports in summaries.items()
            },
        }, indent=2))
        return

    required = {
        'objects365_metrics': args.objects365_metrics,
        'lvis_metrics': args.lvis_metrics,
        'objects365_forward': args.objects365_forward,
        'lvis_forward': args.lvis_forward,
        'output': args.output,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise SystemExit(f'missing final evidence arguments: {", ".join(missing)}')
    manifest = _load_json(args.manifest)
    expected_output = Path(manifest['expected_final_evidence_report'])
    if args.output.resolve() != expected_output.resolve():
        raise ValueError('final evidence output path is not preregistered')
    if args.output.exists():
        raise FileExistsError(
            f'refusing to overwrite final evidence report: {args.output}')
    report = audit_final_evidence(
        manifest_path=args.manifest,
        objects365_metrics=args.objects365_metrics,
        lvis_metrics=args.lvis_metrics,
        objects365_forward=args.objects365_forward,
        lvis_forward=args.lvis_forward)
    _write_new_json(args.output, report)
    print(f"final replacement evidence: {report['decision']}")
    print(f'final evidence report: {args.output}')
    if args.fail_on_rejection and not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
