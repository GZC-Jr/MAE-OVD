#!/usr/bin/env python3
"""Audit paired RepVL/Tessera metrics for the locked replacement protocol."""
from __future__ import annotations

import argparse
import json
import random
import re
from decimal import Decimal
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence, Tuple

COCO_METRIC_NAMES = ('AP', 'AP50', 'AP75', 'APs', 'APm', 'APl')
LVIS_METRIC_NAMES = (
    'AP', 'AP50', 'AP75', 'APs', 'APm', 'APl', 'APr', 'APc', 'APf')
# Kept as the public default for historical Objects365 smoke callers.
METRIC_NAMES = COCO_METRIC_NAMES
METRIC_PROFILES = {
    'coco': COCO_METRIC_NAMES,
    'lvis': LVIS_METRIC_NAMES,
}
COCO_METRIC_LINE = re.compile(r'bbox_mAP_copypaste:\s*([^\r\n]+)')
LVIS_METRIC_FIELD = re.compile(
    r'lvis/bbox_(AP(?:50|75|s|m|l|r|c|f)?):\s*([^\s]+)')


def metric_names_for_profile(metric_profile: str) -> Tuple[str, ...]:
    try:
        return METRIC_PROFILES[metric_profile]
    except KeyError as error:
        choices = ', '.join(sorted(METRIC_PROFILES))
        message = (
            f'unknown metric profile {metric_profile!r}; choose from {choices}')
        raise ValueError(message) from error


def parse_metrics(log_text: str,
                  metric_profile: str = 'coco') -> Dict[str, Decimal]:
    """Extract one complete evaluator summary for a registered metric profile."""
    metric_names = metric_names_for_profile(metric_profile)
    if metric_profile == 'coco':
        matches = COCO_METRIC_LINE.findall(log_text)
        if len(matches) != 1:
            raise ValueError(
                'expected exactly one bbox_mAP_copypaste line, '
                f'found {len(matches)}')
        values = matches[0].split()
        if len(values) != len(metric_names):
            raise ValueError(
                f'expected {len(metric_names)} metric values, '
                f'found {len(values)}')
        raw_metrics = dict(zip(metric_names, values))
    else:
        summary_lines = [
            line for line in log_text.splitlines() if 'lvis/bbox_AP:' in line]
        if len(summary_lines) != 1:
            raise ValueError(
                'expected exactly one LVIS bbox metric summary line, '
                f'found {len(summary_lines)}')
        fields = LVIS_METRIC_FIELD.findall(summary_lines[0])
        raw_metrics = {name: value for name, value in fields}
        missing = set(metric_names) - set(raw_metrics)
        extra = set(raw_metrics) - set(metric_names)
        if missing or extra or len(fields) != len(metric_names):
            raise ValueError(
                'LVIS metric fields mismatch: '
                f'missing={sorted(missing)}, extra={sorted(extra)}, '
                f'found={len(fields)}')
    try:
        return {name: Decimal(raw_metrics[name]) for name in metric_names}
    except Exception as error:
        raise ValueError(f'invalid {metric_profile} metric summary') from error


def resolve_completed_log(path: Path,
                          metric_profile: str = 'coco') \
        -> Tuple[Path, Dict[str, Decimal]]:
    """Resolve a log file or the newest completed log below a work directory."""
    if path.is_file():
        return path, parse_metrics(
            path.read_text(encoding='utf-8'), metric_profile)
    if not path.is_dir():
        raise FileNotFoundError(path)

    completed = []
    for candidate in path.rglob('*.log'):
        try:
            metrics = parse_metrics(
                candidate.read_text(encoding='utf-8'), metric_profile)
        except (OSError, UnicodeError, ValueError):
            continue
        completed.append((candidate.stat().st_mtime_ns, str(candidate),
                          candidate, metrics))
    if not completed:
        raise ValueError(f'no completed evaluation log found below {path}')
    _, _, log_path, metrics = max(completed)
    return log_path, metrics


def _as_decimal_metrics(metrics: Mapping[str, object],
                        metric_names: Sequence[str] = METRIC_NAMES) \
        -> Dict[str, Decimal]:
    missing = set(metric_names) - set(metrics)
    extra = set(metrics) - set(metric_names)
    if missing or extra:
        raise ValueError(
            f'metric keys mismatch: missing={sorted(missing)}, '
            f'extra={sorted(extra)}')
    return {name: Decimal(str(metrics[name])) for name in metric_names}


def _deltas(left: Mapping[str, Decimal],
            right: Mapping[str, Decimal],
            metric_names: Sequence[str] = METRIC_NAMES) -> Dict[str, Decimal]:
    return {name: left[name] - right[name] for name in metric_names}


def _all_equal(delta: Mapping[str, Decimal],
               tolerance: Decimal) -> Dict[str, bool]:
    return {name: abs(value) <= tolerance for name, value in delta.items()}


def _all_not_below(delta: Mapping[str, Decimal],
                   tolerance: Decimal) -> Dict[str, bool]:
    return {name: value >= -tolerance for name, value in delta.items()}


def _mean_metric_sets(metric_sets: Iterable[Mapping[str, Decimal]],
                      metric_names: Sequence[str] = METRIC_NAMES) \
        -> Dict[str, Decimal]:
    metric_sets = list(metric_sets)
    if not metric_sets:
        raise ValueError('at least one metric set is required')
    count = Decimal(len(metric_sets))
    return {
        name: sum((metrics[name] for metrics in metric_sets), Decimal('0'))
        / count
        for name in metric_names
    }


def _quantile(values: Sequence[Decimal], probability: Decimal) -> Decimal:
    """Return a deterministic nearest-rank quantile from sorted values."""
    if not values:
        raise ValueError('cannot take a quantile of an empty sequence')
    if not Decimal('0') <= probability <= Decimal('1'):
        raise ValueError('quantile probability must lie in [0, 1]')
    index = int(probability * Decimal(len(values) - 1))
    return sorted(values)[index]


def _paired_bootstrap(
        deltas: Sequence[Mapping[str, Decimal]],
        samples: int,
        confidence: Decimal,
        seed: int,
        metric_names: Sequence[str] = METRIC_NAMES) \
        -> Dict[str, Dict[str, Decimal]]:
    """Bootstrap paired mean metric deltas without external numeric deps."""
    if samples <= 0:
        raise ValueError('bootstrap samples must be positive')
    if not Decimal('0') < confidence < Decimal('1'):
        raise ValueError('bootstrap confidence must lie in (0, 1)')
    if not deltas:
        raise ValueError('at least one paired delta is required')

    generator = random.Random(seed)
    count = len(deltas)
    bootstrap = {name: [] for name in metric_names}
    denominator = Decimal(count)
    for _ in range(samples):
        sampled = [deltas[generator.randrange(count)] for _ in range(count)]
        for name in metric_names:
            bootstrap[name].append(
                sum((delta[name] for delta in sampled), Decimal('0'))
                / denominator)

    alpha = (Decimal('1') - confidence) / Decimal('2')
    return {
        name: {
            'lower': _quantile(bootstrap[name], alpha),
            'upper': _quantile(bootstrap[name], Decimal('1') - alpha),
        }
        for name in metric_names
    }


def audit_metrics(initial_repvl: Mapping[str, object],
                  initial_tessera: Mapping[str, object],
                  finetuned_repvl: Mapping[str, object],
                  finetuned_tessera: Mapping[str, object],
                  tolerance: object = '0',
                  metric_names: Sequence[str] = METRIC_NAMES) -> dict:
    """Apply a strict paired smoke acceptance rule."""
    metrics = {
        'initial_repvl': _as_decimal_metrics(initial_repvl, metric_names),
        'initial_tessera': _as_decimal_metrics(initial_tessera, metric_names),
        'finetuned_repvl': _as_decimal_metrics(
            finetuned_repvl, metric_names),
        'finetuned_tessera': _as_decimal_metrics(
            finetuned_tessera, metric_names),
    }
    tolerance = Decimal(str(tolerance))
    if tolerance < 0:
        raise ValueError('tolerance must be non-negative')

    delta_sets = {
        'initial_tessera_minus_initial_repvl': _deltas(
            metrics['initial_tessera'], metrics['initial_repvl'], metric_names),
        'finetuned_repvl_minus_initial_repvl': _deltas(
            metrics['finetuned_repvl'], metrics['initial_repvl'], metric_names),
        'finetuned_tessera_minus_initial_repvl': _deltas(
            metrics['finetuned_tessera'], metrics['initial_repvl'], metric_names),
        'finetuned_tessera_minus_finetuned_repvl': _deltas(
            metrics['finetuned_tessera'], metrics['finetuned_repvl'], metric_names),
    }
    per_metric_checks = {
        'initial_outputs_equal': _all_equal(
            delta_sets['initial_tessera_minus_initial_repvl'], tolerance),
        'repvl_finetuned_not_below_initial': _all_not_below(
            delta_sets['finetuned_repvl_minus_initial_repvl'], tolerance),
        'tessera_finetuned_not_below_initial': _all_not_below(
            delta_sets['finetuned_tessera_minus_initial_repvl'], tolerance),
        'tessera_finetuned_not_below_repvl': _all_not_below(
            delta_sets['finetuned_tessera_minus_finetuned_repvl'], tolerance),
    }
    checks = {
        name: all(metric_checks.values())
        for name, metric_checks in per_metric_checks.items()
    }
    failed_metrics = {
        name: [metric for metric, passed in metric_checks.items() if not passed]
        for name, metric_checks in per_metric_checks.items()
        if not all(metric_checks.values())
    }
    passed = all(checks.values())

    def serialise(values):
        return {name: float(value) for name, value in values.items()}

    return {
        'schema_version': 1,
        'metric_order': list(metric_names),
        'reported_precision_tolerance': float(tolerance),
        'metrics': {
            run: serialise(values) for run, values in metrics.items()
        },
        'deltas': {
            comparison: serialise(values)
            for comparison, values in delta_sets.items()
        },
        'per_metric_checks': per_metric_checks,
        'checks': checks,
        'failed_metrics': failed_metrics,
        'passed': passed,
        'decision': ('strict_smoke_gate_passed' if passed
                     else 'strict_smoke_gate_failed'),
        'scope': (
            'This 100-iteration smoke gate tests functional direction only; '
            'passing it would not establish a production replacement.'),
    }


def audit_paired_metrics(reference: Mapping[str, object],
                         candidate: Mapping[str, object],
                         tolerance: object = '0',
                         metric_names: Sequence[str] = METRIC_NAMES) -> dict:
    """Require the locked candidate to match or exceed every metric."""
    metrics = {
        'reference': _as_decimal_metrics(reference, metric_names),
        'candidate': _as_decimal_metrics(candidate, metric_names),
    }

    tolerance = Decimal(str(tolerance))
    if tolerance < 0:
        raise ValueError('tolerance must be non-negative')
    delta = _deltas(metrics['candidate'], metrics['reference'], metric_names)
    per_metric = _all_not_below(delta, tolerance)
    passed = all(per_metric.values())

    def serialise(values):
        return {name: float(value) for name, value in values.items()}

    return {
        'schema_version': 1,
        'metric_order': list(metric_names),
        'reported_precision_tolerance': float(tolerance),
        'metrics': {
            run: serialise(values) for run, values in metrics.items()
        },
        'deltas': {
            'candidate_minus_reference': serialise(delta),
        },
        'per_metric_checks': {
            'candidate_not_below_reference': per_metric,
        },
        'checks': {
            'candidate_not_below_reference': passed,
        },
        'failed_metrics': ({
            'candidate_not_below_reference': [
                name for name, accepted in per_metric.items() if not accepted
            ],
        } if not passed else {}),
        'passed': passed,
        'decision': ('paired_audit_gate_passed' if passed
                     else 'paired_audit_gate_failed'),
        'scope': (
            'This image-disjoint paired audit checks the locked short-budget '
            'candidate only; it does not establish a production replacement.'),
    }


def audit_multiseed_replacement(
        official_initial: Mapping[str, object],
        seed_runs: Mapping[str, Mapping[str, Mapping[str, object]]],
        tolerance: object = '0',
        bootstrap_samples: int = 10000,
        bootstrap_confidence: object = '0.95',
        bootstrap_seed: int = 20260814,
        min_seeds: int = 3,
        metric_names: Sequence[str] = METRIC_NAMES,
        metric_profile: str = 'coco') -> dict:
    """Audit final replacement evidence across paired fine-tuning seeds.

    Every Tessera checkpoint must preserve every registered metric against both its
    same-seed RepVL control and the official, unmodified checkpoint. Means
    and deterministic paired bootstrap intervals prevent a conclusion from
    resting on one favorable seed.
    """
    if min_seeds < 2:
        raise ValueError('min_seeds must be at least two')
    if len(seed_runs) < min_seeds:
        raise ValueError(
            f'expected at least {min_seeds} seeds, found {len(seed_runs)}')
    if tuple(metric_names) != metric_names_for_profile(metric_profile):
        raise ValueError(
            'metric names do not match the registered metric profile')

    tolerance = Decimal(str(tolerance))
    if tolerance < 0:
        raise ValueError('tolerance must be non-negative')
    confidence = Decimal(str(bootstrap_confidence))
    initial = _as_decimal_metrics(official_initial, metric_names)

    per_seed = {}
    reference_metrics = []
    candidate_metrics = []
    reference_minus_initial = []
    candidate_minus_initial = []
    candidate_minus_reference = []
    for raw_seed in sorted(seed_runs, key=str):
        seed = str(raw_seed)
        runs = seed_runs[raw_seed]
        missing = {'repvl', 'tessera'} - set(runs)
        extra = set(runs) - {'repvl', 'tessera'}
        if missing or extra:
            raise ValueError(
                f'seed {seed!r} must contain exactly repvl and tessera; '
                f'missing={sorted(missing)}, extra={sorted(extra)}')
        reference = _as_decimal_metrics(runs['repvl'], metric_names)
        candidate = _as_decimal_metrics(runs['tessera'], metric_names)
        delta_reference_initial = _deltas(reference, initial, metric_names)
        delta_candidate_initial = _deltas(candidate, initial, metric_names)
        delta_candidate_reference = _deltas(
            candidate, reference, metric_names)
        per_seed[seed] = {
            'metrics': {
                'repvl': reference,
                'tessera': candidate,
            },
            'deltas': {
                'repvl_minus_initial': delta_reference_initial,
                'tessera_minus_initial': delta_candidate_initial,
                'tessera_minus_repvl': delta_candidate_reference,
            },
            'per_metric_checks': {
                'repvl_not_below_initial': _all_not_below(
                    delta_reference_initial, tolerance),
                'tessera_not_below_initial': _all_not_below(
                    delta_candidate_initial, tolerance),
                'tessera_not_below_repvl': _all_not_below(
                    delta_candidate_reference, tolerance),
            },
        }
        reference_metrics.append(reference)
        candidate_metrics.append(candidate)
        reference_minus_initial.append(delta_reference_initial)
        candidate_minus_initial.append(delta_candidate_initial)
        candidate_minus_reference.append(delta_candidate_reference)

    mean_reference = _mean_metric_sets(reference_metrics, metric_names)
    mean_candidate = _mean_metric_sets(candidate_metrics, metric_names)
    mean_delta_reference_initial = _mean_metric_sets(
        reference_minus_initial, metric_names)
    mean_delta_candidate_initial = _mean_metric_sets(
        candidate_minus_initial, metric_names)
    mean_delta_candidate_reference = _mean_metric_sets(
        candidate_minus_reference, metric_names)
    bootstrap_candidate_initial = _paired_bootstrap(
        candidate_minus_initial,
        samples=bootstrap_samples,
        confidence=confidence,
        seed=bootstrap_seed,
        metric_names=metric_names)
    bootstrap_candidate_reference = _paired_bootstrap(
        candidate_minus_reference,
        samples=bootstrap_samples,
        confidence=confidence,
        seed=bootstrap_seed + 1,
        metric_names=metric_names)

    per_seed_checks = {
        seed: {
            check: all(values.values())
            for check, values in result['per_metric_checks'].items()
        }
        for seed, result in per_seed.items()
    }
    ci_initial = {
        name: interval['lower'] >= -tolerance
        for name, interval in bootstrap_candidate_initial.items()
    }
    ci_reference = {
        name: interval['lower'] >= -tolerance
        for name, interval in bootstrap_candidate_reference.items()
    }
    checks = {
        'each_seed_tessera_not_below_initial': all(
            values['tessera_not_below_initial']
            for values in per_seed_checks.values()),
        'each_seed_tessera_not_below_repvl': all(
            values['tessera_not_below_repvl']
            for values in per_seed_checks.values()),
        'mean_tessera_not_below_initial': all(
            _all_not_below(mean_delta_candidate_initial, tolerance).values()),
        'mean_tessera_not_below_repvl': all(
            _all_not_below(mean_delta_candidate_reference, tolerance).values()),
        'bootstrap_lower_tessera_not_below_initial': all(ci_initial.values()),
        'bootstrap_lower_tessera_not_below_repvl': all(ci_reference.values()),
    }

    def serialise(values: Mapping[str, Decimal]) -> Dict[str, float]:
        return {name: float(values[name]) for name in metric_names}

    def serialise_intervals(intervals: Mapping[str, Mapping[str, Decimal]]):
        return {
            name: {
                'lower': float(interval['lower']),
                'upper': float(interval['upper']),
            }
            for name, interval in intervals.items()
        }

    serialised_seeds = {
        seed: {
            'metrics': {
                run: serialise(values)
                for run, values in result['metrics'].items()
            },
            'deltas': {
                comparison: serialise(values)
                for comparison, values in result['deltas'].items()
            },
            'per_metric_checks': result['per_metric_checks'],
            'checks': per_seed_checks[seed],
        }
        for seed, result in per_seed.items()
    }
    failed_metrics = {
        check: [name for name, accepted in values.items() if not accepted]
        for check, values in {
            'bootstrap_lower_tessera_not_below_initial': ci_initial,
            'bootstrap_lower_tessera_not_below_repvl': ci_reference,
        }.items()
        if not all(values.values())
    }
    for seed, values in per_seed_checks.items():
        for check in ('tessera_not_below_initial', 'tessera_not_below_repvl'):
            if not values[check]:
                failed_metrics[f'{seed}:{check}'] = [
                    name for name, accepted
                    in per_seed[seed]['per_metric_checks'][check].items()
                    if not accepted
                ]

    passed = all(checks.values())
    return {
        'schema_version': 2,
        'metric_profile': metric_profile,
        'metric_order': list(metric_names),
        'reported_precision_tolerance': float(tolerance),
        'official_initial': serialise(initial),
        'seeds': serialised_seeds,
        'summary': {
            'seed_count': len(per_seed),
            'minimum_seed_count': min_seeds,
            'mean_metrics': {
                'repvl': serialise(mean_reference),
                'tessera': serialise(mean_candidate),
            },
            'mean_deltas': {
                'repvl_minus_initial': serialise(mean_delta_reference_initial),
                'tessera_minus_initial': serialise(mean_delta_candidate_initial),
                'tessera_minus_repvl': serialise(mean_delta_candidate_reference),
            },
            'paired_bootstrap': {
                'samples': bootstrap_samples,
                'confidence': float(confidence),
                'seed': bootstrap_seed,
                'tessera_minus_initial': serialise_intervals(
                    bootstrap_candidate_initial),
                'tessera_minus_repvl': serialise_intervals(
                    bootstrap_candidate_reference),
            },
        },
        'checks': checks,
        'failed_metrics': failed_metrics,
        'passed': passed,
        'decision': ('final_replacement_multi_seed_gate_passed' if passed
                     else 'final_replacement_multi_seed_gate_failed'),
        'scope': (
            'This gate requires every final Tessera seed to retain every '
            f'{metric_profile} metric against both the official initial checkpoint and '
            'the paired RepVL arm. Passing still requires a separately '
            'controlled forward-only efficiency comparison before a strong '
            'replacement claim.'),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial-repvl', type=Path)
    parser.add_argument('--initial-tessera', type=Path)
    parser.add_argument('--finetuned-repvl', type=Path)
    parser.add_argument('--finetuned-tessera', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument(
        '--initial',
        type=Path,
        help='official initial checkpoint evaluation for multi-seed mode')
    parser.add_argument(
        '--seed-run',
        action='append',
        nargs=3,
        metavar=('SEED', 'REPVL_LOG_OR_DIR', 'TESSERA_LOG_OR_DIR'),
        help='one paired final evaluation; repeat once per seed')
    parser.add_argument('--min-seeds', type=int, default=3)
    parser.add_argument('--bootstrap-samples', type=int, default=10000)
    parser.add_argument('--bootstrap-confidence', default='0.95')
    parser.add_argument('--bootstrap-seed', type=int, default=20260814)
    parser.add_argument(
        '--metric-profile',
        choices=tuple(sorted(METRIC_PROFILES)),
        default='coco',
        help='evaluator summary and ordered metric set to audit')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--tolerance', default='0')
    parser.add_argument('--fail-on-rejection', action='store_true')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metric_names = metric_names_for_profile(args.metric_profile)
    smoke_paths = {
        'initial_repvl': args.initial_repvl,
        'initial_tessera': args.initial_tessera,
        'finetuned_repvl': args.finetuned_repvl,
        'finetuned_tessera': args.finetuned_tessera,
    }
    paired_paths = {
        'reference': args.reference,
        'candidate': args.candidate,
    }
    has_smoke = any(path is not None for path in smoke_paths.values())
    has_paired = any(path is not None for path in paired_paths.values())
    has_multiseed = args.initial is not None or bool(args.seed_run)
    if sum((has_smoke, has_paired, has_multiseed)) != 1:
        raise SystemExit(
            'provide exactly one complete mode: four smoke paths, '
            '--reference plus --candidate, or --initial plus --seed-run')

    if has_multiseed:
        if args.initial is None or not args.seed_run:
            raise SystemExit(
                'multi-seed mode requires --initial and at least one '
                '--seed-run SEED REPVL_LOG_OR_DIR TESSERA_LOG_OR_DIR')
        initial_log, initial_metrics = resolve_completed_log(
            args.initial, args.metric_profile)
        seed_metrics = {}
        seed_logs = {}
        for raw_seed, reference_path, candidate_path in args.seed_run:
            seed = str(raw_seed)
            if seed in seed_metrics:
                raise SystemExit(f'duplicate multi-seed identifier: {seed}')
            reference_log, reference_metrics = resolve_completed_log(
                Path(reference_path), args.metric_profile)
            candidate_log, candidate_metrics = resolve_completed_log(
                Path(candidate_path), args.metric_profile)
            seed_metrics[seed] = {
                'repvl': reference_metrics,
                'tessera': candidate_metrics,
            }
            seed_logs[seed] = {
                'repvl': str(reference_log),
                'tessera': str(candidate_log),
            }
        report = audit_multiseed_replacement(
            official_initial=initial_metrics,
            seed_runs=seed_metrics,
            tolerance=args.tolerance,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_confidence=args.bootstrap_confidence,
            bootstrap_seed=args.bootstrap_seed,
            min_seeds=args.min_seeds,
            metric_names=metric_names,
            metric_profile=args.metric_profile)
        report['logs'] = {
            'official_initial': str(initial_log),
            'seeds': seed_logs,
        }
    else:
        paths = smoke_paths if has_smoke else paired_paths
        missing = [name for name, path in paths.items() if path is None]
        if missing:
            raise SystemExit(f'missing metric paths: {", ".join(missing)}')

        logs = {}
        metrics = {}
        for run, path in paths.items():
            log_path, run_metrics = resolve_completed_log(
                path, args.metric_profile)
            logs[run] = str(log_path)
            metrics[run] = run_metrics

        if has_smoke:
            report = audit_metrics(
                tolerance=args.tolerance,
                metric_names=metric_names,
                **metrics)
        else:
            report = audit_paired_metrics(
                tolerance=args.tolerance,
                metric_names=metric_names,
                **metrics)
        report['metric_profile'] = args.metric_profile
        report['logs'] = logs

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n',
                           encoding='utf-8')

    print('metric profile:', args.metric_profile)
    print('metric order:', '/'.join(metric_names))
    if has_multiseed:
        print('official_initial: ' + '/'.join(
            f"{report['official_initial'][name]:.3f}" for name in metric_names))
        for seed, result in report['seeds'].items():
            for run in ('repvl', 'tessera'):
                values = result['metrics'][run]
                print(f"seed {seed} {run}: " + '/'.join(
                    f'{values[name]:.3f}' for name in metric_names))
        gate_name = 'final multi-seed replacement gate'
    else:
        for run in paths:
            values = report['metrics'][run]
            print(f"{run}: " + '/'.join(f'{values[name]:.3f}'
                                          for name in metric_names))
        gate_name = 'strict smoke gate' if has_smoke else 'paired audit gate'
    print(f"{gate_name}: passed={report['passed']}")
    if report['failed_metrics']:
        print('failed metrics:', json.dumps(report['failed_metrics'], sort_keys=True))
    print(f'metric audit report: {args.output}')
    if args.fail_on_rejection and not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
