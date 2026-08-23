#!/usr/bin/env python3
"""Decide whether the 4k full-model probe lost absolute detection quality."""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from decimal import Decimal
from pathlib import Path
from typing import Mapping

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from audit_tessera_smoke_metrics import METRIC_NAMES, resolve_completed_log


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
    for continuation in lines[index + 1:index + 21]:
        try:
            return ast.literal_eval(expression)
        except (SyntaxError, ValueError):
            expression += f'\n{continuation}'
    try:
        return ast.literal_eval(expression)
    except (SyntaxError, ValueError) as error:
        raise ValueError(f'invalid {name} record in {log_path}') from error


def _validate_log_provenance(log_path: Path, *, checkpoint: Path,
                             config: Path, annotation: Path) -> None:
    log_text = log_path.read_text(encoding='utf-8')
    expected = {
        'load_from': checkpoint,
        'evidence_checkpoint_path': checkpoint,
        'evidence_config_path': config,
        'evidence_dataset_annotation': annotation,
        'evidence_evaluator_annotation': annotation,
    }
    for name, expected_path in expected.items():
        value = _literal_assignment(log_text, log_path, name)
        if not isinstance(value, str) \
                or Path(value).resolve() != expected_path.resolve():
            raise ValueError(f'diagnostic log has the wrong {name}: {log_path}')


def _deltas(left: Mapping[str, Decimal],
            right: Mapping[str, Decimal]) -> dict:
    return {name: left[name] - right[name] for name in METRIC_NAMES}


def audit_diagnostics(initial: Mapping[str, Decimal],
                      repvl_4k: Mapping[str, Decimal],
                      tessera_4k: Mapping[str, Decimal],
                      min_ap_drop: object = '0.05') -> dict:
    """Apply the pre-declared full-model stability diagnosis rule.

    A stability failure requires both 4k arms to be below the untouched
    official checkpoint on all six COCO metrics and to lose at least
    ``min_ap_drop`` absolute AP. This is a diagnosis only; it does not use or
    consume audit3 and cannot establish a replacement claim.
    """
    minimum = Decimal(str(min_ap_drop))
    if minimum <= 0:
        raise ValueError('min_ap_drop must be positive')
    metrics = {
        'initial': dict(initial),
        'repvl_4k': dict(repvl_4k),
        'tessera_4k': dict(tessera_4k),
    }
    deltas = {
        'repvl_4k_minus_initial': _deltas(metrics['repvl_4k'], metrics['initial']),
        'tessera_4k_minus_initial': _deltas(
            metrics['tessera_4k'], metrics['initial']),
    }
    all_metrics_below = {
        name: all(delta < 0 for delta in values.values())
        for name, values in deltas.items()
    }
    ap_drop = {
        name: -values['AP']
        for name, values in deltas.items()
    }
    ap_drop_large = {
        name: value >= minimum
        for name, value in ap_drop.items()
    }
    checks = {
        'repvl_all_six_below_initial': all_metrics_below[
            'repvl_4k_minus_initial'],
        'tessera_all_six_below_initial': all_metrics_below[
            'tessera_4k_minus_initial'],
        'repvl_ap_drop_at_least_minimum': ap_drop_large[
            'repvl_4k_minus_initial'],
        'tessera_ap_drop_at_least_minimum': ap_drop_large[
            'tessera_4k_minus_initial'],
    }
    confirmed = all(checks.values())

    def serialise(values: Mapping[str, Decimal]) -> dict:
        return {name: float(values[name]) for name in METRIC_NAMES}

    return {
        'schema_version': 1,
        'metric_order': list(METRIC_NAMES),
        'minimum_absolute_ap_drop': float(minimum),
        'metrics': {name: serialise(values) for name, values in metrics.items()},
        'deltas': {name: serialise(values) for name, values in deltas.items()},
        'ap_drops': {name: float(value) for name, value in ap_drop.items()},
        'checks': checks,
        'stability_failure_confirmed': confirmed,
        'decision': (
            'full_model_update_stability_failure_confirmed'
            if confirmed else 'full_model_update_stability_failure_not_confirmed'),
        'scope': (
            'development2-only diagnosis of the short 4k full-model probe; '
            'it is not a final replacement evaluation and does not authorize '
            'audit3 access.'),
    }


def _load_report(path: Path) -> dict:
    with path.open(encoding='utf-8') as input_file:
        return json.load(input_file)


def _validate_report(path: Path) -> None:
    report = _load_report(path)
    provenance = report.get('provenance', {})
    runs = provenance.get('runs', {}) if isinstance(provenance, Mapping) else {}
    logs = report.get('logs', {})
    if set(runs) != {'initial', 'repvl_4k', 'tessera_4k'} \
            or set(logs) != set(runs):
        raise ValueError('diagnostic report has malformed provenance')
    annotation = Path(provenance.get('annotation', ''))
    metrics = {}
    for name, inputs in runs.items():
        if not isinstance(inputs, Mapping):
            raise ValueError(f'diagnostic report lacks inputs for {name}')
        log_path, metrics[name] = resolve_completed_log(Path(logs[name]))
        _validate_log_provenance(
            log_path,
            checkpoint=Path(inputs.get('checkpoint', '')),
            config=Path(inputs.get('config', '')),
            annotation=annotation)
    recomputed = audit_diagnostics(
        initial=metrics['initial'],
        repvl_4k=metrics['repvl_4k'],
        tessera_4k=metrics['tessera_4k'],
        min_ap_drop=report.get('minimum_absolute_ap_drop'))
    if set(report) != set(recomputed) | {'logs', 'provenance'}:
        raise ValueError('diagnostic report has unexpected fields')
    for key, value in recomputed.items():
        if report.get(key) != value:
            raise ValueError(
                f'diagnostic report failed deterministic recomputation: {key}')
    if not annotation.is_file() or 'audit3' in annotation.name:
        raise ValueError('diagnostic report used an invalid development annotation')
    if report.get('decision') != 'full_model_update_stability_failure_confirmed':
        raise SystemExit(
            'stable frozen final protocol is not authorized: '
            f"diagnostic decision={report.get('decision')!r}")
    print(f'stability diagnosis validated: {path}')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial', type=Path)
    parser.add_argument('--repvl-4k', type=Path)
    parser.add_argument('--tessera-4k', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--min-ap-drop', default='0.05')
    parser.add_argument('--expected-annotation', type=Path)
    parser.add_argument('--initial-checkpoint', type=Path)
    parser.add_argument('--repvl-checkpoint', type=Path)
    parser.add_argument('--tessera-checkpoint', type=Path)
    parser.add_argument('--repvl-config', type=Path)
    parser.add_argument('--tessera-config', type=Path)
    parser.add_argument('--validate-report', type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.validate_report is not None:
        if any((args.initial, args.repvl_4k, args.tessera_4k, args.output,
                args.expected_annotation, args.initial_checkpoint,
                args.repvl_checkpoint, args.tessera_checkpoint,
                args.repvl_config, args.tessera_config)):
            raise SystemExit('--validate-report cannot be combined with inputs')
        _validate_report(args.validate_report)
        return

    required = {
        'initial': args.initial,
        'repvl_4k': args.repvl_4k,
        'tessera_4k': args.tessera_4k,
        'output': args.output,
        'expected_annotation': args.expected_annotation,
        'initial_checkpoint': args.initial_checkpoint,
        'repvl_checkpoint': args.repvl_checkpoint,
        'tessera_checkpoint': args.tessera_checkpoint,
        'repvl_config': args.repvl_config,
        'tessera_config': args.tessera_config,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise SystemExit(f'missing diagnostic arguments: {", ".join(missing)}')

    logs = {}
    metrics = {}
    annotation = args.expected_annotation.resolve()
    run_inputs = {
        'initial': {
            'checkpoint': args.initial_checkpoint.resolve(),
            'config': args.repvl_config.resolve(),
        },
        'repvl_4k': {
            'checkpoint': args.repvl_checkpoint.resolve(),
            'config': args.repvl_config.resolve(),
        },
        'tessera_4k': {
            'checkpoint': args.tessera_checkpoint.resolve(),
            'config': args.tessera_config.resolve(),
        },
    }
    for name in ('initial', 'repvl_4k', 'tessera_4k'):
        log_path, values = resolve_completed_log(required[name])
        _validate_log_provenance(
            log_path,
            checkpoint=run_inputs[name]['checkpoint'],
            config=run_inputs[name]['config'],
            annotation=annotation)
        logs[name] = str(log_path)
        metrics[name] = values
    report = audit_diagnostics(
        initial=metrics['initial'],
        repvl_4k=metrics['repvl_4k'],
        tessera_4k=metrics['tessera_4k'],
        min_ap_drop=args.min_ap_drop)
    report['logs'] = logs
    report['provenance'] = {
        'annotation': str(annotation),
        'runs': {
            name: {
                key: str(value) for key, value in inputs.items()
            }
            for name, inputs in run_inputs.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n',
                           encoding='utf-8')
    print(f"diagnostic decision: {report['decision']}")
    print(f'diagnostic report: {args.output}')


if __name__ == '__main__':
    main()
