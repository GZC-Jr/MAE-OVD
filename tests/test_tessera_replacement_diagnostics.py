import importlib.util
import json
from decimal import Decimal
from pathlib import Path

import pytest

TOOL_PATH = (Path(__file__).resolve().parents[1]
             / 'tools/audit_tessera_replacement_diagnostics.py')
SPEC = importlib.util.spec_from_file_location('tessera_replacement_diagnostics',
                                               TOOL_PATH)
DIAGNOSTICS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DIAGNOSTICS)


def _metrics(values):
    return {
        name: Decimal(str(value))
        for name, value in zip(DIAGNOSTICS.METRIC_NAMES, values)
    }


def _write_log(path, *, checkpoint, config, annotation, metrics):
    lines = [
        f'load_from = {str(checkpoint)!r}',
        f'evidence_checkpoint_path = {str(checkpoint)!r}',
        f'evidence_config_path = {str(config)!r}',
        f'evidence_dataset_annotation = {str(annotation)!r}',
        f'evidence_evaluator_annotation = {str(annotation)!r}',
        'bbox_mAP_copypaste: ' + ' '.join(
            str(metrics[name]) for name in DIAGNOSTICS.METRIC_NAMES),
    ]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _write_diagnostic_report(tmp_path):
    annotation = tmp_path / 'development2.json'
    annotation.write_text('{}', encoding='utf-8')
    inputs = {
        'initial': _metrics([0.382, 0.493, 0.419, 0.290, 0.426, 0.521]),
        'repvl_4k': _metrics([0.039, 0.052, 0.041, 0.029, 0.060, 0.094]),
        'tessera_4k': _metrics([0.052, 0.068, 0.057, 0.032, 0.081, 0.116]),
    }
    logs = {}
    runs = {}
    for name, metrics in inputs.items():
        checkpoint = tmp_path / f'{name}.pth'
        config = tmp_path / f'{name}.py'
        checkpoint.write_text('', encoding='utf-8')
        config.write_text('', encoding='utf-8')
        log = tmp_path / f'{name}.log'
        _write_log(
            log,
            checkpoint=checkpoint,
            config=config,
            annotation=annotation,
            metrics=metrics)
        logs[name] = str(log)
        runs[name] = {
            'checkpoint': str(checkpoint.resolve()),
            'config': str(config.resolve()),
        }

    report = DIAGNOSTICS.audit_diagnostics(
        inputs['initial'], inputs['repvl_4k'], inputs['tessera_4k'])
    report['logs'] = logs
    report['provenance'] = {
        'annotation': str(annotation.resolve()),
        'runs': runs,
    }
    path = tmp_path / 'diagnostic.json'
    path.write_text(json.dumps(report), encoding='utf-8')
    return path, logs


def test_full_model_collapse_requires_both_arms_and_all_six_metrics():
    initial = _metrics([0.382, 0.493, 0.419, 0.290, 0.426, 0.521])
    repvl = _metrics([0.039, 0.052, 0.041, 0.029, 0.060, 0.094])
    tessera = _metrics([0.052, 0.068, 0.057, 0.032, 0.081, 0.116])

    report = DIAGNOSTICS.audit_diagnostics(initial, repvl, tessera)

    assert report['stability_failure_confirmed']
    assert report['decision'] == 'full_model_update_stability_failure_confirmed'
    assert all(report['checks'].values())


def test_one_non_regressing_metric_blocks_stable_protocol_authorization():
    initial = _metrics([0.382, 0.493, 0.419, 0.290, 0.426, 0.521])
    repvl = _metrics([0.039, 0.052, 0.041, 0.029, 0.060, 0.094])
    tessera = _metrics([0.052, 0.493, 0.057, 0.032, 0.081, 0.116])

    report = DIAGNOSTICS.audit_diagnostics(initial, repvl, tessera)

    assert not report['stability_failure_confirmed']
    assert not report['checks']['tessera_all_six_below_initial']
    assert report['checks']['tessera_ap_drop_at_least_minimum']


def test_diagnostic_report_revalidates_source_logs_and_provenance(tmp_path):
    report, _ = _write_diagnostic_report(tmp_path)

    DIAGNOSTICS._validate_report(report)


def test_diagnostic_report_rejects_tampered_log_provenance(tmp_path):
    report, logs = _write_diagnostic_report(tmp_path)
    log = Path(logs['tessera_4k'])
    expected = (
        f"evidence_config_path = {str(tmp_path / 'tessera_4k.py')!r}")
    text = log.read_text(encoding='utf-8').replace(
        expected, "evidence_config_path = '/wrong/config.py'")
    log.write_text(text, encoding='utf-8')

    with pytest.raises(ValueError, match='wrong evidence_config_path'):
        DIAGNOSTICS._validate_report(report)
