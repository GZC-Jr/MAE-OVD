import importlib.util
from pathlib import Path

import pytest

TOOL_PATH = (Path(__file__).resolve().parents[1]
             / 'tools/audit_tessera_smoke_metrics.py')
SPEC = importlib.util.spec_from_file_location('tessera_smoke_metrics',
                                               TOOL_PATH)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def _metrics(values):
    return dict(zip(AUDIT.METRIC_NAMES, values))


def _lvis_metrics(values):
    return dict(zip(AUDIT.LVIS_METRIC_NAMES, values))


def test_parse_metrics_requires_one_complete_summary():
    parsed = AUDIT.parse_metrics(
        'prefix\nbbox_mAP_copypaste: 0.382 0.493 0.419 0.290 0.426 0.521\n')
    assert [float(parsed[name]) for name in AUDIT.METRIC_NAMES] == [
        0.382, 0.493, 0.419, 0.290, 0.426, 0.521
    ]

    with pytest.raises(ValueError, match='exactly one'):
        AUDIT.parse_metrics('no completed metric line')


def test_parse_lvis_metrics_and_audit_all_nine_registered_values():
    parsed = AUDIT.parse_metrics(
        'Epoch(test) [1/1] '
        'lvis/bbox_AP: 0.3460  lvis/bbox_AP50: 0.4550  '
        'lvis/bbox_AP75: 0.3770  lvis/bbox_APs: 0.2540  '
        'lvis/bbox_APm: 0.4570  lvis/bbox_APl: 0.5360  '
        'lvis/bbox_APr: 0.2910  lvis/bbox_APc: 0.3280  '
        'lvis/bbox_APf: 0.3720  data_time: 0.0006\n',
        metric_profile='lvis')
    assert [float(parsed[name]) for name in AUDIT.LVIS_METRIC_NAMES] == [
        0.346, 0.455, 0.377, 0.254, 0.457, 0.536, 0.291, 0.328, 0.372,
    ]

    initial = _lvis_metrics(
        [0.346, 0.455, 0.377, 0.254, 0.457, 0.536, 0.291, 0.328, 0.372])
    seed_runs = {
        str(seed): {
            'repvl': initial,
            'tessera': _lvis_metrics(
                [0.347, 0.456, 0.378, 0.255, 0.458, 0.537,
                 0.292, 0.329, 0.373]),
        }
        for seed in (3407, 3408, 3409)
    }
    report = AUDIT.audit_multiseed_replacement(
        official_initial=initial,
        seed_runs=seed_runs,
        bootstrap_samples=101,
        bootstrap_seed=17,
        metric_names=AUDIT.LVIS_METRIC_NAMES,
        metric_profile='lvis')

    assert report['passed']
    assert report['metric_profile'] == 'lvis'
    assert report['metric_order'] == list(AUDIT.LVIS_METRIC_NAMES)


def test_current_smoke_result_fails_only_the_preregistered_tessera_gates():
    initial = _metrics([0.382, 0.493, 0.419, 0.290, 0.426, 0.521])
    report = AUDIT.audit_metrics(
        initial_repvl=initial,
        initial_tessera=initial,
        finetuned_repvl=_metrics(
            [0.383, 0.493, 0.419, 0.290, 0.426, 0.522]),
        finetuned_tessera=_metrics(
            [0.383, 0.492, 0.420, 0.290, 0.425, 0.522]))

    assert not report['passed']
    assert report['checks']['initial_outputs_equal']
    assert report['checks']['repvl_finetuned_not_below_initial']
    assert report['failed_metrics'] == {
        'tessera_finetuned_not_below_initial': ['AP50', 'APm'],
        'tessera_finetuned_not_below_repvl': ['AP50', 'APm'],
    }


def test_equal_or_better_tessera_passes_all_six_metric_checks():
    initial = _metrics([0.382, 0.493, 0.419, 0.290, 0.426, 0.521])
    repvl = _metrics([0.383, 0.493, 0.419, 0.290, 0.426, 0.522])
    tessera = _metrics([0.384, 0.493, 0.420, 0.291, 0.426, 0.523])

    report = AUDIT.audit_metrics(initial, initial, repvl, tessera)

    assert report['passed']
    assert report['failed_metrics'] == {}
    assert all(report['checks'].values())


def test_paired_audit_rejects_any_candidate_regression():
    reference = _metrics([0.383, 0.493, 0.419, 0.290, 0.426, 0.522])
    candidate = _metrics([0.383, 0.493, 0.420, 0.290, 0.425, 0.523])

    report = AUDIT.audit_paired_metrics(reference, candidate)

    assert not report['passed']
    assert report['failed_metrics'] == {
        'candidate_not_below_reference': ['APm'],
    }


def test_paired_audit_accepts_exact_metric_parity():
    metrics = _metrics([0.383, 0.493, 0.419, 0.290, 0.426, 0.522])

    report = AUDIT.audit_paired_metrics(metrics, metrics)

    assert report['passed']
    assert report['decision'] == 'paired_audit_gate_passed'


def test_multiseed_replacement_requires_every_seed_to_clear_both_bounds():
    initial = _metrics([0.382, 0.493, 0.419, 0.290, 0.426, 0.521])
    seed_runs = {
        '3407': {
            'repvl': _metrics([0.383, 0.494, 0.420, 0.291, 0.427, 0.522]),
            'tessera': _metrics([0.384, 0.495, 0.421, 0.292, 0.428, 0.523]),
        },
        '3408': {
            'repvl': _metrics([0.382, 0.493, 0.419, 0.290, 0.426, 0.521]),
            'tessera': _metrics([0.383, 0.494, 0.420, 0.291, 0.427, 0.522]),
        },
        '3409': {
            'repvl': _metrics([0.384, 0.495, 0.421, 0.292, 0.428, 0.523]),
            'tessera': _metrics([0.385, 0.496, 0.422, 0.293, 0.429, 0.524]),
        },
    }

    report = AUDIT.audit_multiseed_replacement(
        official_initial=initial,
        seed_runs=seed_runs,
        bootstrap_samples=101,
        bootstrap_seed=17)

    assert report['passed']
    assert report['checks'] == {
        'each_seed_tessera_not_below_initial': True,
        'each_seed_tessera_not_below_repvl': True,
        'mean_tessera_not_below_initial': True,
        'mean_tessera_not_below_repvl': True,
        'bootstrap_lower_tessera_not_below_initial': True,
        'bootstrap_lower_tessera_not_below_repvl': True,
    }
    assert report['summary']['seed_count'] == 3
    assert report['summary']['paired_bootstrap']['samples'] == 101


def test_multiseed_replacement_rejects_one_seed_regression_even_if_mean_is_up():
    initial = _metrics([0.382, 0.493, 0.419, 0.290, 0.426, 0.521])
    seed_runs = {
        '3407': {
            'repvl': initial,
            'tessera': _metrics([0.390, 0.500, 0.430, 0.300, 0.435, 0.530]),
        },
        '3408': {
            'repvl': initial,
            'tessera': _metrics([0.390, 0.492, 0.430, 0.300, 0.435, 0.530]),
        },
        '3409': {
            'repvl': initial,
            'tessera': _metrics([0.390, 0.500, 0.430, 0.300, 0.435, 0.530]),
        },
    }

    report = AUDIT.audit_multiseed_replacement(
        official_initial=initial,
        seed_runs=seed_runs,
        bootstrap_samples=101,
        bootstrap_seed=17)

    assert not report['passed']
    assert not report['checks']['each_seed_tessera_not_below_initial']
    assert not report['checks']['each_seed_tessera_not_below_repvl']
    assert report['failed_metrics']['3408:tessera_not_below_initial'] == [
        'AP50']
    assert report['failed_metrics']['3408:tessera_not_below_repvl'] == [
        'AP50']


def test_multiseed_replacement_requires_the_preregistered_seed_count():
    metrics = _metrics([0.382, 0.493, 0.419, 0.290, 0.426, 0.521])
    with pytest.raises(ValueError, match='at least 3 seeds'):
        AUDIT.audit_multiseed_replacement(
            official_initial=metrics,
            seed_runs={'3407': {'repvl': metrics, 'tessera': metrics}},
            bootstrap_samples=1)
