import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

TOOL_PATH = (Path(__file__).resolve().parents[1] /
             'tools/audit_tessera_replacement_final.py')
SPEC = importlib.util.spec_from_file_location('tessera_replacement_final',
                                               TOOL_PATH)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding='utf-8')


def _artifact_record(path):
    content = path.read_bytes()
    return {
        'path': str(path.resolve()),
        'sha256': hashlib.sha256(content).hexdigest(),
        'bytes': len(content),
    }


def _metrics(domain):
    return {
        name: round(0.4 + index * 0.01, 2)
        for index, name in enumerate(AUDIT.METRIC_ORDERS[domain])
    }


def _metric_line(domain, metrics):
    order = AUDIT.METRIC_ORDERS[domain]
    if domain == 'objects365':
        values = ' '.join(f'{metrics[name]:.3f}' for name in order)
        return f'bbox_mAP_copypaste: {values}'
    values = '  '.join(
        f'lvis/bbox_{name}: {metrics[name]:.4f}' for name in order)
    return f'Epoch(test) [1/1] {values}  data_time: 0.001'


def _write_eval_log(path, *, checkpoint, config, annotation, domain, metrics):
    path.parent.mkdir(parents=True, exist_ok=True)
    assignments = {
        'load_from': str(checkpoint),
        'evidence_checkpoint_path': str(checkpoint),
        'evidence_config_path': str(config),
        'evidence_dataset_annotation': str(annotation),
        'evidence_evaluator_annotation': str(annotation),
    }
    lines = [f'{name} = {value!r}' for name, value in assignments.items()]
    lines.append(_metric_line(domain, metrics))
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _metric_report(domain, roots, checkpoints, official_checkpoint,
                   config_paths, annotation, policy, passed=True):
    initial = _metrics(domain)
    seed_runs = {}
    seed_logs = {}
    for index, (seed, paths) in enumerate(roots['seeds'].items()):
        repvl = dict(initial)
        tessera = dict(initial)
        if not passed and index == 0:
            tessera['AP'] -= 0.01
        seed_runs[seed] = {'repvl': repvl, 'tessera': tessera}
        seed_logs[seed] = {}
        for arm, root in paths.items():
            log_path = Path(root) / f'{arm}.log'
            _write_eval_log(
                log_path,
                checkpoint=checkpoints[seed][arm],
                config=config_paths[arm],
                annotation=annotation,
                domain=domain,
                metrics=seed_runs[seed][arm])
            seed_logs[seed][arm] = str(log_path)

    initial_log = Path(roots['initial']) / 'initial.log'
    _write_eval_log(
        initial_log,
        checkpoint=official_checkpoint,
        config=config_paths['repvl'],
        annotation=annotation,
        domain=domain,
        metrics=initial)
    report = AUDIT.audit_multiseed_replacement(
        official_initial=initial,
        seed_runs=seed_runs,
        tolerance=policy['reported_precision_tolerance'],
        bootstrap_samples=policy['bootstrap_samples'],
        bootstrap_confidence=policy['bootstrap_confidence'],
        bootstrap_seed=policy['bootstrap_seed'],
        min_seeds=policy['minimum_seed_count'],
        metric_names=tuple(AUDIT.METRIC_ORDERS[domain]),
        metric_profile=AUDIT.METRIC_PROFILES[domain])
    report['logs'] = {
        'official_initial': str(initial_log),
        'seeds': seed_logs,
    }
    return report


def _checkpoint_arm_report(arm):
    allowed_changes = {
        'bbox_head.head_module.cls_contrasts.0.bias': {
            'changed_elements': 1,
        },
    }
    inherited = 2
    extras = {}
    if arm == 'tessera':
        extras = {
            'ToA-SAG': ['neck.fuse_td_blocks.0.toa_sag.scale'],
            'CMB': ['neck.cmb_reduce.0.weight'],
            'VLG-CSP': [
                f'neck.fuse_td_blocks.0.txt_blocks.synthetic_{index}'
                for index in range(112)
            ],
            'TIA': ['neck.tessera_text_anchor.scale'],
        }
    extra_count = sum(len(names) for names in extras.values())
    return {
        'variant': arm,
        'passed': True,
        'reference_tensors': inherited,
        'candidate_tensors': inherited + extra_count,
        'inherited_tensors_expected': inherited,
        'inherited_tensors_unchanged': inherited - len(allowed_changes),
        'allowed_inherited_changes': allowed_changes,
        'shared_trainable_tensors_changed': True,
        'forbidden_inherited_changes': {},
        'shape_mismatches': {},
        'missing_inherited_tensors': [],
        'unexpected_candidate_tensors': [],
        'allowed_extra_tensors': extras,
        'missing_tessera_module_groups': [],
    }


def _write_training_audits(audit_root, official_checkpoint, checkpoints, *,
                           configs, train_annotation, seed, protocol):
    checkpoint_audit = audit_root / 'checkpoint_audit.json'
    repvl_bn = audit_root / 'repvl_pan/batch_norm_freeze.json'
    tessera_bn = audit_root / 'tessera_pan/batch_norm_freeze.json'
    trainability = audit_root / 'tessera_pan/tessera_trainability.json'
    _write_json(checkpoint_audit, {
        'schema_version': 2,
        'reference': str(official_checkpoint.resolve()),
        'candidates': checkpoints,
        'artifacts': {
            'reference': _artifact_record(official_checkpoint),
            'candidates': {
                arm: _artifact_record(Path(path))
                for arm, path in checkpoints.items()
            },
        },
        'passed': True,
        'reports': {
            arm: _checkpoint_arm_report(arm)
            for arm in ('repvl', 'tessera')
        },
    })
    for arm, path in (('repvl', repvl_bn), ('tessera', tessera_bn)):
        _write_json(path, {
            'schema_version': 1,
            'iterations': protocol['max_iters_per_arm'],
            'batch_norm_modules': 1,
            'snapshotted_buffers': 3,
            'all_stats_unchanged': True,
            'changed_buffers': {},
            'missing_buffers': [],
            'training_provenance': {
                'config': str(Path(configs[arm]).resolve()),
                'load_from': str(official_checkpoint.resolve()),
                'train_annotation': str(train_annotation.resolve()),
                'seed': int(seed),
                'batch_size_per_gpu': protocol['batch_size_per_gpu'],
                'max_iters': protocol['max_iters_per_arm'],
                'base_lr': protocol['base_lr'],
                'work_dir': str(path.parent.resolve()),
            },
        })
    module_result = {
        'parameter_tensors': 2,
        'changed_parameter_tensors': 1,
        'parameter_delta_l2': 0.1,
        'max_abs_parameter_change': 0.1,
        'nonzero_gradient_seen': True,
        'gradients_finite': True,
        'max_abs_gradient': 0.01,
        'active': True,
    }
    _write_json(trainability, {
        'schema_version': 1,
        'iterations': 10000,
        'all_modules_active': True,
        'modules': {
            name: dict(module_result)
            for name in ('toa_sag', 'cmb', 'vlg_csp', 'tia')
        },
    })
    return {
        'checkpoint_audit': str(checkpoint_audit),
        'repvl_batch_norm': str(repvl_bn),
        'tessera_batch_norm': str(tessera_bn),
        'tessera_trainability': str(trainability),
    }


def _forward_report(annotation, audit_annotation, config_paths, checkpoints,
                    policy):
    arm_result = {
        'batch_size': policy['batch_size'],
        'warmup_images': policy['warmup_images_per_arm'],
        'measured_images': policy['measured_images_per_arm'],
        'mean_ms_per_image': 4.0,
        'median_ms_per_image': 3.5,
        'p90_ms_per_image': 5.0,
        'images_per_second': 250.0,
        'peak_allocated_mib': 512.0,
        'peak_reserved_mib': 640.0,
    }
    return {
        'schema_version': 1,
        'scope': AUDIT.FORWARD_SCOPE,
        'annotation_file': str(annotation),
        'forbidden_annotations': [str(audit_annotation)],
        'device': 'Test GPU',
        'cuda_visible_devices': '1',
        'torch_version': 'test',
        'cuda_version': 'test',
        'arms': {
            arm: {
                'config': str(config_paths[arm]),
                'checkpoint': str(checkpoints[arm]),
                **arm_result,
            }
            for arm in ('repvl', 'tessera')
        },
        'tessera_vs_repvl': {
            'mean_latency_ratio': 1.0,
            'median_latency_ratio': 1.0,
            'throughput_ratio': 1.0,
            'peak_allocated_mib_delta': 0.0,
        },
    }


def _manifest(tmp_path):
    seeds = ['3407', '3408', '3409']
    metric_policy = {
        'reported_precision_tolerance': 0.0,
        'minimum_seed_count': 3,
        'bootstrap_samples': 101,
        'bootstrap_confidence': 0.95,
        'bootstrap_seed': 17,
    }
    forward_policy = {
        'batch_size': 1,
        'warmup_images_per_arm': 20,
        'measured_images_per_arm': 200,
    }
    protocol = {
        'seeds': seeds,
        'max_iters_per_arm': 10000,
        'batch_size_per_gpu': 1,
        'base_lr': 1e-4,
        'warmup_iters': 1000,
        'metric_audit': metric_policy,
        'forward_benchmark': forward_policy,
    }
    config_paths = {}
    files = {}
    checkpoints = {}
    training_audits = {}
    evaluations = {}
    forward_paths = {}
    audits = {}
    official_checkpoint = tmp_path / 'official.pth'
    official_checkpoint.write_text('official', encoding='utf-8')
    files['official_checkpoint'] = {'path': str(official_checkpoint)}
    for domain in ('objects365', 'lvis'):
        domain_root = tmp_path / domain
        config_paths[domain] = {}
        for arm in ('repvl', 'tessera'):
            config = domain_root / f'{arm}.py'
            config.parent.mkdir(parents=True, exist_ok=True)
            config.write_text('', encoding='utf-8')
            config_paths[domain][arm] = config
            files[AUDIT.FILE_LABELS[domain][arm]] = {'path': str(config)}

        benchmark_annotation = domain_root / 'benchmark.json'
        benchmark_annotation.write_text('{}', encoding='utf-8')
        files[AUDIT.FORWARD_ANNOTATION_LABELS[domain]] = {
            'path': str(benchmark_annotation),
        }
        train_annotation = benchmark_annotation
        if domain == 'objects365':
            train_annotation = domain_root / 'train.json'
            train_annotation.write_text('{}', encoding='utf-8')
        files[AUDIT.TRAIN_ANNOTATION_LABELS[domain]] = {
            'path': str(train_annotation),
        }
        checkpoints[domain] = {}
        training_audits[domain] = {}
        for seed in seeds:
            checkpoints[domain][seed] = {}
            for arm in ('repvl', 'tessera'):
                checkpoint = (domain_root / f'seed_{seed}' / f'{arm}_pan' /
                              'iter_10000.pth')
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                checkpoint.write_text(f'{domain}-{seed}-{arm}', encoding='utf-8')
                checkpoints[domain][seed][arm] = str(checkpoint)
            training_audits[domain][seed] = _write_training_audits(
                domain_root / f'seed_{seed}', official_checkpoint,
                checkpoints[domain][seed],
                configs=config_paths[domain],
                train_annotation=train_annotation,
                seed=seed,
                protocol=protocol)

        audit = domain_root / 'audit.json'
        audit.write_text('{}', encoding='utf-8')
        audit_key = ('objects365_audit3' if domain == 'objects365'
                     else 'lvis_minival')
        audits[audit_key] = {'annotation_file': str(audit)}
        audit_name = 'audit3' if domain == 'objects365' else 'minival'
        evaluations[domain] = {
            'initial': str(domain_root / f'eval_{audit_name}_initial_repvl'),
            'seeds': {
                seed: {
                    arm: str(domain_root / f'eval_{audit_name}_{seed}_{arm}')
                    for arm in ('repvl', 'tessera')
                }
                for seed in seeds
            },
        }
        forward_paths[domain] = str(domain_root / 'forward.json')

    final_lock = tmp_path / 'final_audits_consumed.lock'
    final_lock.mkdir()
    return {
        'protocol': protocol,
        'files': files,
        'expected_checkpoints': checkpoints,
        'expected_evaluations': evaluations,
        'expected_training_audits': training_audits,
        'expected_forward_benchmarks': forward_paths,
        'expected_metric_reports': {
            domain: str(tmp_path / f'{domain}_metrics.json')
            for domain in ('objects365', 'lvis')
        },
        'expected_final_evidence_report': str(tmp_path / 'final.json'),
        'final_audits_lock': str(final_lock),
        'audits': audits,
    }, config_paths


def _write_evidence(tmp_path, manifest, config_paths, lvis_passed=True):
    metric_paths = {}
    forward_paths = {}
    for domain in ('objects365', 'lvis'):
        audit_key = ('objects365_audit3' if domain == 'objects365'
                     else 'lvis_minival')
        audit_annotation = Path(manifest['audits'][audit_key]['annotation_file'])
        metric = Path(manifest['expected_metric_reports'][domain])
        _write_json(
            metric,
            _metric_report(
                domain,
                manifest['expected_evaluations'][domain],
                manifest['expected_checkpoints'][domain],
                manifest['files']['official_checkpoint']['path'],
                config_paths[domain],
                audit_annotation,
                manifest['protocol']['metric_audit'],
                passed=domain != 'lvis' or lvis_passed))
        metric_paths[domain] = metric
        forward = Path(manifest['expected_forward_benchmarks'][domain])
        benchmark_annotation = Path(
            manifest['files'][AUDIT.FORWARD_ANNOTATION_LABELS[domain]]['path'])
        _write_json(
            forward,
            _forward_report(
                benchmark_annotation,
                audit_annotation,
                config_paths[domain],
                manifest['expected_checkpoints'][domain]['3407'],
                manifest['protocol']['forward_benchmark']))
        forward_paths[domain] = forward
    return metric_paths, forward_paths


def _audit(tmp_path, manifest, metric_paths, forward_paths):
    return AUDIT.audit_final_evidence(
        manifest_path=tmp_path / 'manifest.json',
        objects365_metrics=metric_paths['objects365'],
        lvis_metrics=metric_paths['lvis'],
        objects365_forward=forward_paths['objects365'],
        lvis_forward=forward_paths['lvis'])


def test_final_evidence_requires_both_domains_and_forward_reports(
        tmp_path, monkeypatch):
    manifest, config_paths = _manifest(tmp_path)
    monkeypatch.setattr(AUDIT, 'verify_manifest', lambda *args, **kwargs: manifest)
    metric_paths, forward_paths = _write_evidence(
        tmp_path, manifest, config_paths)

    report = _audit(tmp_path, manifest, metric_paths, forward_paths)

    assert report['passed']
    assert report['decision'] == (
        'final_objects365_lvis_replacement_evidence_passed')


def test_final_evidence_rejects_a_failed_lvis_gate(tmp_path, monkeypatch):
    manifest, config_paths = _manifest(tmp_path)
    monkeypatch.setattr(AUDIT, 'verify_manifest', lambda *args, **kwargs: manifest)
    metric_paths, forward_paths = _write_evidence(
        tmp_path, manifest, config_paths, lvis_passed=False)

    report = _audit(tmp_path, manifest, metric_paths, forward_paths)

    assert not report['passed']
    assert not report['checks']['lvis_multi_seed_gate_passed']


def test_final_evidence_rejects_wrong_evaluation_annotation(
        tmp_path, monkeypatch):
    manifest, config_paths = _manifest(tmp_path)
    monkeypatch.setattr(AUDIT, 'verify_manifest', lambda *args, **kwargs: manifest)
    metric_paths, forward_paths = _write_evidence(
        tmp_path, manifest, config_paths)
    log = Path(manifest['expected_evaluations']['lvis']['seeds']['3407']['repvl']) \
        / 'repvl.log'
    audit_annotation = manifest['audits']['lvis_minival']['annotation_file']
    benchmark_annotation = manifest['files']['lvis_train_annotation']['path']
    log.write_text(
        log.read_text(encoding='utf-8').replace(
            audit_annotation, benchmark_annotation),
        encoding='utf-8')

    with pytest.raises(ValueError, match='evidence_dataset_annotation'):
        _audit(tmp_path, manifest, metric_paths, forward_paths)


def test_final_evidence_rejects_checkpoint_changed_after_training_audit(
        tmp_path, monkeypatch):
    manifest, config_paths = _manifest(tmp_path)
    monkeypatch.setattr(AUDIT, 'verify_manifest', lambda *args, **kwargs: manifest)
    metric_paths, forward_paths = _write_evidence(
        tmp_path, manifest, config_paths)
    checkpoint = Path(
        manifest['expected_checkpoints']['objects365']['3408']['tessera'])
    checkpoint.write_text('changed-after-audit', encoding='utf-8')

    with pytest.raises(ValueError, match='changed after audit'):
        _audit(tmp_path, manifest, metric_paths, forward_paths)


def test_final_evidence_rejects_incomplete_trainability_details(
        tmp_path, monkeypatch):
    manifest, config_paths = _manifest(tmp_path)
    monkeypatch.setattr(AUDIT, 'verify_manifest', lambda *args, **kwargs: manifest)
    metric_paths, forward_paths = _write_evidence(
        tmp_path, manifest, config_paths)
    path = Path(manifest['expected_training_audits']['lvis']['3409']
                ['tessera_trainability'])
    trainability = json.loads(path.read_text(encoding='utf-8'))
    trainability['modules']['tia']['nonzero_gradient_seen'] = False
    _write_json(path, trainability)

    with pytest.raises(ValueError, match='invalid gradients for tia'):
        _audit(tmp_path, manifest, metric_paths, forward_paths)


@pytest.mark.parametrize(
    ('field', 'value'),
    [
        ('config', '/wrong/config.py'),
        ('load_from', '/wrong/checkpoint.pth'),
        ('train_annotation', '/wrong/train.json'),
        ('seed', 9999),
        ('batch_size_per_gpu', 2),
        ('max_iters', 9999),
        ('base_lr', 2e-4),
        ('work_dir', '/wrong/work_dir'),
    ])
def test_final_evidence_rejects_wrong_batch_norm_training_provenance(
        tmp_path, monkeypatch, field, value):
    manifest, config_paths = _manifest(tmp_path)
    monkeypatch.setattr(AUDIT, 'verify_manifest', lambda *args, **kwargs: manifest)
    metric_paths, forward_paths = _write_evidence(
        tmp_path, manifest, config_paths)
    path = Path(manifest['expected_training_audits']['objects365']['3407']
                ['repvl_batch_norm'])
    report = json.loads(path.read_text(encoding='utf-8'))
    report['training_provenance'][field] = value
    _write_json(path, report)

    with pytest.raises(ValueError, match=f'wrong training {field}'):
        _audit(tmp_path, manifest, metric_paths, forward_paths)


def test_final_evidence_rejects_batch_norm_audit_outside_work_dir(
        tmp_path, monkeypatch):
    manifest, config_paths = _manifest(tmp_path)
    monkeypatch.setattr(AUDIT, 'verify_manifest', lambda *args, **kwargs: manifest)
    metric_paths, forward_paths = _write_evidence(
        tmp_path, manifest, config_paths)
    original = Path(manifest['expected_training_audits']['lvis']['3408']
                    ['tessera_batch_norm'])
    outside = tmp_path / 'outside_work_dir/batch_norm_freeze.json'
    _write_json(outside, json.loads(original.read_text(encoding='utf-8')))
    manifest['expected_training_audits']['lvis']['3408'][
        'tessera_batch_norm'] = str(outside)

    with pytest.raises(ValueError, match='outside the registered work directory'):
        _audit(tmp_path, manifest, metric_paths, forward_paths)


def test_final_evidence_rejects_unregistered_forward_sample_count(
        tmp_path, monkeypatch):
    manifest, config_paths = _manifest(tmp_path)
    monkeypatch.setattr(AUDIT, 'verify_manifest', lambda *args, **kwargs: manifest)
    metric_paths, forward_paths = _write_evidence(
        tmp_path, manifest, config_paths)
    forward = json.loads(
        forward_paths['objects365'].read_text(encoding='utf-8'))
    forward['arms']['tessera']['measured_images'] = 199
    _write_json(forward_paths['objects365'], forward)

    with pytest.raises(ValueError, match='wrong tessera measured_images'):
        _audit(tmp_path, manifest, metric_paths, forward_paths)
