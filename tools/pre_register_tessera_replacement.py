#!/usr/bin/env python3
"""Create or verify the immutable final TesseraPAN replacement manifest.

The final claim is intentionally two-domain: Objects365 and LVIS each receive
the same fixed-budget, seed-paired RepVL/Tessera training protocol. The
manifest is created before either domain is trained, records all input hashes
and every expected checkpoint, and is never rewritten. Both final evaluation
splits remain unavailable until every registered checkpoint and both
forward-only benchmarks have completed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, List, Mapping
from urllib.parse import urlparse

from mmengine.config import Config

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_MANIFEST = (
    REPO_ROOT / 'data/tessera_pan_replacement_v1val/protocol_manifest.json')
DEFAULT_OBJECTS365_TRAIN_ANN = Path(
    '/mnt/sdd/DuskDataSet/Train_dataset/Objects365/train/'
    'butian_obj_train_v1only_clean.json')
DEFAULT_OBJECTS365_CLASS_TEXT = (
    REPO_ROOT.parent / 'YOLO-World/data/texts/obj365v1_class_texts.json')
DEFAULT_OBJ365_REPVL_CONFIG = (
    REPO_ROOT / 'configs/tessera_pan/'
    'repvl_pan_obj365_replacement_frozen_10k.py')
DEFAULT_OBJ365_TESSERA_CONFIG = (
    REPO_ROOT / 'configs/tessera_pan/'
    'tessera_pan_obj365_replacement_frozen_10k.py')
DEFAULT_LVIS_REPVL_CONFIG = (
    REPO_ROOT / 'configs/tessera_pan/'
    'repvl_pan_lvis_replacement_frozen_10k.py')
DEFAULT_LVIS_TESSERA_CONFIG = (
    REPO_ROOT / 'configs/tessera_pan/'
    'tessera_pan_lvis_replacement_frozen_10k.py')
DEFAULT_LVIS_ROOT = Path('/mnt/sdd/DuskDataSet/Train_dataset/LVIS')
DEFAULT_LVIS_TRAIN_ANN = DEFAULT_LVIS_ROOT / 'annotations/lvis_v1_train.json'
DEFAULT_LVIS_MINIVAL_ANN = (
    DEFAULT_LVIS_ROOT / 'lvis_v1_minival_inserted_image_name.json')
DEFAULT_LVIS_CLASS_TEXT = (
    REPO_ROOT.parent / 'YOLO-World/data/texts/lvis_v1_class_texts.json')
DEFAULT_CHECKPOINT = (
    REPO_ROOT.parent / 'YOLO-World/weights/'
    'yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth')
DEFAULT_OUTPUT_ROOT = REPO_ROOT / 'work_dirs/tessera_pan_replacement_final'
DEFAULT_DIAGNOSTIC_REPORT = (
    REPO_ROOT / 'work_dirs/tessera_pan_replacement_diagnostics/'
    'diagnostic_development2.json')
DIAGNOSTIC_ROOT = REPO_ROOT / 'work_dirs/tessera_pan_replacement_diagnostics'
DIAGNOSTIC_REPVL_CONFIG = (
    REPO_ROOT / 'configs/tessera_pan/repvl_pan_obj365_full_probe_4k.py')
DIAGNOSTIC_TESSERA_CONFIG = (
    REPO_ROOT / 'configs/tessera_pan/tessera_pan_obj365_full_probe_4k.py')
DIAGNOSTIC_REPVL_CHECKPOINT = (
    REPO_ROOT / 'work_dirs/tessera_pan_full_probe_4k/repvl_pan/iter_4000.pth')
DIAGNOSTIC_TESSERA_CHECKPOINT = (
    REPO_ROOT / 'work_dirs/tessera_pan_full_probe_4k/tessera_pan/iter_4000.pth')
TESSERA_KEYS = (
    'toa_sag',
    'cmb_reduce',
    'tessera_text_anchor',
    'neck.fuse_td_blocks.0.txt_in',
    'neck.fuse_td_blocks.0.txt_blocks',
    'neck.fuse_td_blocks.0.out_proj',
    'neck.fuse_td_blocks.1.txt_in',
    'neck.fuse_td_blocks.1.txt_blocks',
    'neck.fuse_td_blocks.1.out_proj',
    'neck.fuse_bu_blocks.0.txt_in',
    'neck.fuse_bu_blocks.0.txt_blocks',
    'neck.fuse_bu_blocks.0.out_proj',
    'neck.fuse_bu_blocks.1.txt_in',
    'neck.fuse_bu_blocks.1.txt_blocks',
    'neck.fuse_bu_blocks.1.out_proj',
)
OBJECTS365_RESERVATION_CHECKS = {
    'prior_splits_image_id_overlap': 0,
    'prior_splits_file_name_overlap': 0,
    'development2_audit3_image_id_overlap': 0,
    'development2_audit3_file_name_overlap': 0,
    'all_source_images_exist': True,
    'all_images_are_objects365_v1': True,
    'category_ids_are_1_to_365': True,
    'category_names_match_prompts': True,
    'all_subset_annotations_model_valid': True,
}
REQUIRED_FILE_LABELS = {
    'objects365_data_manifest',
    'objects365_source_annotation',
    'objects365_prior_protocol_manifest',
    'objects365_train_annotation',
    'objects365_class_text',
    'objects365_development2_annotation',
    'objects365_audit3_annotation',
    'objects365_prior_train_annotation',
    'objects365_prior_heldout_annotation',
    'objects365_prior_audit_annotation',
    'objects365_prior_audit2_annotation',
    'lvis_train_annotation',
    'lvis_minival_annotation',
    'lvis_class_text',
    'official_checkpoint',
    'development2_diagnostic_report',
    'diagnostic_repvl_config',
    'diagnostic_tessera_config',
    'objects365_replacement_common_config',
    'lvis_replacement_common_config',
    'full_probe_base_config',
    'objects365_repvl_config',
    'objects365_tessera_config',
    'lvis_repvl_config',
    'lvis_tessera_config',
    'tessera_neck',
    'freeze_batch_norm_hook',
    'tessera_trainability_hook',
    'replacement_protocol_validator',
    'diagnostic_audit_tool',
    'train_entrypoint',
    'test_entrypoint',
    'metric_audit_tool',
    'checkpoint_audit_tool',
    'forward_benchmark_tool',
    'final_evidence_audit_tool',
    'final_protocol_launcher',
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _record(path: Path) -> dict:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        'path': str(path),
        'sha256': _sha256(path),
        'bytes': path.stat().st_size,
    }


def _resolved_config_record(path: Path) -> dict:
    path = path.resolve()
    config_text = Config.fromfile(
        path, import_custom_modules=False).pretty_text.encode('utf-8')
    return {
        'path': str(path),
        'sha256': hashlib.sha256(config_text).hexdigest(),
        'bytes': len(config_text),
    }


def _load_json(path: Path) -> dict:
    with path.open(encoding='utf-8') as input_file:
        return json.load(input_file)


def _resolve_annotation(raw_path: str, manifest_path: Path) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = manifest_path.parent / path
    return path.resolve()


def _resolve_dataset_annotation(dataset) -> Path:
    path = Path(dataset.ann_file)
    if not path.is_absolute():
        path = Path(dataset.data_root) / path
    return path.resolve()


def _validate_diagnostic_report(path: Path, development_ann: Path,
                                official_checkpoint: Path) -> None:
    from audit_tessera_replacement_diagnostics import _validate_report

    _validate_report(path)
    report = _load_json(path)
    if report.get('decision') != 'full_model_update_stability_failure_confirmed':
        raise ValueError(
            'stable final protocol requires a confirmed development2 '
            'full-model stability failure')
    if report.get('scope') != (
            'development2-only diagnosis of the short 4k full-model probe; '
            'it is not a final replacement evaluation and does not authorize '
            'audit3 access.'):
        raise ValueError('diagnostic report has an unexpected scope')
    if report.get('stability_failure_confirmed') is not True:
        raise ValueError('diagnostic report does not confirm a stability failure')
    if not all(report.get('checks', {}).values()):
        raise ValueError('diagnostic report contains a failed stability check')
    if report.get('metric_order') != ['AP', 'AP50', 'AP75', 'APs', 'APm', 'APl']:
        raise ValueError('diagnostic report has an unexpected metric order')
    expected_provenance = {
        'annotation': str(development_ann.resolve()),
        'runs': {
            'initial': {
                'checkpoint': str(official_checkpoint.resolve()),
                'config': str(DIAGNOSTIC_REPVL_CONFIG.resolve()),
            },
            'repvl_4k': {
                'checkpoint': str(DIAGNOSTIC_REPVL_CHECKPOINT.resolve()),
                'config': str(DIAGNOSTIC_REPVL_CONFIG.resolve()),
            },
            'tessera_4k': {
                'checkpoint': str(DIAGNOSTIC_TESSERA_CHECKPOINT.resolve()),
                'config': str(DIAGNOSTIC_TESSERA_CONFIG.resolve()),
            },
        },
    }
    if report.get('provenance') != expected_provenance:
        raise ValueError('diagnostic report has unexpected input provenance')
    for name in ('initial', 'repvl_4k', 'tessera_4k'):
        raw_log = report.get('logs', {}).get(name)
        if not raw_log:
            raise ValueError(f'diagnostic report lacks log provenance: {name}')
        try:
            Path(raw_log).resolve().relative_to(DIAGNOSTIC_ROOT.resolve())
        except ValueError as error:
            message = (
                f'diagnostic log is outside the development2 work root: {name}')
            raise ValueError(message) from error


def _normalise_seeds(raw_seeds: Iterable[str]) -> List[str]:
    seeds = [str(seed) for seed in raw_seeds]
    if len(seeds) < 3:
        raise ValueError('the final replacement protocol requires at least 3 seeds')
    if len(set(seeds)) != len(seeds):
        raise ValueError('seed identifiers must be unique')
    for seed in seeds:
        if not seed.isdigit():
            raise ValueError(f'seed must be a non-negative integer: {seed!r}')
    return seeds


def _check_frozen_optimizer(config_path: Path, cfg, expected_neck: str) -> None:
    keys = cfg.optim_wrapper.paramwise_cfg.custom_keys
    expected_keys = {
        'backbone', 'neck', 'bbox_head', 'logit_scale', 'cls_contrasts'}
    if expected_neck == 'TesseraPAN':
        expected_keys.update(TESSERA_KEYS)
    if set(keys) != expected_keys:
        raise ValueError(f'{config_path} has unregistered optimizer keys')
    for name in ('backbone', 'neck', 'bbox_head'):
        if float(keys[name].lr_mult) != 0.0:
            raise ValueError(f'{config_path} does not freeze {name}')
    if float(keys['logit_scale'].lr_mult) != 0.0:
        raise ValueError(f'{config_path} does not freeze logit_scale')
    if float(keys['cls_contrasts'].lr_mult) != float(
            cfg.replacement_protocol.shared_classifier_lr_mult):
        raise ValueError(f'{config_path} classifier learning rate is not locked')
    if expected_neck == 'TesseraPAN':
        for name in TESSERA_KEYS:
            if name not in keys:
                raise ValueError(f'{config_path} is missing Tessera key: {name}')
            if float(keys[name].lr_mult) != float(
                    cfg.replacement_protocol.tessera_new_parameter_lr_mult):
                raise ValueError(
                    f'{config_path} Tessera learning rate is not locked: {name}')
        if 'out_proj' in keys:
            raise ValueError(
                f'{config_path} uses a broad out_proj optimizer match')


def _as_plain(value):
    if isinstance(value, Mapping):
        return {key: _as_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_plain(item) for item in value]
    return value


def _validate_config(*,
                     config_path: Path,
                     expected_neck: str,
                     domain: str,
                     train_ann: Path,
                     evaluation_ann: Path,
                     class_text: Path,
                     checkpoint: Path,
                     max_iters: int,
                     metric_profile: str,
                     evaluator_type: str,
                     test_classes: int) -> Config:
    cfg = Config.fromfile(config_path, import_custom_modules=False)
    protocol = cfg.replacement_protocol
    if cfg.model.neck.type != expected_neck:
        raise ValueError(
            f'{config_path} uses {cfg.model.neck.type}, expected {expected_neck}')
    if protocol.status != 'draft_not_preregistered':
        raise ValueError(f'{config_path} is not a replacement draft config')
    if protocol.domain != domain:
        raise ValueError(f'{config_path} does not declare the {domain} domain')
    if protocol.metric_profile != metric_profile:
        raise ValueError(f'{config_path} has the wrong metric profile')
    if protocol.inherited_detector != (
            'optimizer_lr_zero_and_batch_norm_stats_frozen'):
        raise ValueError(f'{config_path} does not declare the frozen boundary')
    if int(cfg.train_cfg.max_iters) != max_iters:
        raise ValueError(
            f'{config_path} max_iters={cfg.train_cfg.max_iters}, '
            f'expected {max_iters}')
    if int(protocol.max_iters) != max_iters:
        raise ValueError(f'{config_path} protocol budget disagrees with train_cfg')
    if int(cfg.default_hooks.checkpoint.interval) != max_iters:
        raise ValueError(f'{config_path} does not checkpoint at the fixed budget')
    if _resolve_dataset_annotation(cfg.train_dataloader.dataset) != train_ann:
        raise ValueError(f'{config_path} has the wrong training annotation')
    if _resolve_dataset_annotation(cfg.test_dataloader.dataset) != evaluation_ann:
        raise ValueError(f'{config_path} has the wrong evaluation annotation')
    if Path(cfg.train_dataloader.dataset.class_text_path).resolve() != class_text:
        raise ValueError(f'{config_path} has the wrong training prompt table')
    if Path(cfg.test_dataloader.dataset.class_text_path).resolve() != class_text:
        raise ValueError(f'{config_path} has the wrong evaluation prompt table')
    if Path(cfg.test_evaluator.ann_file).resolve() != evaluation_ann:
        raise ValueError(f'{config_path} evaluator has the wrong annotation')
    if cfg.test_evaluator.type != evaluator_type:
        raise ValueError(f'{config_path} has the wrong evaluator type')
    if Path(cfg.load_from).resolve() != checkpoint:
        raise ValueError(f'{config_path} does not use the official checkpoint')
    if int(cfg.model.num_train_classes) != 80:
        raise ValueError(f'{config_path} must use the fixed 80-prompt training head')
    if int(cfg.model.num_test_classes) != test_classes:
        raise ValueError(f'{config_path} has the wrong test vocabulary size')
    if int(protocol.batch_size) != int(cfg.train_dataloader.batch_size):
        raise ValueError(f'{config_path} batch size is not protocol-locked')
    if int(protocol.batch_size) != 1 or int(protocol.warmup_iters) != 1000:
        raise ValueError(f'{config_path} changes the registered data budget')
    if float(cfg.optim_wrapper.optimizer.lr) != float(protocol.base_lr):
        raise ValueError(f'{config_path} base learning rate is not protocol-locked')
    if float(protocol.base_lr) != 1e-4:
        raise ValueError(f'{config_path} changes the registered base learning rate')
    _check_frozen_optimizer(config_path, cfg, expected_neck)
    return cfg


def _pair_signature(cfg: Config) -> dict:
    """Values that must be identical between a domain's two architecture arms."""
    protocol = cfg.replacement_protocol
    shared_optim_wrapper = {
        key: _as_plain(value)
        for key, value in cfg.optim_wrapper.items()
        if key != 'paramwise_cfg'
    }
    return {
        'checkpoint': str(Path(cfg.load_from).resolve()),
        'train_annotation': str(_resolve_dataset_annotation(
            cfg.train_dataloader.dataset)),
        'evaluation_annotation': str(_resolve_dataset_annotation(
            cfg.test_dataloader.dataset)),
        'class_text_path': str(Path(
            cfg.train_dataloader.dataset.class_text_path).resolve()),
        'test_class_text_path': str(Path(
            cfg.test_dataloader.dataset.class_text_path).resolve()),
        'batch_size': int(cfg.train_dataloader.batch_size),
        'max_iters': int(cfg.train_cfg.max_iters),
        'warmup_iters': int(protocol.warmup_iters),
        'base_lr': float(cfg.optim_wrapper.optimizer.lr),
        'weight_decay': float(cfg.optim_wrapper.optimizer.weight_decay),
        'optim_wrapper': shared_optim_wrapper,
        'shared_classifier_lr_mult': float(protocol.shared_classifier_lr_mult),
        'metric_profile': str(protocol.metric_profile),
        'randomness': _as_plain(cfg.randomness),
        'train_cfg': _as_plain(cfg.train_cfg),
        'train_dataloader': _as_plain(cfg.train_dataloader),
        'param_scheduler': _as_plain(cfg.param_scheduler),
        'train_pipeline': _as_plain(cfg.train_pipeline),
    }


def _validate_pair(*,
                   reference_config: Path,
                   candidate_config: Path,
                   domain: str,
                   train_ann: Path,
                   evaluation_ann: Path,
                   class_text: Path,
                   checkpoint: Path,
                   max_iters: int,
                   metric_profile: str,
                   evaluator_type: str,
                   test_classes: int) -> None:
    reference = _validate_config(
        config_path=reference_config,
        expected_neck='YOLOWorldPAFPN',
        domain=domain,
        train_ann=train_ann,
        evaluation_ann=evaluation_ann,
        class_text=class_text,
        checkpoint=checkpoint,
        max_iters=max_iters,
        metric_profile=metric_profile,
        evaluator_type=evaluator_type,
        test_classes=test_classes)
    candidate = _validate_config(
        config_path=candidate_config,
        expected_neck='TesseraPAN',
        domain=domain,
        train_ann=train_ann,
        evaluation_ann=evaluation_ann,
        class_text=class_text,
        checkpoint=checkpoint,
        max_iters=max_iters,
        metric_profile=metric_profile,
        evaluator_type=evaluator_type,
        test_classes=test_classes)
    if _pair_signature(reference) != _pair_signature(candidate):
        raise ValueError(
            f'{domain} RepVL and Tessera configs disagree outside the neck')


def _validate_lvis_splits(train_ann: Path,
                          minival_ann: Path,
                          class_text: Path) -> dict:
    train = _load_json(train_ann)
    minival = _load_json(minival_ann)
    prompts = _load_json(class_text)
    train_images = train.get('images', [])
    audit_images = minival.get('images', [])
    if not train_images or not audit_images:
        raise ValueError('LVIS train/minival annotations must contain images')
    train_ids = {item['id'] for item in train_images}
    audit_ids = {item['id'] for item in audit_images}
    train_names = {_lvis_image_name(item) for item in train_images}
    audit_names = {_lvis_image_name(item) for item in audit_images}
    if train_ids & audit_ids or train_names & audit_names:
        raise ValueError('LVIS train and minival images are not disjoint')
    train_categories = {item['id'] for item in train.get('categories', [])}
    audit_categories = {item['id'] for item in minival.get('categories', [])}
    _validate_prompt_table(prompts, 1203, 'LVIS')
    if train_categories != set(range(1, 1204)):
        raise ValueError('LVIS category IDs must be contiguous from 1 to 1203')
    if len(train_categories) != 1203 or train_categories != audit_categories:
        raise ValueError('LVIS train/minival category sets are not aligned')
    return {
        'train_images': len(train_images),
        'train_annotations': len(train.get('annotations', [])),
        'minival_images': len(audit_images),
        'minival_annotations': len(minival.get('annotations', [])),
        'category_count': len(train_categories),
        'image_id_overlap': len(train_ids & audit_ids),
        'file_name_overlap': len(train_names & audit_names),
    }


def _lvis_image_name(image: Mapping[str, object]) -> str:
    raw_name = image.get('file_name') or image.get('coco_url')
    if not isinstance(raw_name, str) or not raw_name:
        raise ValueError('LVIS image lacks both file_name and coco_url')
    name = PurePosixPath(urlparse(raw_name).path).name
    if not name:
        raise ValueError(f'LVIS image has an invalid path: {raw_name!r}')
    return name


def _validate_prompt_table(prompts: object, category_count: int,
                           label: str) -> None:
    if not isinstance(prompts, list) or len(prompts) != category_count:
        raise ValueError(
            f'{label} class text must contain all {category_count} categories')
    malformed = [
        index for index, aliases in enumerate(prompts, start=1)
        if not isinstance(aliases, list) or not aliases
        or any(not isinstance(alias, str) or not alias.strip()
               for alias in aliases)
    ]
    if malformed:
        raise ValueError(
            f'{label} class text has malformed categories: {malformed[:5]}')


def _validate_objects365_reservation(data_manifest_path: Path,
                                     data_manifest: Mapping[str, object],
                                     development_ann: Path,
                                     audit_ann: Path) -> dict:
    if data_manifest.get('schema_version') != 1 \
            or data_manifest.get('checks') != OBJECTS365_RESERVATION_CHECKS:
        raise ValueError('Objects365 reservation manifest checks are invalid')

    source = Path(data_manifest['source_annotation']).resolve()
    prompt = Path(data_manifest['prompt_path']).resolve()
    prior_manifest_path = Path(
        data_manifest['prior_protocol_manifest']).resolve()
    expected_files = {
        source: data_manifest['source_annotation_sha256'],
        prompt: data_manifest['prompt_sha256'],
        prior_manifest_path: data_manifest['prior_protocol_manifest_sha256'],
        development_ann: data_manifest['development2']['sha256'],
        audit_ann: data_manifest['audit3']['sha256'],
    }
    for path, expected_hash in expected_files.items():
        if not path.is_file() or _sha256(path) != expected_hash:
            raise ValueError(f'Objects365 reservation file changed: {path}')
    if prompt != DEFAULT_OBJECTS365_CLASS_TEXT.resolve():
        raise ValueError('Objects365 reservation uses the wrong prompt table')

    prompts = _load_json(prompt)
    _validate_prompt_table(prompts, 365, 'Objects365')
    development = _load_json(development_ann)
    audit = _load_json(audit_ann)
    image_root = Path(data_manifest['image_root']).resolve()
    if image_root == DEFAULT_OBJECTS365_TRAIN_ANN.parent.resolve():
        raise ValueError('Objects365 audit and adaptation roots are not disjoint')

    split_sets = {}
    for name, annotation, record in (
            ('development2', development, data_manifest['development2']),
            ('audit3', audit, data_manifest['audit3'])):
        images = annotation.get('images', [])
        annotations = annotation.get('annotations', [])
        if len(images) != int(record['images']) \
                or len(annotations) != int(record['annotations']):
            raise ValueError(f'Objects365 {name} counts changed')
        categories = sorted(
            annotation.get('categories', []), key=lambda item: item['id'])
        if [item['id'] for item in categories] != list(range(1, 366)):
            raise ValueError(f'Objects365 {name} category IDs are invalid')
        if [item['name'] for item in categories] != [item[0] for item in prompts]:
            raise ValueError(f'Objects365 {name} prompts are misaligned')
        ids = {int(item['id']) for item in images}
        names = {str(item['file_name']) for item in images}
        if len(ids) != len(images) or len(names) != len(images):
            raise ValueError(f'Objects365 {name} contains duplicate images')
        image_ids = {int(item['image_id']) for item in annotations}
        category_ids = {int(item['category_id']) for item in annotations}
        if not image_ids <= ids or not category_ids <= set(range(1, 366)):
            raise ValueError(f'Objects365 {name} annotations are invalid')
        for file_name in names:
            image_path = (image_root / file_name).resolve()
            try:
                image_path.relative_to(image_root)
            except ValueError as error:
                raise ValueError(
                    f'Objects365 {name} image escapes its root') from error
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
        split_sets[name] = (ids, names)

    development_ids, development_names = split_sets['development2']
    audit_ids, audit_names = split_sets['audit3']
    if development_ids & audit_ids or development_names & audit_names:
        raise ValueError('Objects365 development2 and audit3 overlap')

    prior_manifest = _load_json(prior_manifest_path)
    prior_paths = {}
    prior_ids = set()
    prior_names = set()
    for name in ('train', 'heldout', 'audit', 'audit2'):
        record = data_manifest.get('prior_splits', {}).get(name, {})
        path = _resolve_annotation(record.get('annotation_file', ''),
                                   data_manifest_path)
        if not path.is_file() or _sha256(path) != record.get('sha256'):
            raise ValueError(f'Objects365 prior split changed: {name}')
        prior_record = prior_manifest.get(name, {})
        prior_path = _resolve_annotation(
            prior_record.get('annotation_file', ''), prior_manifest_path)
        if path != prior_path:
            raise ValueError(f'Objects365 prior split path changed: {name}')
        annotation = _load_json(path)
        ids = {int(item['id']) for item in annotation.get('images', [])}
        names = {str(item['file_name'])
                 for item in annotation.get('images', [])}
        if len(ids) != int(record.get('images', -1)):
            raise ValueError(f'Objects365 prior split count changed: {name}')
        if ids & prior_ids or names & prior_names:
            raise ValueError(f'Objects365 prior splits overlap: {name}')
        prior_ids.update(ids)
        prior_names.update(names)
        prior_paths[name] = path
    if (development_ids | audit_ids) & prior_ids \
            or (development_names | audit_names) & prior_names:
        raise ValueError('Objects365 replacement split reuses a prior image')
    return {
        'source_annotation': source,
        'prior_protocol_manifest': prior_manifest_path,
        'prior_splits': prior_paths,
    }


def _expected_checkpoints(output_root: Path, seeds: Iterable[str],
                          max_iters: int, domain: str) -> Dict[str, dict]:
    return {
        str(seed): {
            'repvl': str((output_root / domain / f'seed_{seed}' / 'repvl_pan' /
                          f'iter_{max_iters}.pth').resolve()),
            'tessera': str((output_root / domain / f'seed_{seed}' /
                            'tessera_pan' / f'iter_{max_iters}.pth').resolve()),
        }
        for seed in seeds
    }


def _expected_evaluations(output_root: Path, seeds: Iterable[str],
                          domain: str) -> Dict[str, object]:
    audit_name = 'audit3' if domain == 'objects365' else 'minival'
    return {
        'initial': str((
            output_root / domain / f'eval_{audit_name}_initial_repvl'
        ).resolve()),
        'seeds': {
            str(seed): {
                'repvl': str((
                    output_root / domain /
                    f'eval_{audit_name}_seed_{seed}_repvl').resolve()),
                'tessera': str((
                    output_root / domain /
                    f'eval_{audit_name}_seed_{seed}_tessera').resolve()),
            }
            for seed in seeds
        },
    }


def _expected_training_audits(output_root: Path, seeds: Iterable[str],
                              domain: str) -> Dict[str, dict]:
    return {
        str(seed): {
            'checkpoint_audit': str((
                output_root / domain / f'seed_{seed}' /
                'checkpoint_audit.json').resolve()),
            'repvl_batch_norm': str((
                output_root / domain / f'seed_{seed}' / 'repvl_pan' /
                'batch_norm_freeze.json').resolve()),
            'tessera_batch_norm': str((
                output_root / domain / f'seed_{seed}' / 'tessera_pan' /
                'batch_norm_freeze.json').resolve()),
            'tessera_trainability': str((
                output_root / domain / f'seed_{seed}' / 'tessera_pan' /
                'tessera_trainability.json').resolve()),
        }
        for seed in seeds
    }


def build_manifest(*,
                   data_manifest_path: Path,
                   objects365_repvl_config: Path,
                   objects365_tessera_config: Path,
                   lvis_repvl_config: Path,
                   lvis_tessera_config: Path,
                   lvis_train_ann: Path,
                   lvis_minival_ann: Path,
                   lvis_class_text: Path,
                   checkpoint: Path,
                   diagnostic_report: Path,
                   output_root: Path,
                   seeds: Iterable[str],
                   max_iters: int) -> dict:
    if max_iters <= 0:
        raise ValueError('max_iters must be positive')
    seeds = _normalise_seeds(seeds)
    data_manifest_path = data_manifest_path.resolve()
    data_manifest = _load_json(data_manifest_path)
    if data_manifest.get('status') != 'development2_available_audit3_reserved':
        raise ValueError('replacement data manifest does not reserve audit3')
    development2_ann = _resolve_annotation(
        data_manifest['development2']['annotation_file'], data_manifest_path)
    audit3_ann = _resolve_annotation(
        data_manifest['audit3']['annotation_file'], data_manifest_path)
    objects365_reservation = _validate_objects365_reservation(
        data_manifest_path, data_manifest, development2_ann, audit3_ann)
    checkpoint = checkpoint.resolve()
    diagnostic_report = diagnostic_report.resolve()
    objects365_repvl_config = objects365_repvl_config.resolve()
    objects365_tessera_config = objects365_tessera_config.resolve()
    lvis_repvl_config = lvis_repvl_config.resolve()
    lvis_tessera_config = lvis_tessera_config.resolve()
    lvis_train_ann = lvis_train_ann.resolve()
    lvis_minival_ann = lvis_minival_ann.resolve()
    lvis_class_text = lvis_class_text.resolve()
    output_root = output_root.resolve()
    _validate_prompt_table(
        _load_json(DEFAULT_OBJECTS365_CLASS_TEXT), 365, 'Objects365')

    _validate_pair(
        reference_config=objects365_repvl_config,
        candidate_config=objects365_tessera_config,
        domain='objects365',
        train_ann=DEFAULT_OBJECTS365_TRAIN_ANN,
        evaluation_ann=development2_ann,
        class_text=DEFAULT_OBJECTS365_CLASS_TEXT.resolve(),
        checkpoint=checkpoint,
        max_iters=max_iters,
        metric_profile='coco',
        evaluator_type='mmdet.CocoMetric',
        test_classes=365)
    _validate_pair(
        reference_config=lvis_repvl_config,
        candidate_config=lvis_tessera_config,
        domain='lvis',
        train_ann=lvis_train_ann,
        evaluation_ann=lvis_minival_ann,
        class_text=lvis_class_text,
        checkpoint=checkpoint,
        max_iters=max_iters,
        metric_profile='lvis',
        evaluator_type='mmdet.LVISMetric',
        test_classes=1203)
    _validate_diagnostic_report(
        diagnostic_report, development2_ann, checkpoint)
    lvis_split = _validate_lvis_splits(
        lvis_train_ann, lvis_minival_ann, lvis_class_text)

    files = {
        'objects365_data_manifest': _record(data_manifest_path),
        'objects365_source_annotation': _record(
            objects365_reservation['source_annotation']),
        'objects365_prior_protocol_manifest': _record(
            objects365_reservation['prior_protocol_manifest']),
        'objects365_train_annotation': _record(DEFAULT_OBJECTS365_TRAIN_ANN),
        'objects365_class_text': _record(DEFAULT_OBJECTS365_CLASS_TEXT),
        'objects365_development2_annotation': _record(development2_ann),
        'objects365_audit3_annotation': _record(audit3_ann),
        'lvis_train_annotation': _record(lvis_train_ann),
        'lvis_minival_annotation': _record(lvis_minival_ann),
        'lvis_class_text': _record(lvis_class_text),
        'official_checkpoint': _record(checkpoint),
        'development2_diagnostic_report': _record(diagnostic_report),
        'diagnostic_repvl_config': _record(DIAGNOSTIC_REPVL_CONFIG),
        'diagnostic_tessera_config': _record(DIAGNOSTIC_TESSERA_CONFIG),
        'objects365_replacement_common_config': _record(
            REPO_ROOT / 'configs/tessera_pan/'
            '_obj365_replacement_frozen_common.py'),
        'lvis_replacement_common_config': _record(
            REPO_ROOT / 'configs/tessera_pan/'
            '_lvis_replacement_frozen_common.py'),
        'full_probe_base_config': _record(
            REPO_ROOT / 'configs/tessera_pan/_obj365_full_probe_common.py'),
        'objects365_repvl_config': _record(objects365_repvl_config),
        'objects365_tessera_config': _record(objects365_tessera_config),
        'lvis_repvl_config': _record(lvis_repvl_config),
        'lvis_tessera_config': _record(lvis_tessera_config),
        'tessera_neck': _record(REPO_ROOT / 'maeovd/models/necks/tessera_pan.py'),
        'freeze_batch_norm_hook': _record(
            REPO_ROOT / 'maeovd/engine_hooks/freeze_batch_norm.py'),
        'tessera_trainability_hook': _record(
            REPO_ROOT / 'maeovd/engine_hooks/tessera_trainability.py'),
        'replacement_protocol_validator': _record(
            REPO_ROOT / 'tools/validate_tessera_replacement_protocol.py'),
        'diagnostic_audit_tool': _record(
            REPO_ROOT / 'tools/audit_tessera_replacement_diagnostics.py'),
        'train_entrypoint': _record(REPO_ROOT / 'tools/train.py'),
        'test_entrypoint': _record(REPO_ROOT / 'tools/test.py'),
        'metric_audit_tool': _record(
            REPO_ROOT / 'tools/audit_tessera_smoke_metrics.py'),
        'checkpoint_audit_tool': _record(
            REPO_ROOT / 'tools/audit_tessera_checkpoints.py'),
        'forward_benchmark_tool': _record(
            REPO_ROOT / 'tools/benchmark_tessera_pan_forward.py'),
        'final_evidence_audit_tool': _record(
            REPO_ROOT / 'tools/audit_tessera_replacement_final.py'),
        'final_protocol_launcher': _record(
            REPO_ROOT / 'tools/run_tessera_replacement_final.sh'),
    }
    for split, path in objects365_reservation['prior_splits'].items():
        files[f'objects365_prior_{split}_annotation'] = _record(path)
    expected_checkpoints = {
        'objects365': _expected_checkpoints(
            output_root, seeds, max_iters, 'objects365'),
        'lvis': _expected_checkpoints(output_root, seeds, max_iters, 'lvis'),
    }
    resolved_configs = {
        'objects365_repvl_config': _resolved_config_record(
            objects365_repvl_config),
        'objects365_tessera_config': _resolved_config_record(
            objects365_tessera_config),
        'lvis_repvl_config': _resolved_config_record(lvis_repvl_config),
        'lvis_tessera_config': _resolved_config_record(lvis_tessera_config),
    }
    return {
        'schema_version': 2,
        'status': 'registered_before_final_training',
        'protocol': {
            'scope': (
                'frozen_detector_fixed_budget_multi_seed_objects365_lvis_'
                'replacement'),
            'seeds': seeds,
            'max_iters_per_arm': max_iters,
            'arms': ['repvl', 'tessera'],
            'batch_size_per_gpu': 1,
            'base_lr': 1e-4,
            'warmup_iters': 1000,
            'metric_audit': {
                'reported_precision_tolerance': 0.0,
                'minimum_seed_count': 3,
                'bootstrap_samples': 10000,
                'bootstrap_confidence': 0.95,
                'bootstrap_seed': 20260814,
            },
            'forward_benchmark': {
                'batch_size': 1,
                'warmup_images_per_arm': 20,
                'measured_images_per_arm': 200,
            },
            'domains': {
                'objects365': {
                    'metric_profile': 'coco',
                    'metric_order': ['AP', 'AP50', 'AP75', 'APs', 'APm', 'APl'],
                    'acceptance_rule': (
                        'every Tessera seed, the paired mean, and paired '
                        'bootstrap lower bounds must be no lower than both '
                        'same-seed RepVL and official initial on all six '
                        'COCO bbox metrics'),
                },
                'lvis': {
                    'metric_profile': 'lvis',
                    'metric_order': [
                        'AP', 'AP50', 'AP75', 'APs', 'APm', 'APl',
                        'APr', 'APc', 'APf'],
                    'acceptance_rule': (
                        'every Tessera seed, the paired mean, and paired '
                        'bootstrap lower bounds must be no lower than both '
                        'same-seed RepVL and official initial on all nine '
                        'LVIS bbox metrics'),
                },
            },
            'forward_only_efficiency_policy': (
                'paired warmup and measured forward passes for both domains; '
                'Objects365 uses reusable development2 and LVIS uses train '
                'annotations, so neither final evaluation split is loaded '
                'before the final audit lock'),
            'final_audit_policy': (
                'all registered checkpoints and both forward benchmarks must '
                'exist before the single final-audits lock; every registered '
                'arm is then evaluated once on its domain audit split'),
        },
        'files': files,
        'resolved_configs': resolved_configs,
        'audits': {
            'objects365_audit3': {
                'annotation_file': str(audit3_ann),
                'sha256': files['objects365_audit3_annotation']['sha256'],
                'images': data_manifest['audit3']['images'],
                'annotations': data_manifest['audit3']['annotations'],
                'status': 'reserved_unconsumed',
                'evaluation_precondition': 'all_registered_checkpoints_exist',
                'max_evaluations_per_arm': 1,
            },
            'lvis_minival': {
                'annotation_file': str(lvis_minival_ann),
                'sha256': files['lvis_minival_annotation']['sha256'],
                'images': lvis_split['minival_images'],
                'annotations': lvis_split['minival_annotations'],
                'status': 'registered_for_one_final_protocol_evaluation',
                'evaluation_precondition': 'all_registered_checkpoints_exist',
                'max_evaluations_per_arm': 1,
                'train_image_id_overlap': lvis_split['image_id_overlap'],
                'train_file_name_overlap': lvis_split['file_name_overlap'],
            },
        },
        'expected_checkpoints': expected_checkpoints,
        'expected_evaluations': {
            'objects365': _expected_evaluations(
                output_root, seeds, 'objects365'),
            'lvis': _expected_evaluations(output_root, seeds, 'lvis'),
        },
        'expected_training_audits': {
            'objects365': _expected_training_audits(
                output_root, seeds, 'objects365'),
            'lvis': _expected_training_audits(output_root, seeds, 'lvis'),
        },
        'expected_forward_benchmarks': {
            'objects365': str((
                output_root / 'forward_benchmark_objects365_development2.json'
            ).resolve()),
            'lvis': str((
                output_root / 'forward_benchmark_lvis_train.json').resolve()),
        },
        'expected_metric_reports': {
            'objects365': str((
                output_root / 'metric_objects365_audit3_final.json').resolve()),
            'lvis': str((
                output_root / 'metric_lvis_minival_final.json').resolve()),
        },
        'expected_final_evidence_report': str((
            output_root / 'final_replacement_evidence.json').resolve()),
        'final_audits_lock': str((
            output_root / 'final_audits_consumed.lock').resolve()),
    }


def _write_new_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o664)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as output_file:
        json.dump(payload, output_file, indent=2)
        output_file.write('\n')


def _iter_checkpoints(manifest: Mapping[str, object]) -> Iterable[str]:
    expected = manifest.get('expected_checkpoints', {})
    for domain in ('objects365', 'lvis'):
        seed_runs = expected.get(domain)
        if not isinstance(seed_runs, Mapping):
            raise ValueError(f'manifest has no expected {domain} checkpoints')
        for arms in seed_runs.values():
            if set(arms) != {'repvl', 'tessera'}:
                raise ValueError(f'manifest has malformed {domain} checkpoint arms')
            yield from arms.values()


def _validate_manifest_file_records(manifest: Mapping[str, object]) -> None:
    files = manifest.get('files')
    if not isinstance(files, Mapping):
        raise ValueError('manifest has no registered file records')
    missing = sorted(REQUIRED_FILE_LABELS - set(files))
    if missing:
        raise ValueError(
            f'manifest lacks required file records: {missing}')
    for label, record in files.items():
        if not isinstance(record, Mapping) \
                or set(record) != {'path', 'sha256', 'bytes'}:
            raise ValueError(f'manifest has malformed file record: {label}')


def verify_manifest(path: Path, require_checkpoints: bool = False) -> dict:
    path = path.resolve()
    manifest = _load_json(path)
    if manifest.get('schema_version') != 2:
        raise ValueError('manifest does not use the Objects365/LVIS schema')
    if manifest.get('status') != 'registered_before_final_training':
        raise ValueError('manifest is not a final-training preregistration')
    _validate_manifest_file_records(manifest)
    for label, record in manifest['files'].items():
        current = _record(Path(record['path']))
        if current != record:
            raise ValueError(f'pre-registered file changed: {label}')
    resolved_configs = manifest.get('resolved_configs', {})
    expected_config_labels = {
        'objects365_repvl_config',
        'objects365_tessera_config',
        'lvis_repvl_config',
        'lvis_tessera_config',
    }
    if set(resolved_configs) != expected_config_labels:
        raise ValueError('manifest has malformed resolved-config records')
    for label, record in resolved_configs.items():
        current = _resolved_config_record(Path(record['path']))
        if current != record:
            raise ValueError(f'pre-registered resolved config changed: {label}')
    if require_checkpoints:
        missing = [
            checkpoint for checkpoint in _iter_checkpoints(manifest)
            if not Path(checkpoint).is_file()]
        if missing:
            preview = ', '.join(missing[:3])
            raise FileNotFoundError(
                f'missing {len(missing)} final checkpoints: {preview}')
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output', type=Path,
        default=DEFAULT_OUTPUT_ROOT / 'protocol_manifest.json')
    parser.add_argument('--data-manifest', type=Path, default=DEFAULT_DATA_MANIFEST)
    parser.add_argument(
        '--repvl-config', '--objects365-repvl-config',
        dest='objects365_repvl_config', type=Path,
        default=DEFAULT_OBJ365_REPVL_CONFIG)
    parser.add_argument(
        '--tessera-config', '--objects365-tessera-config',
        dest='objects365_tessera_config', type=Path,
        default=DEFAULT_OBJ365_TESSERA_CONFIG)
    parser.add_argument(
        '--lvis-repvl-config', type=Path, default=DEFAULT_LVIS_REPVL_CONFIG)
    parser.add_argument(
        '--lvis-tessera-config', type=Path,
        default=DEFAULT_LVIS_TESSERA_CONFIG)
    parser.add_argument('--lvis-train-ann', type=Path, default=DEFAULT_LVIS_TRAIN_ANN)
    parser.add_argument(
        '--lvis-minival-ann', type=Path, default=DEFAULT_LVIS_MINIVAL_ANN)
    parser.add_argument(
        '--lvis-class-text', type=Path, default=DEFAULT_LVIS_CLASS_TEXT)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        '--diagnostic-report', type=Path, default=DEFAULT_DIAGNOSTIC_REPORT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--seeds', nargs='+', default=['3407', '3408', '3409'])
    parser.add_argument('--max-iters', type=int, default=10000)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--require-checkpoints', action='store_true')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.require_checkpoints and not args.verify:
        raise SystemExit('--require-checkpoints requires --verify')
    if args.verify:
        manifest = verify_manifest(
            args.output, require_checkpoints=args.require_checkpoints)
        print(json.dumps({
            'status': manifest['status'],
            'seeds': manifest['protocol']['seeds'],
            'domains': sorted(manifest['protocol']['domains']),
            'checkpoints_verified': args.require_checkpoints,
            'manifest': str(args.output.resolve()),
        }, indent=2))
        return

    if args.output.exists():
        raise FileExistsError(
            f'refusing to overwrite preregistration manifest: {args.output}')
    manifest = build_manifest(
        data_manifest_path=args.data_manifest,
        objects365_repvl_config=args.objects365_repvl_config,
        objects365_tessera_config=args.objects365_tessera_config,
        lvis_repvl_config=args.lvis_repvl_config,
        lvis_tessera_config=args.lvis_tessera_config,
        lvis_train_ann=args.lvis_train_ann,
        lvis_minival_ann=args.lvis_minival_ann,
        lvis_class_text=args.lvis_class_text,
        checkpoint=args.checkpoint,
        diagnostic_report=args.diagnostic_report,
        output_root=args.output_root,
        seeds=args.seeds,
        max_iters=args.max_iters)
    _write_new_json(args.output, manifest)
    print(json.dumps({
        'status': manifest['status'],
        'seeds': manifest['protocol']['seeds'],
        'audits': manifest['audits'],
        'manifest': str(args.output.resolve()),
    }, indent=2))


if __name__ == '__main__':
    main()
