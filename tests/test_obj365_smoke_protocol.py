import json
import hashlib
from pathlib import Path

from mmengine.config import Config
from mmdet.datasets import Objects365V1Dataset


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / 'configs/tessera_pan/repvl_pan_obj365_smoke.py'
AUDIT_CONFIG_PATHS = (
    REPO_ROOT / 'configs/tessera_pan/repvl_pan_obj365_audit.py',
    REPO_ROOT / 'configs/tessera_pan/tessera_pan_obj365_audit.py',
)
FULL_PROBE_CONFIG_PATHS = (
    REPO_ROOT / 'configs/tessera_pan/repvl_pan_obj365_full_probe_4k.py',
    REPO_ROOT / 'configs/tessera_pan/tessera_pan_obj365_full_probe_4k.py',
)
MANIFEST_PATH = (REPO_ROOT
                 / 'data/tessera_pan_smoke_v1val/protocol_manifest.json')
PREREGISTRATION_PATH = (REPO_ROOT / 'data/tessera_pan_smoke_v1val/'
                        'full_probe_4k_preregistration.json')


def _load_config():
    # This test inspects static dataset values only. Avoid importing the full
    # YOLO-World model stack so it also runs without a caller-supplied
    # PYTHONPATH for the vendored mmyolo package.
    return Config.fromfile(CONFIG_PATH, import_custom_modules=False)


def _load_json(path):
    with open(path, encoding='utf-8') as json_file:
        return json.load(json_file)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _build_inner_dataset(dataset_cfg):
    return Objects365V1Dataset(
        ann_file=dataset_cfg['ann_file'],
        data_root=dataset_cfg['data_root'],
        data_prefix=dataset_cfg['data_prefix'],
        metainfo=dataset_cfg['metainfo'],
        filter_cfg=dataset_cfg.get('filter_cfg'),
        test_mode=dataset_cfg.get('test_mode', False),
        pipeline=[])


def _manifest_counts(dataloader_key):
    manifest = _load_json(MANIFEST_PATH)
    split = 'train' if dataloader_key == 'train_dataloader' else 'heldout'
    return manifest[split]['images'], manifest[split]['annotations']


def _assert_dataset(dataloader_key):
    cfg = _load_config()
    dataset_cfg = cfg[dataloader_key]['dataset']['dataset']
    annotation_path = Path(dataset_cfg['ann_file'])
    expected_images, expected_annotations = _manifest_counts(dataloader_key)
    assert annotation_path.exists()

    dataset = _build_inner_dataset(dataset_cfg)
    labels = [
        instance['bbox_label']
        for index in range(len(dataset))
        for data_info in [dataset.get_data_info(index)]
        for instance in data_info['instances']
    ]

    assert len(dataset) == expected_images
    assert dataset.cat_ids == list(range(1, 366))
    assert len(labels) == expected_annotations
    assert min(labels) == 0
    assert max(labels) <= 364


def test_smoke_train_dataset_keeps_all_365_category_ids():
    _assert_dataset('train_dataloader')


def test_smoke_heldout_dataset_keeps_all_365_category_ids():
    _assert_dataset('test_dataloader')


def test_smoke_prompts_match_annotation_category_order():
    cfg = _load_config()
    prompt_path = Path(cfg.class_text_path)
    annotation_path = Path(cfg.heldout_ann)
    assert prompt_path.exists()
    assert annotation_path.exists()

    prompts = _load_json(prompt_path)
    annotation = _load_json(annotation_path)
    categories = sorted(annotation['categories'], key=lambda item: item['id'])

    assert [item['id'] for item in categories] == list(range(1, 366))
    assert [item['name'] for item in categories] == [item[0] for item in prompts]
    assert tuple(item[0] for item in prompts) == cfg.obj365_classes


def test_smoke_manifest_records_disjoint_label_aligned_splits():
    cfg = _load_config()
    manifest = _load_json(MANIFEST_PATH)
    train = _load_json(
        cfg.train_dataloader['dataset']['dataset']['ann_file'])
    heldout = _load_json(cfg.heldout_ann)
    audit = _load_json(manifest['audit']['annotation_file'])

    assert manifest['checks'] == {
        'all_source_images_exist': True,
        'all_images_are_objects365_v1': True,
        'category_ids_are_1_to_365': True,
        'category_names_match_prompts': True,
        'train_heldout_image_overlap': 0,
        'train_audit_image_overlap': 0,
        'heldout_audit_image_overlap': 0,
        'train_audit2_image_overlap': 0,
        'heldout_audit2_image_overlap': 0,
        'audit_audit2_image_overlap': 0,
        'all_subset_annotations_model_valid': True,
    }
    assert len(train['images']) == manifest['train']['images'] == 100
    assert len(heldout['images']) == manifest['heldout']['images'] == 606
    assert len(audit['images']) == manifest['audit']['images'] == 606
    audit2 = _load_json(manifest['audit2']['annotation_file'])
    assert len(audit2['images']) == manifest['audit2']['images'] == 606
    assert manifest['train']['dropped_invalid_annotations'] == 0
    assert manifest['heldout']['dropped_invalid_annotations'] == 0
    assert manifest['audit']['dropped_invalid_annotations'] == 1
    assert manifest['audit2']['dropped_invalid_annotations'] == 0

    splits = (train, heldout, audit, audit2)
    for index, left in enumerate(splits):
        for right in splits[index + 1:]:
            assert not ({item['id'] for item in left['images']}
                        & {item['id'] for item in right['images']})
            assert not ({item['file_name'] for item in left['images']}
                        & {item['file_name'] for item in right['images']})


def test_smoke_audit_dataset_keeps_v1_label_alignment():
    cfg = _load_config()
    manifest = _load_json(MANIFEST_PATH)
    dataset_cfg = cfg.test_dataloader['dataset']['dataset'].copy()
    dataset_cfg['ann_file'] = manifest['audit']['annotation_file']
    dataset = _build_inner_dataset(dataset_cfg)
    labels = [
        instance['bbox_label']
        for index in range(len(dataset))
        for data_info in [dataset.get_data_info(index)]
        for instance in data_info['instances']
    ]

    assert len(dataset) == manifest['audit']['images'] == 606
    assert len(labels) == manifest['audit']['annotations']
    assert dataset.cat_ids == list(range(1, 366))
    assert min(labels) == 0
    assert max(labels) <= 364


def test_smoke_audit2_dataset_keeps_v1_label_alignment():
    cfg = _load_config()
    manifest = _load_json(MANIFEST_PATH)
    dataset_cfg = cfg.test_dataloader['dataset']['dataset'].copy()
    dataset_cfg['ann_file'] = manifest['audit2']['annotation_file']
    dataset = _build_inner_dataset(dataset_cfg)
    labels = [
        instance['bbox_label']
        for index in range(len(dataset))
        for data_info in [dataset.get_data_info(index)]
        for instance in data_info['instances']
    ]

    assert len(dataset) == manifest['audit2']['images'] == 606
    assert len(labels) == manifest['audit2']['annotations']
    assert dataset.cat_ids == list(range(1, 366))
    assert min(labels) == 0
    assert max(labels) <= 364


def test_audit_configs_share_only_the_untouched_audit_split():
    manifest = _load_json(MANIFEST_PATH)
    audit_path = Path(manifest['audit']['annotation_file'])

    for config_path in AUDIT_CONFIG_PATHS:
        cfg = Config.fromfile(config_path, import_custom_modules=False)
        assert Path(cfg.heldout_ann) == audit_path
        assert Path(cfg.test_dataloader.dataset.dataset.ann_file) == audit_path
        assert Path(cfg.test_evaluator.ann_file) == audit_path


def test_full_probe_configs_share_only_the_reserved_audit2_split():
    manifest = _load_json(MANIFEST_PATH)
    audit2_path = Path(manifest['audit2']['annotation_file'])

    configs = [
        Config.fromfile(path, import_custom_modules=False)
        for path in FULL_PROBE_CONFIG_PATHS
    ]
    for cfg in configs:
        assert Path(cfg.audit2_ann) == audit2_path
        assert Path(cfg.test_dataloader.dataset.dataset.ann_file) == audit2_path
        assert Path(cfg.test_evaluator.ann_file) == audit2_path
        assert cfg.train_cfg.type == 'IterBasedTrainLoop'
        assert cfg.train_cfg.max_iters == 4000
        assert cfg.train_dataloader.batch_size == 1
        assert cfg.randomness.seed == 3407
        assert cfg.load_from == configs[0].load_from
        assert cfg.optim_wrapper.optimizer.lr == 6.25e-5

    reference, candidate = configs
    assert reference.model.neck.type == 'YOLOWorldPAFPN'
    assert candidate.model.neck.type == 'TesseraPAN'
    assert candidate.model.neck.vlg_residual_mode == 'attention_gated'
    assert candidate.model.neck.vlg_residual_gain == 0.1
    assert reference.probe_protocol == candidate.probe_protocol
    assert candidate.probe_protocol.tessera_new_parameter_lr_mult == 0.01


def test_full_probe_preregistration_locks_configs_and_audit2_before_run():
    preregistration = _load_json(PREREGISTRATION_PATH)
    manifest = _load_json(MANIFEST_PATH)

    assert preregistration['status'] == 'registered_before_formal_training'
    assert preregistration['protocol']['max_iters_per_arm'] == 4000
    assert preregistration['protocol']['batch_size_per_gpu'] == 1
    assert preregistration['protocol']['seed'] == 3407
    assert preregistration['protocol']['base_lr'] == 6.25e-5
    assert preregistration['protocol']['tessera_new_parameter_lr_mult'] == 0.01
    assert preregistration['audit2'] == {
        'annotation_file': 'data/tessera_pan_smoke_v1val/audit2_annotations.json',
        'images': 606,
        'model_valid_instances': 10043,
        'status': 'reserved_unconsumed',
        'max_evaluations_per_arm': 1,
        'evaluation_precondition': 'both_iter_4000_checkpoints_exist',
    }
    assert manifest['audit2']['annotations'] == 10043

    expected_hashes = {
        'common_config': REPO_ROOT / 'configs/tessera_pan/'
        '_obj365_full_probe_common.py',
        'reference_config': FULL_PROBE_CONFIG_PATHS[0],
        'candidate_config': FULL_PROBE_CONFIG_PATHS[1],
        'audit2_annotation': REPO_ROOT / preregistration['audit2']['annotation_file'],
        'split_manifest': MANIFEST_PATH,
    }
    for key, path in expected_hashes.items():
        assert _sha256(path) == preregistration['sha256'][key]


def test_smoke_resolution_matches_official_1280_checkpoint():
    cfg = _load_config()
    assert tuple(cfg.img_scale) == (1280, 1280)
    for pipeline in (cfg.train_pipeline, cfg.test_pipeline):
        resize_scales = [
            tuple(transform['scale'])
            for transform in pipeline
            if transform['type'] in ('YOLOv5KeepRatioResize', 'LetterResize')
        ]
        assert resize_scales == [(1280, 1280), (1280, 1280)]
