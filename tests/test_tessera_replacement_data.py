import json
from pathlib import Path

from mmdet.datasets import Objects365V1Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / 'data/tessera_pan_replacement_v1val'
MANIFEST_PATH = DATA_DIR / 'protocol_manifest.json'
AUDIT3_CONSUMED_PATH = DATA_DIR / 'audit3_consumed.json'
PRIOR_MANIFEST_PATH = (REPO_ROOT / 'data/tessera_pan_smoke_v1val/'
                       'protocol_manifest.json')
PROMPT_PATH = (REPO_ROOT.parent / 'YOLO-World/data/texts/'
               'obj365v1_class_texts.json')


def _load_json(path: Path):
    with path.open(encoding='utf-8') as input_file:
        return json.load(input_file)


def _annotation_path(raw_path: str, manifest_path: Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else manifest_path.parent / path


def _dataset(annotation_path: Path, annotation: dict):
    prompts = _load_json(PROMPT_PATH)
    return Objects365V1Dataset(
        ann_file=str(annotation_path),
        data_root='/mnt/sdd/DuskDataSet/Train_dataset/Objects365/val',
        data_prefix=dict(img=''),
        metainfo=dict(classes=tuple(item[0] for item in prompts)),
        test_mode=True,
        pipeline=[])


def test_replacement_splits_are_reserved_and_disjoint_from_prior_protocol():
    manifest = _load_json(MANIFEST_PATH)
    prior_manifest = _load_json(PRIOR_MANIFEST_PATH)
    assert manifest['status'] == 'development2_available_audit3_reserved'
    assert manifest['checks'] == {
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

    development = _load_json(_annotation_path(
        manifest['development2']['annotation_file'], MANIFEST_PATH))
    audit = _load_json(_annotation_path(
        manifest['audit3']['annotation_file'], MANIFEST_PATH))
    prior = [
        _load_json(_annotation_path(
            prior_manifest[name]['annotation_file'], PRIOR_MANIFEST_PATH))
        for name in ('train', 'heldout', 'audit', 'audit2')
    ]
    development_ids = {item['id'] for item in development['images']}
    audit_ids = {item['id'] for item in audit['images']}
    development_names = {item['file_name'] for item in development['images']}
    audit_names = {item['file_name'] for item in audit['images']}

    assert len(development_ids) == manifest['development2']['images'] == 606
    assert len(audit_ids) == manifest['audit3']['images'] == 606
    assert not development_ids & audit_ids
    assert not development_names & audit_names
    for annotation in prior:
        prior_ids = {item['id'] for item in annotation['images']}
        prior_names = {item['file_name'] for item in annotation['images']}
        assert not development_ids & prior_ids
        assert not audit_ids & prior_ids
        assert not development_names & prior_names
        assert not audit_names & prior_names


def test_audit3_consumption_record_matches_locked_pair():
    record = _load_json(AUDIT3_CONSUMED_PATH)
    assert record['status'] == 'consumed_by_locked_candidate_pair'
    assert record['annotation'] == (
        'data/tessera_pan_replacement_v1val/audit3_annotations.json')
    assert record['candidate']['metrics']['coco/bbox_mAP'] == 0.394
    assert record['repvl_control']['metrics']['coco/bbox_mAP'] == 0.395
    assert (REPO_ROOT / record['candidate']['metric_record']).is_file()
    assert (REPO_ROOT / record['repvl_control']['metric_record']).is_file()
    assert 'fresh held-out split' in record['reuse_policy']


def test_replacement_splits_keep_objects365_v1_label_alignment():
    manifest = _load_json(MANIFEST_PATH)
    for split in ('development2', 'audit3'):
        annotation_path = _annotation_path(
            manifest[split]['annotation_file'], MANIFEST_PATH)
        annotation = _load_json(annotation_path)
        dataset = _dataset(annotation_path, annotation)
        labels = [
            instance['bbox_label']
            for index in range(len(dataset))
            for data_info in [dataset.get_data_info(index)]
            for instance in data_info['instances']
        ]
        categories = sorted(annotation['categories'], key=lambda item: item['id'])
        assert len(dataset) == manifest[split]['images']
        assert len(labels) == manifest[split]['annotations']
        assert [item['id'] for item in categories] == list(range(1, 366))
        assert dataset.cat_ids == list(range(1, 366))
        assert min(labels) == 0
        assert max(labels) <= 364
