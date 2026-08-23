import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from mmengine.config import Config
from PIL import Image

from tools.build_tessera_contact_sheet import build_contact_sheet
from tools.diagnose_tessera_predictions import _match_predictions, diagnose

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = (
    REPO_ROOT / 'configs/tessera_pan/tessera_pan_obj365_visualization.py')


def _load_json(path):
    with Path(path).open(encoding='utf-8') as input_file:
        return json.load(input_file)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def test_visualization_config_uses_one_label_aligned_vocabulary():
    cfg = Config.fromfile(CONFIG_PATH, import_custom_modules=False)
    prompts = _load_json(cfg.class_text_path)
    annotation = _load_json(cfg.development2_ann)
    categories = sorted(annotation['categories'], key=lambda item: item['id'])
    names = tuple(item[0] for item in prompts)

    assert cfg.model.neck.type == 'TesseraPAN'
    assert cfg.model.neck.vlg_residual_mode == 'attention_gated'
    assert cfg.model.num_test_classes == len(names) == 365
    assert tuple(cfg.obj365_classes) == names
    assert tuple(
        cfg.test_dataloader.dataset.dataset.metainfo.classes) == names
    assert [item['id'] for item in categories] == list(range(1, 366))
    assert tuple(item['name'] for item in categories) == names
    assert Path(cfg.test_dataloader.dataset.class_text_path) == Path(
        cfg.class_text_path)
    assert Path(cfg.test_dataloader.dataset.dataset.ann_file) == Path(
        cfg.development2_ann)
    assert cfg.test_dataloader.dataset.dataset.indices == [0, 1, 2, 3]
    assert cfg.test_evaluator == []


def test_visualization_default_checkpoint_has_accuracy_and_activity_evidence():
    cfg = Config.fromfile(CONFIG_PATH, import_custom_modules=False)
    protocol = cfg.visualization_protocol
    metric_evidence = _load_json(protocol.metric_evidence)
    trainability_evidence = _load_json(protocol.trainability_evidence)
    checkpoint_audit = _load_json(protocol.checkpoint_audit_evidence)
    batch_norm_evidence = _load_json(protocol.batch_norm_evidence)
    semantic_evidence = _load_json(protocol.semantic_evidence)
    calibration_evidence = _load_json(protocol.calibration_evidence)

    assert Path(protocol.default_checkpoint).is_file()
    assert Path(protocol.default_checkpoint).parent.name == 'release'
    assert protocol.default_checkpoint_sha256 == (
        '785a421d7292eb8905ad8a769453097b1a13f8d6a7355e43bb25c4465d903f62')
    assert _sha256(protocol.default_checkpoint) == (
        protocol.default_checkpoint_sha256)
    assert Path(protocol.default_checkpoint) != Path(
        protocol.rejected_checkpoint)
    assert metric_evidence['coco/bbox_mAP'] == pytest.approx(0.38)
    assert metric_evidence['coco/bbox_mAP_50'] == pytest.approx(0.486)
    assert checkpoint_audit['passed'] is True
    tessera_audit = checkpoint_audit['reports']['tessera']
    assert tessera_audit['inherited_tensors_unchanged'] == 848
    assert set(tessera_audit['allowed_extra_tensors']) == {
        'ToA-SAG', 'CMB', 'VLG-CSP', 'TIA'
    }
    assert trainability_evidence['all_modules_active'] is True
    assert all(
        module['gradients_finite'] and module['active']
        for module in trainability_evidence['modules'].values())
    assert batch_norm_evidence['all_stats_unchanged'] is True
    assert batch_norm_evidence['changed_buffers'] == {}
    assert semantic_evidence['gate']['passed'] is True
    assert semantic_evidence['prompt_count'] == 365
    health = semantic_evidence['semantic_health']
    assert health['geometric_matches'] == 45
    assert health['correct_class_matches'] == 39
    assert health['semantic_accuracy'] >= 0.85
    assert calibration_evidence['scale_factor'] == pytest.approx(0.25)
    assert calibration_evidence['boundary_tensors_scaled'] == 11
    assert calibration_evidence['all_boundaries_remain_nonzero'] is True


def test_semantic_matcher_distinguishes_correct_and_collapsed_labels():
    prompts = ('person', 'cabinet', 'handbag')
    ground_truth = {
        'bboxes': np.asarray([[0, 0, 10, 10], [20, 20, 30, 30]]),
        'labels': np.asarray([1, 1]),
    }
    predictions = {
        'bboxes': np.asarray([[0, 0, 10, 10], [20, 20, 30, 30]]),
        'labels': np.asarray([1, 1]),
        'scores': np.asarray([0.9, 0.8]),
    }

    healthy = _match_predictions(
        predictions, ground_truth, prompts, 0.3, 0.5)
    predictions['labels'] = np.asarray([2, 2])
    collapsed = _match_predictions(
        predictions, ground_truth, prompts, 0.3, 0.5)

    assert healthy['geometric_matches'] == 2
    assert healthy['semantic_accuracy'] == 1.0
    assert collapsed['geometric_matches'] == 2
    assert collapsed['semantic_accuracy'] == 0.0
    assert {match['pred_name']
            for match in collapsed['wrong_class_matches']} == {'handbag'}


def test_prediction_diagnosis_rejects_prompt_order_mismatch(tmp_path):
    prompt_path = tmp_path / 'prompts.json'
    prompt_path.write_text(
        json.dumps([['person'], ['cabinet']]), encoding='utf-8')
    prediction_path = tmp_path / 'predictions.pkl'
    sample = {
        'img_id': 1,
        'texts': ['cabinet', 'person'],
        'pred_instances': {
            'bboxes': np.empty((0, 4)),
            'labels': np.empty(0, dtype=np.int64),
            'scores': np.empty(0),
        },
        'gt_instances': {
            'bboxes': np.empty((0, 4)),
            'labels': np.empty(0, dtype=np.int64),
        },
    }
    with prediction_path.open('wb') as output_file:
        pickle.dump([sample], output_file)

    with pytest.raises(ValueError, match='text order differs'):
        diagnose(prediction_path, prompt_path)


def test_contact_sheet_has_stable_grid_dimensions(tmp_path):
    input_dir = tmp_path / 'images'
    input_dir.mkdir()
    for name, size in (
            ('a.jpg', (200, 100)),
            ('b.jpg', (100, 100)),
            ('c.jpg', (50, 100))):
        Image.new('RGB', size, color=(32, 64, 96)).save(input_dir / name)
    output = tmp_path / 'sheet.jpg'

    size = build_contact_sheet(input_dir, output, columns=2, tile_width=100)

    assert size == (200, 300)
    assert Image.open(output).size == size
