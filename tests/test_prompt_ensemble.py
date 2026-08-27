from __future__ import annotations

import pickle

import pytest
import torch
import numpy as np

from maeovd.datasets.transforms.prompt_ensemble import LoadTextEnsemble
from maeovd.models.detectors.prompt_ensemble_yolo_world import (
    average_prompt_features,
    flatten_prompt_ensembles,
)
from tools.diagnose_tessera_predictions import diagnose


def test_load_text_ensemble_keeps_classes_and_expands_formats():
    transform = LoadTextEnsemble(prompt_formats=('{}', 'a photo of {}'))

    result = transform({'texts': [['airplane', 'aeroplane'], ['drone']]})

    assert result['texts'] == [
        ['airplane', 'a photo of airplane',
         'aeroplane', 'a photo of aeroplane'],
        ['drone', 'a photo of drone'],
    ]


def test_flatten_and_average_prompt_ensembles_preserve_class_count():
    texts = [
        [['airplane', 'aircraft'], ['drone']],
        [['airplane', 'aircraft'], ['drone']],
    ]
    flattened, sizes = flatten_prompt_ensembles(texts)
    features = torch.tensor([
        [[1.0, 0.0], [0.0, 1.0], [0.0, 2.0]],
        [[2.0, 0.0], [0.0, 2.0], [3.0, 0.0]],
    ])

    averaged = average_prompt_features(features, sizes)

    assert flattened == [
        ['airplane', 'aircraft', 'drone'],
        ['airplane', 'aircraft', 'drone'],
    ]
    assert sizes == (2, 1)
    assert averaged.shape == (2, 2, 2)
    assert torch.allclose(averaged.norm(dim=-1), torch.ones(2, 2))


def test_flatten_prompt_ensembles_rejects_inconsistent_batches():
    with pytest.raises(ValueError, match='same prompt groups'):
        flatten_prompt_ensembles([
            [['airplane'], ['drone']],
            [['airplane', 'aircraft'], ['drone']],
        ])


def test_diagnostic_accepts_nested_prompt_dump(tmp_path):
    prompts = [['airplane', 'aircraft'], ['drone']]
    prompt_path = tmp_path / 'prompts.json'
    prompt_path.write_text('[\n  ["airplane", "aircraft"],\n  ["drone"]\n]\n', encoding='utf-8')
    prediction_path = tmp_path / 'predictions.pkl'
    prediction_path.write_bytes(pickle.dumps([{
        'texts': prompts,
        'pred_instances': {
            'bboxes': np.asarray([[0, 0, 10, 10]], dtype=np.float32),
            'labels': np.asarray([0], dtype=np.int64),
            'scores': np.asarray([0.9], dtype=np.float32),
        },
        'gt_instances': {
            'bboxes': np.asarray([[0, 0, 10, 10]], dtype=np.float32),
            'labels': np.asarray([0], dtype=np.int64),
        },
    }]))

    report = diagnose(prediction_path, prompt_path, score_threshold=0.1)

    assert report['prompt_count'] == 2
    assert report['prompt_groups'][0] == prompts[0]
