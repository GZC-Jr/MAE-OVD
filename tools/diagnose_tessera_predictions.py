"""Inspect the semantic label contract of dumped Tessera/YOLO-World results."""
from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np



from pathlib import Path
import os

def get_gzc_root():
    """获取 GZC 根目录"""
    if 'GZC_ROOT' in os.environ:
        return Path(os.environ['GZC_ROOT'])
    # 从当前文件推断 (向上 4 层)
    return Path(__file__).resolve().parents[4]

GZC_ROOT = get_gzc_root()
WORKSPACE_CODE = GZC_ROOT / "workspace" / "code"

def _load_prompt_groups(path: Path) -> tuple[tuple[str, ...], ...]:
    with path.open(encoding='utf-8') as input_file:
        prompts = json.load(input_file)
    groups = []
    for index, prompt in enumerate(prompts):
        if (not isinstance(prompt, list) or not prompt or any(
                not isinstance(alias, str) or not alias.strip()
                for alias in prompt)):
            raise ValueError(f'invalid prompt at index {index}: {prompt!r}')
        groups.append(tuple(prompt))
    return tuple(groups)


def _load_primary_prompts(path: Path) -> tuple[str, ...]:
    return tuple(group[0] for group in _load_prompt_groups(path))


def _sample_metainfo(sample) -> dict:
    if hasattr(sample, 'metainfo'):
        return sample.metainfo
    if isinstance(sample, dict):
        return sample.get('metainfo', sample)
    raise TypeError(f'unsupported result type: {type(sample)!r}')


def _instances(sample, name: str):
    if hasattr(sample, name):
        return getattr(sample, name)
    if isinstance(sample, dict) and name in sample:
        return sample[name]
    raise ValueError(f'result does not contain {name}')


def _field(instances, name: str) -> np.ndarray:
    value = (instances[name] if isinstance(instances, dict)
             else getattr(instances, name))
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if not len(boxes):
        return np.empty(0, dtype=np.float32)
    top_left = np.maximum(box[:2], boxes[:, :2])
    bottom_right = np.minimum(box[2:], boxes[:, 2:])
    intersection_size = np.maximum(bottom_right - top_left, 0.0)
    intersection = intersection_size[:, 0] * intersection_size[:, 1]
    box_area = np.prod(np.maximum(box[2:] - box[:2], 0.0))
    boxes_area = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0.0),
                         axis=1)
    union = box_area + boxes_area - intersection
    return np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection, dtype=np.float32),
        where=union > 0)


def _match_predictions(predictions,
                       ground_truth,
                       prompts: tuple[str, ...],
                       score_threshold: float,
                       iou_threshold: float) -> dict:
    pred_boxes = _field(predictions, 'bboxes')
    pred_labels = _field(predictions, 'labels').astype(np.int64)
    pred_scores = _field(predictions, 'scores')
    gt_boxes = _field(ground_truth, 'bboxes')
    gt_labels = _field(ground_truth, 'labels').astype(np.int64)

    selected = np.flatnonzero(pred_scores >= score_threshold)
    selected = selected[np.argsort(-pred_scores[selected], kind='stable')]
    unmatched_gt = set(range(len(gt_boxes)))
    matches = []
    for pred_index in selected:
        candidate_gt = np.asarray(sorted(unmatched_gt), dtype=np.int64)
        if not len(candidate_gt):
            break
        candidate_ious = _iou(pred_boxes[pred_index], gt_boxes[candidate_gt])
        best_offset = int(candidate_ious.argmax())
        best_iou = float(candidate_ious[best_offset])
        if best_iou < iou_threshold:
            continue
        gt_index = int(candidate_gt[best_offset])
        unmatched_gt.remove(gt_index)
        pred_label = int(pred_labels[pred_index])
        gt_label = int(gt_labels[gt_index])
        matches.append({
            'pred_label': pred_label,
            'pred_name': prompts[pred_label],
            'gt_label': gt_label,
            'gt_name': prompts[gt_label],
            'score': float(pred_scores[pred_index]),
            'iou': best_iou,
            'class_correct': pred_label == gt_label,
        })

    correct = sum(match['class_correct'] for match in matches)
    return {
        'drawn_predictions': len(selected),
        'geometric_matches': len(matches),
        'correct_class_matches': correct,
        'semantic_accuracy': correct / len(matches) if matches else 0.0,
        'wrong_class_matches': [
            match for match in matches if not match['class_correct']
        ],
    }


def diagnose(prediction_path: Path,
             prompt_path: Path,
             score_threshold: float = 0.3,
             iou_threshold: float = 0.5) -> dict:
    prompt_groups = _load_prompt_groups(prompt_path)
    prompts = tuple(group[0] for group in prompt_groups)
    # Prediction files are local MMEngine DumpResults artifacts produced by
    # this repository. Pickle must not be used with untrusted input.
    with prediction_path.open('rb') as input_file:
        samples = pickle.load(input_file)
    if not isinstance(samples, list) or not samples:
        raise ValueError('prediction dump must be a non-empty list')

    global_counts = Counter()
    sample_reports = []
    total_geometric_matches = 0
    total_correct_class_matches = 0
    for sample_index, sample in enumerate(samples):
        metainfo = _sample_metainfo(sample)
        raw_texts = metainfo.get('texts', ())
        # Standard LoadText stores one string per class; the optional
        # class-preserving ensemble stores one alias list per class.
        if (isinstance(raw_texts, list) and raw_texts
                and isinstance(raw_texts[0], list)):
            texts = tuple(tuple(group) for group in raw_texts)
            expected_texts = prompt_groups
        else:
            texts = tuple(raw_texts)
            expected_texts = prompts
        if texts != expected_texts:
            mismatch = next(
                (index for index, (left, right) in enumerate(
                    zip(texts, expected_texts)) if left != right),
                min(len(texts), len(expected_texts)))
            raise ValueError(
                'sample text order differs from the configured prompts: '
                f'sample={sample_index}, first_mismatch={mismatch}, '
                f'text_count={len(texts)}, prompt_count={len(expected_texts)}')

        instances = _instances(sample, 'pred_instances')
        labels = [int(label) for label in _field(instances, 'labels').tolist()]
        invalid = sorted({label for label in labels
                          if label < 0 or label >= len(prompts)})
        if invalid:
            raise ValueError(
                f'sample {sample_index} contains out-of-range labels: {invalid}')
        counts = Counter(labels)
        global_counts.update(counts)
        semantic_matches = _match_predictions(
            instances,
            _instances(sample, 'gt_instances'),
            prompts,
            score_threshold,
            iou_threshold)
        total_geometric_matches += semantic_matches['geometric_matches']
        total_correct_class_matches += semantic_matches[
            'correct_class_matches']
        sample_reports.append({
            'sample_index': sample_index,
            'img_id': metainfo.get('img_id'),
            'img_path': metainfo.get('img_path'),
            'detections': len(labels),
            'top_labels': [
                {
                    'label': label,
                    'name': prompts[label],
                    'count': count,
                }
                for label, count in counts.most_common(10)
            ],
            'semantic_matches': semantic_matches,
        })

    semantic_accuracy = (
        total_correct_class_matches / total_geometric_matches
        if total_geometric_matches else 0.0)
    return {
        'prediction_path': str(prediction_path.resolve()),
        'prompt_path': str(prompt_path.resolve()),
        'prompt_count': len(prompts),
        'prompt_groups': [list(group) for group in prompt_groups],
        'score_threshold': score_threshold,
        'iou_threshold': iou_threshold,
        'samples': sample_reports,
        'top_labels': [
            {
                'label': label,
                'name': prompts[label],
                'count': count,
            }
            for label, count in global_counts.most_common(20)
        ],
        'semantic_health': {
            'geometric_matches': total_geometric_matches,
            'correct_class_matches': total_correct_class_matches,
            'semantic_accuracy': semantic_accuracy,
        },
        'label_contract_valid': True,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument(
        '--prompts',
        type=Path,
        default=Path(
            str(WORKSPACE_CODE / 'YOLO-World'/data/texts/'
            'obj365v1_class_texts.json'))
    parser.add_argument('--score-threshold', type=float, default=0.3)
    parser.add_argument('--iou-threshold', type=float, default=0.5)
    parser.add_argument('--min-geometric-matches', type=int, default=0)
    parser.add_argument('--min-semantic-accuracy', type=float, default=0.0)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--quiet', action='store_true')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = diagnose(
        args.predictions,
        args.prompts,
        score_threshold=args.score_threshold,
        iou_threshold=args.iou_threshold)
    semantic_health = report['semantic_health']
    failures = []
    if semantic_health['geometric_matches'] < args.min_geometric_matches:
        failures.append(
            'geometric matches '
            f"{semantic_health['geometric_matches']} < "
            f'{args.min_geometric_matches}')
    if semantic_health['semantic_accuracy'] < args.min_semantic_accuracy:
        failures.append(
            'semantic accuracy '
            f"{semantic_health['semantic_accuracy']:.6f} < "
            f'{args.min_semantic_accuracy:.6f}')
    report['gate'] = {
        'min_geometric_matches': args.min_geometric_matches,
        'min_semantic_accuracy': args.min_semantic_accuracy,
        'passed': not failures,
        'failures': failures,
    }
    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + '\n', encoding='utf-8')
    if args.quiet:
        status = 'passed' if not failures else 'failed'
        print(
            f'semantic gate {status}: '
            f"matches={semantic_health['geometric_matches']}, "
            f"correct={semantic_health['correct_class_matches']}, "
            f"accuracy={semantic_health['semantic_accuracy']:.3f}")
    else:
        print(serialized)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
