#!/usr/bin/env python3
"""Build a deterministic, label-aligned Objects365 v1 smoke split."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path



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

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path(
    'workspace/data/Train_dataset/Objects365/val/'
    'butian_obj_val_v1only.json')
DEFAULT_IMAGE_ROOT = Path(
    'workspace/data/Train_dataset/Objects365/val')
DEFAULT_PROMPTS = Path(
    str(WORKSPACE_CODE / 'YOLO-World'/data/texts/'
    'obj365v1_class_texts.json')
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'data/tessera_pan_smoke_v1val'


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path):
    with path.open(encoding='utf-8') as input_file:
        return json.load(input_file)


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as output_file:
        json.dump(value, output_file, ensure_ascii=False,
                  separators=(',', ':'))
        output_file.write('\n')


def _validate_source(source: dict, prompts: list, image_root: Path) -> None:
    categories = sorted(source['categories'], key=lambda item: item['id'])
    category_ids = [item['id'] for item in categories]
    prompt_names = [item[0] for item in prompts]
    category_names = [item['name'] for item in categories]
    if category_ids != list(range(1, 366)):
        raise ValueError('source category IDs are not contiguous 1..365')
    if category_names != prompt_names:
        raise ValueError('source category names do not match v1 prompts')

    image_ids = [item['id'] for item in source['images']]
    file_names = [item['file_name'] for item in source['images']]
    if len(image_ids) != len(set(image_ids)):
        raise ValueError('source has duplicate image IDs')
    if len(file_names) != len(set(file_names)):
        raise ValueError('source has duplicate file names')
    if any('objects365_v1_' not in name.lower() for name in file_names):
        raise ValueError('source contains non-v1 images')

    known_image_ids = set(image_ids)
    annotation_ids = [item['id'] for item in source['annotations']]
    if len(annotation_ids) != len(set(annotation_ids)):
        raise ValueError('source has duplicate annotation IDs')
    for annotation in source['annotations']:
        if annotation['image_id'] not in known_image_ids:
            raise ValueError('annotation references an unknown image')
        if annotation['category_id'] not in set(category_ids):
            raise ValueError('annotation category is outside 1..365')

    missing = [
        name for name in file_names
        if not (image_root / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f'{len(missing)} source images are missing; first: {missing[0]}')


def _is_model_valid_annotation(annotation: dict, image: dict) -> bool:
    """Mirror MMDetection's COCO bbox validity checks."""
    x1, y1, width, height = annotation['bbox']
    inter_width = max(
        0.0, min(x1 + width, image['width']) - max(x1, 0.0))
    inter_height = max(
        0.0, min(y1 + height, image['height']) - max(y1, 0.0))
    area = annotation.get('area', width * height)
    return (inter_width * inter_height > 0 and area > 0
            and width >= 1 and height >= 1)


def _subset(source: dict, images: list, annotations_by_image: dict) -> dict:
    image_ids = {item['id'] for item in images}
    annotations = [
        annotation
        for image in images
        for annotation in annotations_by_image[image['id']]
        if _is_model_valid_annotation(annotation, image)
    ]
    if {item['image_id'] for item in annotations} - image_ids:
        raise RuntimeError('subset annotation escaped selected image IDs')
    return {
        'images': images,
        'annotations': annotations,
        'categories': source['categories'],
        'licenses': source.get('licenses', []),
    }


def _category_stats(annotation: dict) -> dict:
    counts = Counter(
        item['category_id'] for item in annotation['annotations'])
    return {
        'categories_present': len(counts),
        'min_category_id': min(counts) if counts else None,
        'max_category_id': max(counts) if counts else None,
        'instances_per_category': {
            str(key): counts[key] for key in sorted(counts)
        },
    }


def prepare(source_path: Path,
            image_root: Path,
            prompt_path: Path,
            output_dir: Path,
            seed: int,
            train_images: int,
            heldout_images: int,
            audit_images: int,
            audit2_images: int) -> dict:
    source = _load_json(source_path)
    prompts = _load_json(prompt_path)
    _validate_source(source, prompts, image_root)

    annotations_by_image = defaultdict(list)
    for annotation in source['annotations']:
        annotations_by_image[annotation['image_id']].append(annotation)

    eligible = sorted(
        (image for image in source['images']
         if annotations_by_image[image['id']]),
        key=lambda item: (item['file_name'], item['id']))
    required = train_images + heldout_images + audit_images + audit2_images
    if len(eligible) < required:
        raise ValueError(
            f'need {required} annotated images, found only {len(eligible)}')
    random.Random(seed).shuffle(eligible)

    heldout_end = train_images + heldout_images
    audit_end = heldout_end + audit_images
    train_selected = eligible[:train_images]
    heldout_selected = eligible[train_images:heldout_end]
    audit_selected = eligible[heldout_end:audit_end]
    audit2_selected = eligible[audit_end:required]
    selected_splits = {
        'train': train_selected,
        'heldout': heldout_selected,
        'audit': audit_selected,
        'audit2': audit2_selected,
    }
    selected_ids = {
        name: {item['id'] for item in images}
        for name, images in selected_splits.items()
    }
    for left_index, (left_name, left_ids) in enumerate(selected_ids.items()):
        for right_name, right_ids in list(selected_ids.items())[left_index + 1:]:
            if left_ids & right_ids:
                raise RuntimeError(
                    f'{left_name} and {right_name} image IDs overlap')

    train = _subset(source, train_selected, annotations_by_image)
    heldout = _subset(source, heldout_selected, annotations_by_image)
    audit = _subset(source, audit_selected, annotations_by_image)
    audit2 = _subset(source, audit2_selected, annotations_by_image)
    raw_annotation_counts = {
        name: sum(len(annotations_by_image[image['id']])
                  for image in images)
        for name, images in selected_splits.items()
    }
    train_path = output_dir / 'train_annotations.json'
    heldout_path = output_dir / 'heldout_annotations.json'
    audit_path = output_dir / 'audit_annotations.json'
    audit2_path = output_dir / 'audit2_annotations.json'
    _write_json(train_path, train)
    _write_json(heldout_path, heldout)
    _write_json(audit_path, audit)
    _write_json(audit2_path, audit2)

    manifest = {
        'schema_version': 3,
        'source_annotation': str(source_path.resolve()),
        'source_annotation_sha256': _sha256(source_path),
        'image_root': str(image_root.resolve()),
        'prompt_path': str(prompt_path.resolve()),
        'prompt_sha256': _sha256(prompt_path),
        'selection': {
            'algorithm': 'sort(file_name,id), random.Random(seed).shuffle',
            'seed': seed,
            'train_images': train_images,
            'heldout_images': heldout_images,
            'audit_images': audit_images,
            'audit2_images': audit2_images,
        },
        'source': {
            'images': len(source['images']),
            'annotations': len(source['annotations']),
            'categories': len(source['categories']),
        },
        'train': {
            'annotation_file': str(train_path.resolve()),
            'images': len(train['images']),
            'annotations': len(train['annotations']),
            'dropped_invalid_annotations': (
                raw_annotation_counts['train'] - len(train['annotations'])),
            **_category_stats(train),
        },
        'heldout': {
            'annotation_file': str(heldout_path.resolve()),
            'images': len(heldout['images']),
            'annotations': len(heldout['annotations']),
            'dropped_invalid_annotations': (
                raw_annotation_counts['heldout'] - len(
                    heldout['annotations'])),
            **_category_stats(heldout),
        },
        'audit': {
            'annotation_file': str(audit_path.resolve()),
            'images': len(audit['images']),
            'annotations': len(audit['annotations']),
            'dropped_invalid_annotations': (
                raw_annotation_counts['audit'] - len(audit['annotations'])),
            **_category_stats(audit),
        },
        'audit2': {
            'annotation_file': str(audit2_path.resolve()),
            'images': len(audit2['images']),
            'annotations': len(audit2['annotations']),
            'dropped_invalid_annotations': (
                raw_annotation_counts['audit2'] - len(
                    audit2['annotations'])),
            **_category_stats(audit2),
        },
        'checks': {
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
        },
    }
    _write_json(output_dir / 'protocol_manifest.json', manifest)
    return manifest


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--image-root', type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument('--prompts', type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--train-images', type=int, default=100)
    parser.add_argument('--heldout-images', type=int, default=606)
    parser.add_argument('--audit-images', type=int, default=606)
    parser.add_argument('--audit2-images', type=int, default=606)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = prepare(
        source_path=args.source,
        image_root=args.image_root,
        prompt_path=args.prompts,
        output_dir=args.output_dir,
        seed=args.seed,
        train_images=args.train_images,
        heldout_images=args.heldout_images,
        audit_images=args.audit_images,
        audit2_images=args.audit2_images)
    print(json.dumps({
        'output_dir': str(args.output_dir.resolve()),
        'train': manifest['train'],
        'heldout': manifest['heldout'],
        'audit': manifest['audit'],
        'audit2': manifest['audit2'],
        'checks': manifest['checks'],
    }, indent=2))


if __name__ == '__main__':
    main()
