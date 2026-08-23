#!/usr/bin/env python3
"""Reserve fresh Objects365 v1 development and final-audit splits.

The original Tessera smoke protocol has already consumed its development,
audit1, and audit2 splits. This utility creates a new pair without modifying
that protocol or reusing any of its image IDs or file names. ``development2``
may be used for diagnosis; ``audit3`` is reserved for exactly one final paired
evaluation after the replacement protocol is pre-registered.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

from prepare_tessera_pan_smoke_data import (
    DEFAULT_IMAGE_ROOT,
    DEFAULT_PROMPTS,
    DEFAULT_SOURCE,
    REPO_ROOT,
    _category_stats,
    _load_json,
    _sha256,
    _subset,
    _validate_source,
    _write_json,
)


DEFAULT_PRIOR_MANIFEST = (
    REPO_ROOT / 'data/tessera_pan_smoke_v1val/protocol_manifest.json')
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'data/tessera_pan_replacement_v1val'
PRIOR_SPLITS = ('train', 'heldout', 'audit', 'audit2')


def _resolve_annotation_path(raw_path: str, manifest_path: Path) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = manifest_path.parent / path
    return path.resolve()


def _prior_annotations(prior_manifest: dict,
                       manifest_path: Path) -> Dict[str, dict]:
    annotations = {}
    for split in PRIOR_SPLITS:
        if split not in prior_manifest:
            raise ValueError(f'prior manifest lacks split: {split}')
        raw_path = prior_manifest[split].get('annotation_file')
        if not raw_path:
            raise ValueError(f'prior manifest lacks annotation path: {split}')
        annotation_path = _resolve_annotation_path(raw_path, manifest_path)
        if not annotation_path.is_file():
            raise FileNotFoundError(annotation_path)
        annotations[split] = _load_json(annotation_path)
    return annotations


def _image_pairs(annotation: dict) -> Iterable[tuple[int, str]]:
    for image in annotation['images']:
        yield int(image['id']), str(image['file_name'])


def _validate_prior_source(prior_manifest: dict, source_path: Path) -> None:
    expected_hash = prior_manifest.get('source_annotation_sha256')
    if expected_hash and expected_hash != _sha256(source_path):
        raise ValueError('prior protocol was built from a different source')


def reserve(source_path: Path,
            image_root: Path,
            prompt_path: Path,
            prior_manifest_path: Path,
            output_dir: Path,
            seed: int,
            development_images: int,
            audit_images: int) -> dict:
    if development_images <= 0 or audit_images <= 0:
        raise ValueError('development and audit image counts must be positive')

    source_path = source_path.resolve()
    image_root = image_root.resolve()
    prompt_path = prompt_path.resolve()
    prior_manifest_path = prior_manifest_path.resolve()
    source = _load_json(source_path)
    prompts = _load_json(prompt_path)
    _validate_source(source, prompts, image_root)

    prior_manifest = _load_json(prior_manifest_path)
    _validate_prior_source(prior_manifest, source_path)
    prior_annotations = _prior_annotations(prior_manifest, prior_manifest_path)

    prior_ids = set()
    prior_names = set()
    for split, annotation in prior_annotations.items():
        for image_id, file_name in _image_pairs(annotation):
            if image_id in prior_ids:
                raise ValueError(f'prior split reuses image ID: {split}/{image_id}')
            if file_name in prior_names:
                raise ValueError(
                    f'prior split reuses file name: {split}/{file_name}')
            prior_ids.add(image_id)
            prior_names.add(file_name)

    annotations_by_image: Dict[int, List[dict]] = defaultdict(list)
    for annotation in source['annotations']:
        annotations_by_image[int(annotation['image_id'])].append(annotation)

    eligible = [
        image for image in source['images']
        if annotations_by_image[int(image['id'])]
        and int(image['id']) not in prior_ids
        and str(image['file_name']) not in prior_names
    ]
    eligible.sort(key=lambda item: (item['file_name'], item['id']))
    if len(eligible) < development_images + audit_images:
        raise ValueError(
            f'need {development_images + audit_images} unused annotated '
            f'images, found {len(eligible)}')
    random.Random(seed).shuffle(eligible)

    development_selected = eligible[:development_images]
    audit_selected = eligible[development_images:development_images + audit_images]
    development_ids = {int(image['id']) for image in development_selected}
    audit_ids = {int(image['id']) for image in audit_selected}
    development_names = {str(image['file_name']) for image in development_selected}
    audit_names = {str(image['file_name']) for image in audit_selected}
    if development_ids & audit_ids or development_names & audit_names:
        raise RuntimeError('development2 and audit3 overlap')
    if development_ids & prior_ids or audit_ids & prior_ids:
        raise RuntimeError('replacement split reuses prior image IDs')
    if development_names & prior_names or audit_names & prior_names:
        raise RuntimeError('replacement split reuses prior file names')

    development = _subset(source, development_selected, annotations_by_image)
    audit = _subset(source, audit_selected, annotations_by_image)
    development_path = output_dir / 'development2_annotations.json'
    audit_path = output_dir / 'audit3_annotations.json'
    _write_json(development_path, development)
    _write_json(audit_path, audit)

    manifest = {
        'schema_version': 1,
        'status': 'development2_available_audit3_reserved',
        'source_annotation': str(source_path),
        'source_annotation_sha256': _sha256(source_path),
        'image_root': str(image_root),
        'prompt_path': str(prompt_path),
        'prompt_sha256': _sha256(prompt_path),
        'prior_protocol_manifest': str(prior_manifest_path),
        'prior_protocol_manifest_sha256': _sha256(prior_manifest_path),
        'prior_splits': {
            split: {
                'annotation_file': str(
                    _resolve_annotation_path(
                        prior_manifest[split]['annotation_file'],
                        prior_manifest_path)),
                'sha256': _sha256(_resolve_annotation_path(
                    prior_manifest[split]['annotation_file'],
                    prior_manifest_path)),
                'images': len(prior_annotations[split]['images']),
            }
            for split in PRIOR_SPLITS
        },
        'selection': {
            'algorithm': (
                'exclude prior IDs/names, sort(file_name,id), '
                'random.Random(seed).shuffle'),
            'seed': seed,
            'development2_images': development_images,
            'audit3_images': audit_images,
        },
        'development2': {
            'annotation_file': str(development_path.resolve()),
            'sha256': _sha256(development_path),
            'images': len(development['images']),
            'annotations': len(development['annotations']),
            **_category_stats(development),
        },
        'audit3': {
            'annotation_file': str(audit_path.resolve()),
            'sha256': _sha256(audit_path),
            'images': len(audit['images']),
            'annotations': len(audit['annotations']),
            **_category_stats(audit),
        },
        'checks': {
            'prior_splits_image_id_overlap': 0,
            'prior_splits_file_name_overlap': 0,
            'development2_audit3_image_id_overlap': 0,
            'development2_audit3_file_name_overlap': 0,
            'all_source_images_exist': True,
            'all_images_are_objects365_v1': True,
            'category_ids_are_1_to_365': True,
            'category_names_match_prompts': True,
            'all_subset_annotations_model_valid': True,
        },
    }
    _write_json(output_dir / 'protocol_manifest.json', manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--image-root', type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument('--prompts', type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument('--prior-manifest', type=Path,
                        default=DEFAULT_PRIOR_MANIFEST)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--seed', type=int, default=20260814)
    parser.add_argument('--development-images', type=int, default=606)
    parser.add_argument('--audit-images', type=int, default=606)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = reserve(
        source_path=args.source,
        image_root=args.image_root,
        prompt_path=args.prompts,
        prior_manifest_path=args.prior_manifest,
        output_dir=args.output_dir,
        seed=args.seed,
        development_images=args.development_images,
        audit_images=args.audit_images)
    def summary(split: str) -> dict:
        values = manifest[split]
        return {
            key: values[key]
            for key in ('annotation_file', 'sha256', 'images', 'annotations',
                        'categories_present')
        }

    print(json.dumps({
        'status': manifest['status'],
        'development2': summary('development2'),
        'audit3': summary('audit3'),
        'checks': manifest['checks'],
    }, indent=2))


if __name__ == '__main__':
    main()
