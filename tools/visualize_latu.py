#!/usr/bin/env python3
"""Render the deterministic LATU behavior audit as attention heatmaps."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Tuple

from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if __package__:
    from .validate_latu import run_validation
else:
    from validate_latu import run_validation


CELL_SIZE = 40
PADDING = 12
LABEL_HEIGHT = 26


def heatmap(values, target: Tuple[int, int], distractor: Tuple[int, int],
            candidate_center: Tuple[float, float], title: str) -> Image.Image:
    """Render a single map using only exact ``inspect`` output values."""
    height, width = values.shape
    canvas = Image.new(
        'RGB',
        (width * CELL_SIZE + PADDING * 2,
         height * CELL_SIZE + PADDING * 2 + LABEL_HEIGHT),
        color=(250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    draw.text((PADDING, PADDING), title, fill=(20, 20, 20))
    top = PADDING + LABEL_HEIGHT
    maximum = float(values.max())
    scale = 1.0 / maximum if maximum > 0.0 else 0.0
    for row in range(height):
        for column in range(width):
            value = float(values[row, column]) * scale
            color = (int(255 * value), int(92 * (1.0 - value)),
                     int(190 * (1.0 - value)))
            left = PADDING + column * CELL_SIZE
            upper = top + row * CELL_SIZE
            draw.rectangle(
                (left, upper, left + CELL_SIZE, upper + CELL_SIZE), fill=color)
            if (row, column) == target:
                draw.rectangle(
                    (left + 2, upper + 2, left + CELL_SIZE - 2,
                     upper + CELL_SIZE - 2), outline=(20, 130, 45), width=3)
            if (row, column) == distractor:
                draw.rectangle(
                    (left + 5, upper + 5, left + CELL_SIZE - 5,
                     upper + CELL_SIZE - 5), outline=(180, 40, 40), width=2)
    center_row, center_column = candidate_center
    center_x = PADDING + (center_column + 0.5) * CELL_SIZE
    center_y = top + (center_row + 0.5) * CELL_SIZE
    marker_radius = 5
    draw.ellipse(
        (center_x - marker_radius, center_y - marker_radius,
         center_x + marker_radius, center_y + marker_radius),
        outline=(35, 80, 185), width=2)
    return canvas


def stack(images: Iterable[Image.Image]) -> Image.Image:
    images = list(images)
    width = sum(image.width for image in images) + PADDING * (len(images) - 1)
    height = max(image.height for image in images)
    sheet = Image.new('RGB', (width, height), color=(255, 255, 255))
    offset = 0
    for image in images:
        sheet.paste(image, (offset, 0))
        offset += image.width + PADDING
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=Path('work_dirs/latu_validation'))
    args = parser.parse_args()

    result, maps = run_validation()
    if not result['passed']:
        raise SystemExit('LATU behavior validation failed; refusing to render')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = (result['target']['row'], result['target']['column'])
    distractor = (result['distractor']['row'], result['distractor']['column'])
    aligned_center = tuple(float(value) for value in maps['aligned_candidate_center'])
    visual_only_center = tuple(
        float(value) for value in maps['visual_only_candidate_center'])
    rejected_center = tuple(float(value) for value in maps['rejected_candidate_center'])
    image = stack([
        heatmap(maps['aligned_attention'], target, distractor, aligned_center,
                'Prompt-supported update'),
        heatmap(maps['visual_only_attention'], target, distractor,
                visual_only_center, 'Visual-only location score'),
        heatmap(maps['rejected_attention'], target, distractor, rejected_center,
                'Incompatible prompt: no update'),
    ])
    image.save(args.output_dir / 'attention_maps.png')
    (args.output_dir / 'summary.json').write_text(
        json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(args.output_dir / 'attention_maps.png')


if __name__ == '__main__':
    main()
