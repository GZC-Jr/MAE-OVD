"""Build a compact contact sheet from Tessera visualization images."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image


def build_contact_sheet(input_dir: Path,
                        output_path: Path,
                        columns: int = 2,
                        tile_width: int = 1024) -> tuple[int, int]:
    image_paths = sorted(
        path for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if not image_paths:
        raise ValueError(f'no visualization images found in {input_dir}')
    if columns <= 0 or tile_width <= 0:
        raise ValueError('columns and tile width must be positive')

    images = []
    for path in image_paths:
        with Image.open(path) as source:
            image = source.convert('RGB')
        height = max(1, round(image.height * tile_width / image.width))
        images.append(image.resize((tile_width, height), Image.Resampling.LANCZOS))

    rows = math.ceil(len(images) / columns)
    row_heights = [
        max(image.height for image in images[row * columns:(row + 1) * columns])
        for row in range(rows)
    ]
    canvas = Image.new(
        'RGB', (columns * tile_width, sum(row_heights)), color=(0, 0, 0))
    y_offset = 0
    for row, row_height in enumerate(row_heights):
        for column, image in enumerate(
                images[row * columns:(row + 1) * columns]):
            canvas.paste(image, (column * tile_width, y_offset))
        y_offset += row_height

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=95)
    return canvas.size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_dir', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--columns', type=int, default=2)
    parser.add_argument('--tile-width', type=int, default=1024)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    size = build_contact_sheet(
        args.input_dir,
        args.output,
        columns=args.columns,
        tile_width=args.tile_width)
    print(f'contact sheet: {args.output.resolve()} ({size[0]}x{size[1]})')


if __name__ == '__main__':
    main()
