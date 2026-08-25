#!/usr/bin/env python3
"""Create a deterministic, held-out LVIS minival subset for smoke studies."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--images", type=int, default=512)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    with args.source.open(encoding="utf-8") as handle:
        source = json.load(handle)
    images = list(source["images"])
    if args.images <= 0 or args.images > len(images):
        raise ValueError(f"--images must be in [1, {len(images)}]")

    rng = random.Random(args.seed)
    selected = sorted(rng.sample(images, args.images), key=lambda image: image["id"])
    selected_ids = {image["id"] for image in selected}
    annotations = [
        annotation
        for annotation in source["annotations"]
        if annotation["image_id"] in selected_ids
    ]

    output = {
        "info": source.get("info", {}),
        "licenses": source.get("licenses", []),
        "categories": source["categories"],
        "images": selected,
        "annotations": annotations,
        "subset_protocol": {
            "source": str(args.source.resolve()),
            "seed": args.seed,
            "image_count": len(selected),
            "annotation_count": len(annotations),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=True, separators=(",", ":"))
        handle.write("\n")
    print(json.dumps(output["subset_protocol"], sort_keys=True))


if __name__ == "__main__":
    main()
