"""Generate LVIS-base (common + frequent) training annotation file.

The YOLO-World paper (Cheng et al., CVPR 2024, §4.4 / Tab.7) defines the
"LVIS-base" protocol as fine-tuning on LVIS **common + frequent** classes
only (~866 of the 1203), leaving the **rare** classes as the zero-shot
evaluation target. mmdet's `LVISDataset` does not accept an external
``cat_ids`` filter, so we pre-materialise a base-only annotation file
that downstream configs can point at.

Usage:
    python tools/prepare_lvis_base_subset.py

Input:
    /mnt/sdd/DuskDataSet/Train_dataset/LVIS/annotations/lvis_v1_train.json
        (or any other LVIS train JSON passed via --src)

Output:
    <data_root>/annotations/lvis_v1_train_base.json
        (drops annotations whose ``category_id`` is rare; images that end
        up with zero annotations are also dropped so ``filter_empty_gt``
        has nothing to filter).
"""

from __future__ import annotations

import argparse
import json
import os.path as osp
from collections import Counter
from pathlib import Path

PROGRESS_INTERVAL = 100_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--src",
        default="/mnt/sdd/DuskDataSet/Train_dataset/LVIS/annotations/lvis_v1_train.json",
        help="Source LVIS train annotation JSON.",
    )
    parser.add_argument(
        "--dst",
        default=None,
        help=(
            "Destination JSON. Default: alongside source as "
            "lvis_v1_train_base.json."
        ),
    )
    parser.add_argument(
        "--keep-frequencies",
        nargs="+",
        default=["c", "f"],
        choices=["c", "f", "r"],
        help="LVIS frequency labels to keep. Default: c + f (LVIS-base).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src_path = Path(args.src)
    if not src_path.is_file():
        raise FileNotFoundError(f"Source annotation not found: {src_path}")
    dst_path = (
        Path(args.dst)
        if args.dst is not None
        else src_path.with_name("lvis_v1_train_base.json")
    )
    if dst_path.resolve() == src_path.resolve():
        raise ValueError("Destination must differ from source.")

    print(f"[prepare_lvis_base] reading {src_path}")
    with src_path.open("r") as f:
        data = json.load(f)

    keep_set = set(args.keep_frequencies)
    rare_count = sum(
        1 for c in data["categories"] if c.get("frequency") not in keep_set
    )
    base_cat_ids = {
        c["id"] for c in data["categories"] if c.get("frequency") in keep_set
    }
    print(
        f"[prepare_lvis_base] keeping frequencies={sorted(keep_set)}: "
        f"{len(base_cat_ids)} base categories, dropping {rare_count} rare."
    )

    kept_annotations = []
    ann_freq_counter: Counter[str] = Counter()
    for idx, ann in enumerate(data["annotations"]):
        if idx % PROGRESS_INTERVAL == 0 and idx > 0:
            print(f"  ... scanned {idx}/{len(data['annotations'])} annotations")
        if ann["category_id"] in base_cat_ids:
            kept_annotations.append(ann)
            ann_freq_counter[ann.get("frequency", "?")] += 1
        else:
            ann_freq_counter[ann.get("frequency", "?")] += 1

    img_ids_with_kept = {a["image_id"] for a in kept_annotations}
    kept_images = [
        img for img in data["images"] if img["id"] in img_ids_with_kept
    ]

    print(
        f"[prepare_lvis_base] annotations: "
        f"{len(kept_annotations)}/{len(data['annotations'])} kept"
    )
    print(
        f"[prepare_lvis_base] images: "
        f"{len(kept_images)}/{len(data['images'])} kept "
        f"(images with zero base annotations dropped)"
    )
    print(f"[prepare_lvis_base] annotation frequencies: {dict(ann_freq_counter)}")

    out = {
        "info": data.get("info", {}),
        "licenses": data.get("licenses", []),
        "images": kept_images,
        "annotations": kept_annotations,
        "categories": data["categories"],
    }
    print(f"[prepare_lvis_base] writing {dst_path}")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("w") as f:
        json.dump(out, f)
    size_mb = dst_path.stat().st_size / 1024 / 1024
    print(f"[prepare_lvis_base] done. Output size: {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
