#!/usr/bin/env python
"""Inspect RefCOCO/RefCOCO+/RefCOCOg samples: print them and report statistics.

Example:
    python scripts/inspect_refcoco.py --dataset refcoco --split train --num-samples 5
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from common.errors import DatasetSourceMissingError  # noqa: E402
from data.refcoco import available_datasets, load_refcoco  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=available_datasets(), default="refcoco")
    parser.add_argument("--split", default="train")
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--refcoco-dir", type=Path, default=None, help="Directory with refcoco/refcoco+/refcocog annotation subfolders")
    parser.add_argument("--coco-images-dir", type=Path, default=None, help="Directory with COCO 2014 training images")
    parser.add_argument("--save-images", action="store_true", help="Save annotated sample images")
    parser.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "outputs")
    return parser.parse_args()


def compute_stats(samples, *, dataset_name: str, split: str) -> dict:
    lengths = [len(s.expression.split()) for s in samples]
    unique_images = {s.image_id for s in samples}
    return {
        "dataset": dataset_name,
        "split": split,
        "num_samples": len(samples),
        "num_unique_images": len(unique_images),
        "avg_expression_length_words": round(statistics.fmean(lengths), 3) if lengths else 0,
        "min_expression_length_words": min(lengths) if lengths else 0,
        "max_expression_length_words": max(lengths) if lengths else 0,
    }


def save_annotated_samples(samples, out_dir: Path) -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("Pillow is required to save annotated images (pip install pillow).")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for i, sample in enumerate(samples):
        if sample.image_path is None or not sample.image_path.exists():
            print(f"  [skip] sample {i}: image file not found on disk ({sample.image_path})")
            continue
        image = Image.open(sample.image_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        draw.rectangle(sample.bbox_xyxy, outline="red", width=3)
        label_y = max(sample.bbox_xyxy[1] - 12, 0)
        draw.text((sample.bbox_xyxy[0] + 2, label_y), sample.expression, fill="red")
        out_path = out_dir / f"{sample.dataset_name}_{sample.split}_{i}_{sample.image_id}.jpg"
        image.save(out_path)
        saved += 1
    print(f"Saved {saved} annotated image(s) to {out_dir}")


def main() -> None:
    args = parse_args()

    try:
        samples = list(
            load_refcoco(
                args.dataset,
                args.split,
                refcoco_dir=args.refcoco_dir,
                coco_images_dir=args.coco_images_dir,
                max_samples=args.num_samples,
            )
        )
    except DatasetSourceMissingError as exc:
        print(str(exc))
        sys.exit(1)
    except Exception as exc:
        print(f"Failed to load dataset '{args.dataset}' split '{args.split}': {exc}")
        sys.exit(1)

    if not samples:
        print(f"No samples found for {args.dataset}/{args.split}.")
        sys.exit(1)

    print(f"Dataset: {args.dataset}")
    print(f"Split: {args.split}")
    print(f"Loaded {len(samples)} sample(s)\n")

    for i, sample in enumerate(samples):
        bbox = tuple(round(v, 1) for v in sample.bbox_xyxy)
        print(f"[{i}] image_id={sample.image_id} expression={sample.expression!r} bbox_xyxy={bbox}")

    stats = compute_stats(samples, dataset_name=args.dataset, split=args.split)
    print("\nSummary statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats_path = args.output_dir / "refcoco_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2))
    print(f"\nWrote statistics to {stats_path}")

    if args.save_images:
        save_annotated_samples(samples, args.output_dir / "refcoco_samples")


if __name__ == "__main__":
    main()
