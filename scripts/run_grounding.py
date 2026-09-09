#!/usr/bin/env python
"""Ground a single RefCOCO referring expression with a pretrained model.

Example:
    python scripts/run_grounding.py --dataset refcoco --split val --index 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from common.errors import DatasetSourceMissingError  # noqa: E402
from data.refcoco import available_datasets, load_refcoco  # noqa: E402
from evaluation.grounding_metrics import iou_xyxy, rank_predictions  # noqa: E402
from grounding.grounding_dino import DEFAULT_CHECKPOINT, GroundingDINOModel  # noqa: E402
from grounding.inference import run_inference  # noqa: E402
from grounding.visualization import save_grounding_visualization  # noqa: E402
from PIL import Image  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=available_datasets(), default="refcoco")
    parser.add_argument("--split", default="val")
    parser.add_argument("--index", type=int, default=0, help="Index of the sample within the split")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default=None, help="'cuda' or 'cpu'; default: cuda if available")
    parser.add_argument("--confidence-threshold", type=float, default=0.3)
    parser.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "outputs" / "grounding" / "samples")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        samples = list(load_refcoco(args.dataset, args.split, max_samples=args.index + 1))
    except DatasetSourceMissingError as exc:
        print(str(exc))
        sys.exit(1)

    if args.index >= len(samples):
        print(f"Only {len(samples)} sample(s) available for {args.dataset}/{args.split}; index {args.index} out of range.")
        sys.exit(1)

    sample = samples[args.index]

    print(f"Dataset: {args.dataset}")
    print(f"Split: {args.split}")
    print()
    print("Expression:")
    print(f'  "{sample.expression}"')

    model = GroundingDINOModel(
        args.checkpoint,
        device=args.device,
        confidence_threshold=args.confidence_threshold,
    )
    result = run_inference(model, sample)

    gt = tuple(round(v, 1) for v in sample.bbox_xyxy)
    print()
    print("Ground Truth:")
    print(f"  {list(gt)}")

    print()
    print("Predictions:")
    ranked = rank_predictions(result.predictions)
    if not ranked:
        print("  (none)")
    for i, pred in enumerate(ranked, start=1):
        box = tuple(round(v, 1) for v in pred.bbox_xyxy)
        iou = iou_xyxy(sample.bbox_xyxy, pred.bbox_xyxy)
        print(f"\n{i}:")
        print(f"  bbox = {list(box)}")
        print(f"  score = {pred.score:.2f}")
        print(f"  IoU = {iou:.2f}")

    print()
    print(f"Best IoU: {result.metrics.best_iou:.2f}")

    image = Image.open(sample.image_path).convert("RGB")
    out_path = args.output_dir / f"{sample.image_id}.png"
    save_grounding_visualization(
        image,
        expression=sample.expression,
        gt_box=sample.bbox_xyxy,
        predictions=result.predictions,
        out_path=out_path,
    )
    print(f"\nSaved visualization to {out_path}")


if __name__ == "__main__":
    main()
