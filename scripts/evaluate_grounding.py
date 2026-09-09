#!/usr/bin/env python
"""Evaluate a pretrained grounding model over a RefCOCO split.

Example:
    python scripts/evaluate_grounding.py --dataset refcoco --split val --limit 100
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from common.errors import DatasetSourceMissingError  # noqa: E402
from data.refcoco import available_datasets, load_refcoco  # noqa: E402
from grounding.evaluate import predictions_to_rows, run_evaluation, select_visualization_examples  # noqa: E402
from grounding.grounding_dino import DEFAULT_CHECKPOINT, GroundingDINOModel  # noqa: E402
from grounding.visualization import save_grounding_visualization  # noqa: E402
from PIL import Image  # noqa: E402

PREDICTIONS_FIELDS = [
    "dataset", "split", "image_id", "expression",
    "gt_x1", "gt_y1", "gt_x2", "gt_y2",
    "pred_x1", "pred_y1", "pred_x2", "pred_y2",
    "confidence", "top1_iou", "best_iou", "num_predictions",
    "num_false_positives", "latency_ms", "success_50", "success_75",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=available_datasets(), default="refcoco")
    parser.add_argument("--split", default="val")
    parser.add_argument("--limit", type=int, default=100, help="Number of samples to evaluate")
    parser.add_argument("--device", default=None, help="'cuda' or 'cpu'; default: cuda if available")
    parser.add_argument("--confidence-threshold", type=float, default=0.3)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-visualizations", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-visualizations", type=int, default=5, help="Examples saved per good/medium/fail bucket")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-root", type=Path, default=_REPO_ROOT / "outputs" / "grounding")
    return parser.parse_args()


def sample_split(dataset: str, split: str, limit: int, seed: int) -> list:
    all_samples = list(load_refcoco(dataset, split))
    if limit is not None and limit < len(all_samples):
        return random.Random(seed).sample(all_samples, limit)
    return all_samples


def main() -> None:
    args = parse_args()

    try:
        samples = sample_split(args.dataset, args.split, args.limit, args.seed)
    except DatasetSourceMissingError as exc:
        print(str(exc))
        sys.exit(1)

    if not samples:
        print(f"No samples found for {args.dataset}/{args.split}.")
        sys.exit(1)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"{args.dataset}_{args.split}_n{len(samples)}_{timestamp}"
    run_dir = args.output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Run: {run_name}")
    print(f"Dataset: {args.dataset}  Split: {args.split}  Samples: {len(samples)}")

    model = GroundingDINOModel(
        args.checkpoint,
        device=args.device,
        confidence_threshold=args.confidence_threshold,
    )
    print(f"Model: {args.checkpoint}  Device: {model.device}")

    evaluation = run_evaluation(model, samples)

    config = {
        "dataset": args.dataset,
        "split": args.split,
        "limit": args.limit,
        "num_samples": len(samples),
        "seed": args.seed,
        "checkpoint": args.checkpoint,
        "device": model.device,
        "confidence_threshold": args.confidence_threshold,
        "run_name": run_name,
        "timestamp_utc": timestamp,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    (run_dir / "metrics.json").write_text(json.dumps(evaluation.metrics, indent=2))

    with (run_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PREDICTIONS_FIELDS)
        writer.writeheader()
        writer.writerows(predictions_to_rows(evaluation.results))

    print("\nMetrics:")
    for key, value in evaluation.metrics.items():
        print(f"  {key}: {value}")

    if args.save_visualizations:
        samples_dir = run_dir / "samples"
        buckets = select_visualization_examples(
            evaluation.results,
            num_good=args.num_visualizations,
            num_medium=args.num_visualizations,
            num_fail=args.num_visualizations,
        )
        saved = 0
        for bucket_name, bucket_results in buckets.items():
            for rank, result in enumerate(bucket_results, start=1):
                image = Image.open(result.sample.image_path).convert("RGB")
                out_path = samples_dir / f"{bucket_name}_{rank:02d}_{result.sample.image_id}.png"
                save_grounding_visualization(
                    image,
                    expression=result.sample.expression,
                    gt_box=result.sample.bbox_xyxy,
                    predictions=result.predictions,
                    out_path=out_path,
                )
                saved += 1
        print(f"\nSaved {saved} visualization(s) to {samples_dir}")

    print(f"\nWrote config.json, metrics.json, predictions.csv to {run_dir}")


if __name__ == "__main__":
    main()
