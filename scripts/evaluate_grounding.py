#!/usr/bin/env python
"""Evaluate a pretrained grounding model over a RefCOCO split.

Example (Day 2, zero-shot baseline):
    python scripts/evaluate_grounding.py --dataset refcoco --split val --limit 100

Example (Day 3, spatial/ordinal reranker vs. that same baseline):
    python scripts/evaluate_grounding.py --dataset refcoco --split val --reranker spatial \\
        --same-samples-from outputs/grounding/refcoco_val_n100_20260909_213002/predictions.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from common.errors import DatasetSourceMissingError  # noqa: E402
from data.refcoco import available_datasets, load_refcoco  # noqa: E402
from grounding.evaluate import (  # noqa: E402
    comparison_rows,
    predictions_to_rows,
    reranker_metrics,
    run_evaluation,
    select_comparison_examples,
    select_visualization_examples,
)
from grounding.grounding_dino import DEFAULT_CHECKPOINT, GroundingDINOModel  # noqa: E402
from grounding.spatial_reranker import DEFAULT_CONFIDENCE_WEIGHT, DEFAULT_SPATIAL_WEIGHT, SpatialReranker  # noqa: E402
from grounding.visualization import save_comparison_visualization, save_grounding_visualization  # noqa: E402
from PIL import Image  # noqa: E402

PREDICTIONS_FIELDS = [
    "dataset", "split", "image_id", "expression",
    "gt_x1", "gt_y1", "gt_x2", "gt_y2",
    "pred_x1", "pred_y1", "pred_x2", "pred_y2",
    "confidence", "top1_iou", "best_iou", "num_predictions",
    "num_false_positives", "latency_ms", "success_50", "success_75",
]

COMPARISON_FIELDS = [
    "image_id", "expression", "expression_type",
    "baseline_top1_iou", "reranked_top1_iou", "iou_delta",
    "baseline_selected_candidate", "reranked_selected_candidate", "reranker_applied",
    "parsed_horizontal", "parsed_vertical", "parsed_ordinal", "parsed_ordinal_direction",
    "detector_confidence", "spatial_score", "final_score", "result",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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

    parser.add_argument("--reranker", choices=["none", "spatial"], default="none")
    parser.add_argument(
        "--reranker-config",
        type=Path,
        default=_REPO_ROOT / "configs" / "grounding.yaml",
        help="YAML file with grounding.reranker.{enabled,confidence_weight,spatial_weight}",
    )
    parser.add_argument("--confidence-weight", type=float, default=None, help="Overrides --reranker-config")
    parser.add_argument("--spatial-weight", type=float, default=None, help="Overrides --reranker-config")
    parser.add_argument(
        "--same-samples-from",
        type=Path,
        default=None,
        help="A prior run's predictions.csv; re-evaluate exactly its (image_id, expression) rows",
    )
    return parser.parse_args()


def load_reranker_weights(config_path: Path | None, cli_confidence: float | None, cli_spatial: float | None) -> dict:
    weights = {"confidence_weight": DEFAULT_CONFIDENCE_WEIGHT, "spatial_weight": DEFAULT_SPATIAL_WEIGHT}
    if config_path and config_path.is_file():
        data = yaml.safe_load(config_path.read_text()) or {}
        cfg = ((data.get("grounding") or {}).get("reranker")) or {}
        weights["confidence_weight"] = cfg.get("confidence_weight", weights["confidence_weight"])
        weights["spatial_weight"] = cfg.get("spatial_weight", weights["spatial_weight"])
    if cli_confidence is not None:
        weights["confidence_weight"] = cli_confidence
    if cli_spatial is not None:
        weights["spatial_weight"] = cli_spatial
    return weights


def sample_split(dataset: str, split: str, limit: int, seed: int) -> list:
    all_samples = list(load_refcoco(dataset, split))
    if limit is not None and limit < len(all_samples):
        return random.Random(seed).sample(all_samples, limit)
    return all_samples


def load_samples_from_predictions_csv(path: Path, dataset: str, split: str) -> list:
    """Reconstruct the exact sample set from a prior run's predictions.csv.

    Matches on (image_id, expression), which uniquely identifies a RefCOCO
    ref+sentence pair within one dataset/split -- this is how the Day 3
    reranker is evaluated on identically the same examples as the Day 2
    baseline it's being compared against.
    """
    wanted = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            wanted.append((int(row["image_id"]), row["expression"]))

    by_key = {}
    for sample in load_refcoco(dataset, split):
        by_key.setdefault((sample.image_id, sample.expression), sample)

    ordered, missing = [], 0
    for key in wanted:
        sample = by_key.get(key)
        if sample is not None:
            ordered.append(sample)
        else:
            missing += 1

    if missing:
        print(f"Warning: {missing} sample(s) from {path} could not be matched in the current {dataset}/{split} data.")
    return ordered


def main() -> None:
    args = parse_args()

    try:
        if args.same_samples_from is not None:
            samples = load_samples_from_predictions_csv(args.same_samples_from, args.dataset, args.split)
        else:
            samples = sample_split(args.dataset, args.split, args.limit, args.seed)
    except DatasetSourceMissingError as exc:
        print(str(exc))
        sys.exit(1)

    if not samples:
        print(f"No samples found for {args.dataset}/{args.split}.")
        sys.exit(1)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = "spatial_reranker" if args.reranker == "spatial" else None
    default_name = f"{args.dataset}_{args.split}_n{len(samples)}" + (f"_{suffix}" if suffix else "") + f"_{timestamp}"
    run_name = args.run_name or default_name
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

    reranker = None
    weights = None
    if args.reranker == "spatial":
        weights = load_reranker_weights(args.reranker_config, args.confidence_weight, args.spatial_weight)
        reranker = SpatialReranker(**weights)
        print(f"Reranker: spatial  confidence_weight={weights['confidence_weight']}  spatial_weight={weights['spatial_weight']}")

    evaluation = run_evaluation(model, samples, reranker=reranker)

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
        "reranker": args.reranker,
        "reranker_weights": weights,
        "same_samples_from": str(args.same_samples_from) if args.same_samples_from else None,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    metrics = dict(evaluation.metrics)
    metrics.update(reranker_metrics(evaluation.results))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    with (run_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PREDICTIONS_FIELDS)
        writer.writeheader()
        writer.writerows(predictions_to_rows(evaluation.results))

    if args.reranker == "spatial":
        rows = comparison_rows(evaluation.results)
        with (run_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COMPARISON_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    print("\nMetrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")

    if args.save_visualizations:
        samples_dir = run_dir / "samples"
        saved = 0

        if args.reranker == "spatial":
            buckets = select_comparison_examples(
                evaluation.results,
                num_improved=max(args.num_visualizations, 10),
                num_regressed=max(args.num_visualizations, 10),
                num_unchanged=min(args.num_visualizations, 5),
            )
            for bucket_name, bucket_results in buckets.items():
                for rank, result in enumerate(bucket_results, start=1):
                    image = Image.open(result.sample.image_path).convert("RGB")
                    rr = result.reranking_result
                    baseline_box = result.pre_rerank_predictions[0].bbox_xyxy if result.pre_rerank_predictions else None
                    reranked_box = result.predictions[0].bbox_xyxy if result.predictions else None
                    constraints_summary = (
                        f"h={rr.constraints.horizontal} v={rr.constraints.vertical} "
                        f"ordinal={rr.constraints.ordinal}/{rr.constraints.ordinal_direction} center={rr.constraints.center}"
                    )
                    out_path = samples_dir / f"{bucket_name}_{rank:02d}_{result.sample.image_id}.png"
                    save_comparison_visualization(
                        image,
                        expression=result.sample.expression,
                        gt_box=result.sample.bbox_xyxy,
                        baseline_box=baseline_box,
                        reranked_box=reranked_box,
                        baseline_iou=result.baseline_metrics.top1_iou,
                        reranked_iou=result.metrics.top1_iou,
                        constraints_summary=constraints_summary,
                        out_path=out_path,
                    )
                    saved += 1
        else:
            buckets = select_visualization_examples(
                evaluation.results,
                num_good=args.num_visualizations,
                num_medium=args.num_visualizations,
                num_fail=args.num_visualizations,
            )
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

    written = "config.json, metrics.json, predictions.csv" + (", comparison.csv" if args.reranker == "spatial" else "")
    print(f"\nWrote {written} to {run_dir}")


if __name__ == "__main__":
    main()
