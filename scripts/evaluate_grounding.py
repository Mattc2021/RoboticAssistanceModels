#!/usr/bin/env python
"""Evaluate a pretrained grounding model over a RefCOCO split.

Example (Day 2, zero-shot baseline):
    python scripts/evaluate_grounding.py --dataset refcoco --split val --limit 100

Example (Day 3, spatial/ordinal reranker vs. that same baseline):
    python scripts/evaluate_grounding.py --dataset refcoco --split val --reranker spatial \\
        --same-samples-from outputs/grounding/refcoco_val_n100_20260909_213002/predictions.csv

Example (Day 3.75, v2 reranker vs. the full-split Day 3.5 run):
    python scripts/evaluate_grounding.py --dataset refcoco --split val --reranker spatial_v2 \\
        --compare-with-run outputs/grounding/refcoco_val_full_spatial_reranker_20260911_021347
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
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
    _percentile,
    comparison_rows,
    comparison_v2_rows,
    expression_breakdown_rows,
    fixed_regressions_rows,
    improvement_rows,
    latency_breakdown,
    oracle_recall_metrics,
    ordinal_subset_metrics,
    predictions_to_rows,
    regression_rows,
    reranker_metrics,
    run_evaluation,
    select_comparison_examples,
    select_visualization_examples,
    spatial_subset_metrics,
)
from grounding.expression_parser import parse_expression, parse_expression_v2  # noqa: E402
from grounding.grounding_dino import DEFAULT_CHECKPOINT, GroundingDINOModel  # noqa: E402
from grounding.spatial_reranker import DEFAULT_CONFIDENCE_WEIGHT, DEFAULT_SPATIAL_WEIGHT, SpatialReranker  # noqa: E402
from grounding.spatial_reranker_v2 import (  # noqa: E402
    DEFAULT_CENTER_MODE,
    DEFAULT_MIN_OVERRIDE_MARGIN,
    SpatialRerankerV2,
)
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

REGRESSION_FIELDS = [
    "image_id", "expression", "baseline_iou", "reranked_iou", "iou_delta",
    "baseline_candidate", "reranked_candidate", "parsed_constraints",
    "baseline_confidence", "reranked_confidence", "spatial_score", "failure_reason",
]

IMPROVEMENT_FIELDS = [
    "image_id", "expression", "baseline_iou", "reranked_iou", "iou_delta",
    "baseline_candidate", "reranked_candidate", "parsed_constraints",
    "baseline_confidence", "reranked_confidence", "spatial_score",
]

EXPRESSION_BREAKDOWN_FIELDS = [
    "expression_type", "sample_count",
    "baseline_recall_at_50", "reranked_recall_at_50",
    "baseline_mean_iou", "reranked_mean_iou",
]

COMPARISON_V2_FIELDS = [
    "image_id", "expression", "target_noun", "expression_type", "parse_confidence",
    "baseline_iou", "day3_5_iou", "day3_75_iou",
    "day3_75_delta_vs_baseline", "day3_75_delta_vs_day3_5",
    "baseline_candidate", "day3_5_candidate", "day3_75_candidate",
    "filter_applied", "filter_fallback",
    "num_candidates_before_filter", "num_candidates_after_filter",
    "center_mode", "subregion_suppression_applied",
    "reranker_applied", "reranker_override_margin", "result_vs_day3_5",
]

FIXED_REGRESSIONS_FIELDS = ["image_id", "expression", "baseline_iou", "day3_75_iou", "fix_category"]

MAX_REGRESSION_VISUALIZATIONS = 50
MAX_IMPROVEMENT_VISUALIZATIONS = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=available_datasets(), default="refcoco")
    parser.add_argument("--split", default="val")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Number of samples to evaluate (random subset). Omit to evaluate the full split.",
    )
    parser.add_argument("--device", default=None, help="'cuda' or 'cpu'; default: cuda if available")
    parser.add_argument("--confidence-threshold", type=float, default=0.3)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-visualizations", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-visualizations", type=int, default=5, help="Examples saved per good/medium/fail bucket")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-root", type=Path, default=_REPO_ROOT / "outputs" / "grounding")

    parser.add_argument("--reranker", choices=["none", "spatial", "spatial_v2"], default="none")
    parser.add_argument(
        "--reranker-config",
        type=Path,
        default=_REPO_ROOT / "configs" / "grounding.yaml",
        help="YAML file with grounding.reranker.* (v1) and grounding.reranker_v2.* (v2) settings",
    )
    parser.add_argument("--confidence-weight", type=float, default=None, help="Overrides --reranker-config (frozen at 0.4 for the primary v2 run)")
    parser.add_argument("--spatial-weight", type=float, default=None, help="Overrides --reranker-config (frozen at 0.6 for the primary v2 run)")
    parser.add_argument(
        "--same-samples-from",
        type=Path,
        default=None,
        help="A prior run's predictions.csv; re-evaluate exactly its (image_id, expression) rows",
    )

    # Day 3.75 (--reranker spatial_v2) only:
    parser.add_argument("--min-override-margin", type=float, default=None, help="Overrides --reranker-config")
    parser.add_argument("--ordinal-reranking-enabled", action=argparse.BooleanOptionalAction, default=None, help="Overrides --reranker-config; off by default")
    parser.add_argument("--center-mode", choices=["cluster_2d", "horizontal_cluster"], default=None, help="Overrides --reranker-config")
    parser.add_argument("--enable-candidate-filter", action=argparse.BooleanOptionalAction, default=None, help="Overrides --reranker-config")
    parser.add_argument("--enable-subregion-suppression", action=argparse.BooleanOptionalAction, default=None, help="Overrides --reranker-config")
    parser.add_argument(
        "--compare-with-run",
        type=Path,
        default=None,
        help="A prior reranker run's directory (must contain comparison.csv/regressions.csv); "
        "enables comparison_v2.csv and fixed_regressions.csv",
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


def load_v2_config(config_path: Path | None, args: argparse.Namespace) -> dict:
    cfg_values = {
        "min_override_margin": DEFAULT_MIN_OVERRIDE_MARGIN,
        "ordinal_reranking_enabled": False,
        "center_mode": DEFAULT_CENTER_MODE,
        "enable_candidate_filter": True,
        "enable_subregion_suppression": True,
    }
    if config_path and config_path.is_file():
        data = yaml.safe_load(config_path.read_text()) or {}
        cfg = ((data.get("grounding") or {}).get("reranker_v2")) or {}
        for key in cfg_values:
            if key in cfg:
                cfg_values[key] = cfg[key]

    if args.min_override_margin is not None:
        cfg_values["min_override_margin"] = args.min_override_margin
    if args.ordinal_reranking_enabled is not None:
        cfg_values["ordinal_reranking_enabled"] = args.ordinal_reranking_enabled
    if args.center_mode is not None:
        cfg_values["center_mode"] = args.center_mode
    if args.enable_candidate_filter is not None:
        cfg_values["enable_candidate_filter"] = args.enable_candidate_filter
    if args.enable_subregion_suppression is not None:
        cfg_values["enable_subregion_suppression"] = args.enable_subregion_suppression

    weights = load_reranker_weights(config_path, args.confidence_weight, args.spatial_weight)
    cfg_values.update(weights)
    return cfg_values


def sample_split(dataset: str, split: str, limit: int | None, seed: int) -> list:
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


def load_prior_comparison(run_dir: Path) -> dict[tuple[int, str], dict]:
    """Load a prior reranker run's comparison.csv into a (image_id, expression) -> row lookup."""
    path = run_dir / "comparison.csv"
    lookup: dict[tuple[int, str], dict] = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lookup[(int(row["image_id"]), row["expression"])] = row
    return lookup


def load_prior_regressed_keys(run_dir: Path) -> set[tuple[int, str]]:
    """Load a prior reranker run's regressions.csv (or *_v2 variant) as a key set."""
    path = run_dir / "regressions.csv"
    if not path.is_file():
        path = run_dir / "regressions_v2.csv"
    keys: set[tuple[int, str]] = set()
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            keys.add((int(row["image_id"]), row["expression"]))
    return keys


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

    is_reranking = args.reranker in ("spatial", "spatial_v2")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = {"spatial": "spatial_reranker", "spatial_v2": "spatial_reranker_v2"}.get(args.reranker)
    size_label = "full" if args.limit is None and args.same_samples_from is None else f"n{len(samples)}"
    default_name = f"{args.dataset}_{args.split}_{size_label}" + (f"_{suffix}" if suffix else "") + f"_{timestamp}"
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
    v2_config = None
    if args.reranker == "spatial":
        weights = load_reranker_weights(args.reranker_config, args.confidence_weight, args.spatial_weight)
        reranker = SpatialReranker(**weights)
        print(f"Reranker: spatial  confidence_weight={weights['confidence_weight']}  spatial_weight={weights['spatial_weight']}")
    elif args.reranker == "spatial_v2":
        v2_config = load_v2_config(args.reranker_config, args)
        reranker = SpatialRerankerV2(**v2_config)
        print(f"Reranker: spatial_v2  {v2_config}")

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
        "reranker_v2_config": v2_config,
        "same_samples_from": str(args.same_samples_from) if args.same_samples_from else None,
        "compare_with_run": str(args.compare_with_run) if args.compare_with_run else None,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    metrics = dict(evaluation.metrics)
    metrics.update(reranker_metrics(evaluation.results))
    if is_reranking:
        metrics["spatial_subset"] = spatial_subset_metrics(evaluation.results)
        metrics["ordinal_subset"] = ordinal_subset_metrics(evaluation.results)
        applied = metrics.get("reranker_applied_count", 0)
        hurt = metrics.get("reranker_hurt_count", 0)
        metrics["regression_rate"] = (hurt / applied) if applied else 0.0
        metrics["improvement_rate"] = (metrics.get("reranker_improved_count", 0) / applied) if applied else 0.0
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    with (run_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PREDICTIONS_FIELDS)
        writer.writeheader()
        writer.writerows(predictions_to_rows(evaluation.results))

    reg_rows = []
    if is_reranking:
        rows = comparison_rows(evaluation.results)
        with (run_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COMPARISON_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

        reg_rows = regression_rows(evaluation.results)
        regressions_filename = "regressions_v2.csv" if args.reranker == "spatial_v2" else "regressions.csv"
        with (run_dir / regressions_filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=REGRESSION_FIELDS)
            writer.writeheader()
            writer.writerows(reg_rows)

        imp_rows = improvement_rows(evaluation.results)
        with (run_dir / "improvements.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=IMPROVEMENT_FIELDS)
            writer.writeheader()
            writer.writerows(imp_rows)

        with (run_dir / "expression_breakdown.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=EXPRESSION_BREAKDOWN_FIELDS)
            writer.writeheader()
            writer.writerows(expression_breakdown_rows(evaluation.results))

        (run_dir / "oracle_recall.json").write_text(json.dumps(oracle_recall_metrics(evaluation.results), indent=2))

        # Expression parsing is a pure, side-effect-free function -- timing
        # it again here in isolation is safe and doesn't touch the frozen
        # reranking algorithm; it's the only way to separate "parsing" time
        # from "geometry + scoring" time within the reranker call.
        parse_fn = parse_expression_v2 if args.reranker == "spatial_v2" else parse_expression
        parse_latencies = []
        for sample in samples:
            t0 = time.perf_counter()
            parse_fn(sample.expression)
            parse_latencies.append((time.perf_counter() - t0) * 1000.0)

        latency_report = latency_breakdown(evaluation.results)
        latency_report["expression_parsing"] = {
            "p50_ms": _percentile(parse_latencies, 50),
            "p95_ms": _percentile(parse_latencies, 95),
            "mean_ms": statistics.fmean(parse_latencies) if parse_latencies else 0.0,
        }
        (run_dir / "latency.json").write_text(json.dumps(latency_report, indent=2))

    if args.reranker == "spatial_v2" and args.compare_with_run is not None:
        prior_lookup = load_prior_comparison(args.compare_with_run)
        v2_rows = comparison_v2_rows(evaluation.results, prior_lookup)
        with (run_dir / "comparison_v2.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COMPARISON_V2_FIELDS)
            writer.writeheader()
            writer.writerows(v2_rows)

        prior_regressed_keys = load_prior_regressed_keys(args.compare_with_run)
        fixed_rows = fixed_regressions_rows(evaluation.results, prior_regressed_keys)
        with (run_dir / "fixed_regressions.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIXED_REGRESSIONS_FIELDS)
            writer.writeheader()
            writer.writerows(fixed_rows)

        print(f"\nFixed {len(fixed_rows)}/{len(prior_regressed_keys)} regressions from {args.compare_with_run.name}")

    print("\nMetrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")

    if args.save_visualizations:
        samples_dir = run_dir / "samples"
        saved = 0

        if is_reranking:
            num_regressed_to_save = min(len(reg_rows), MAX_REGRESSION_VISUALIZATIONS)
            buckets = select_comparison_examples(
                evaluation.results,
                num_improved=MAX_IMPROVEMENT_VISUALIZATIONS,
                num_regressed=num_regressed_to_save,
                num_unchanged=0,
            )
            viz_dir = run_dir / "visualizations"
            folder_by_bucket = {"improved": viz_dir / "improvements", "regressed": viz_dir / "regressions"}
            for bucket_name, bucket_results in buckets.items():
                if bucket_name not in folder_by_bucket:
                    continue
                out_dir = folder_by_bucket[bucket_name]
                for rank, result in enumerate(bucket_results, start=1):
                    image = Image.open(result.sample.image_path).convert("RGB")
                    rr = result.reranking_result
                    baseline_box = result.pre_rerank_predictions[0].bbox_xyxy if result.pre_rerank_predictions else None
                    reranked_box = result.predictions[0].bbox_xyxy if result.predictions else None
                    constraints_summary = (
                        f"h={rr.constraints.horizontal} v={rr.constraints.vertical} "
                        f"ordinal={rr.constraints.ordinal}/{rr.constraints.ordinal_direction} center={rr.constraints.center}"
                    )
                    out_path = out_dir / f"{rank:03d}_{result.sample.image_id}.png"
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
            samples_dir = viz_dir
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

    written = "config.json, metrics.json, predictions.csv"
    if is_reranking:
        written += ", comparison.csv, regressions(_v2).csv, improvements.csv, expression_breakdown.csv, oracle_recall.json, latency.json"
    if args.reranker == "spatial_v2" and args.compare_with_run is not None:
        written += ", comparison_v2.csv, fixed_regressions.csv"
    print(f"\nWrote {written} to {run_dir}")


if __name__ == "__main__":
    main()
