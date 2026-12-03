"""Batch evaluation of a GroundingModel over a set of GroundingSamples."""
from __future__ import annotations

import statistics
from dataclasses import dataclass

from tqdm import tqdm

from data.schemas import GroundingSample
from evaluation.grounding_metrics import oracle_recall_at_k, recall_at
from grounding.base import GroundingModel
from grounding.expression_parser import ExpressionStatus, classify_expression
from grounding.inference import InferenceResult, RerankerFn, run_inference

# IoU bucket boundaries for visualization/failure-analysis selection.
GOOD_IOU_THRESHOLD = 0.75
MEDIUM_IOU_THRESHOLD = 0.25

_IOU_TIE_EPSILON = 1e-9


@dataclass(frozen=True)
class EvaluationResults:
    results: list[InferenceResult]
    metrics: dict


def run_evaluation(
    model: GroundingModel,
    samples: list[GroundingSample],
    *,
    reranker: RerankerFn | None = None,
) -> EvaluationResults:
    """Run `model` over every sample, retaining zero-detection failures.

    Passing `reranker` reorders each sample's predictions and additionally
    records baseline (pre-rerank) metrics for comparison; the returned
    `metrics` dict reflects whichever ranking is active (reranked if given),
    matching the zero-shot baseline's meaning when no reranker is passed.
    """
    results = [
        run_inference(model, sample, reranker=reranker)
        for sample in tqdm(samples, desc="Evaluating", unit="sample")
    ]
    metrics = aggregate_metrics(results, model=model)
    return EvaluationResults(results=results, metrics=metrics)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def _gpu_info(model: GroundingModel) -> dict:
    import torch

    device = getattr(model, "device", "cpu")
    info = {"device": device, "cuda_available": torch.cuda.is_available()}
    if str(device).startswith("cuda") and torch.cuda.is_available():
        index = torch.cuda.current_device()
        info["gpu_name"] = torch.cuda.get_device_name(index)
        info["gpu_total_memory_mb"] = round(torch.cuda.get_device_properties(index).total_memory / (1024 * 1024), 1)
    return info


def aggregate_metrics(results: list[InferenceResult], *, model: GroundingModel | None = None) -> dict:
    """Compute the metrics.json contents for a batch of InferenceResults."""
    n = len(results)
    top1_ious = [r.metrics.top1_iou for r in results]
    latencies = [r.metrics.latency_ms for r in results]
    num_predictions = [r.metrics.num_predictions for r in results]
    false_positives = [r.metrics.num_false_positives for r in results]

    recall_50 = recall_at(top1_ious, 0.5)
    recall_75 = recall_at(top1_ious, 0.75)

    metrics = {
        "number_samples": n,
        "mean_top1_iou": statistics.fmean(top1_ious) if top1_ious else 0.0,
        "median_top1_iou": statistics.median(top1_ious) if top1_ious else 0.0,
        "recall_at_50": recall_50,
        "recall_at_75": recall_75,
        # In this single-target REC setting, target accuracy is defined the
        # same way as Recall@0.5: did the top-1 prediction hit the GT box.
        "target_accuracy": recall_50,
        "mean_latency_ms": statistics.fmean(latencies) if latencies else 0.0,
        "median_latency_ms": statistics.median(latencies) if latencies else 0.0,
        "p95_latency_ms": _percentile(latencies, 95),
        "failed_detection_count": sum(1 for c in num_predictions if c == 0),
        "average_predictions_per_image": statistics.fmean(num_predictions) if num_predictions else 0.0,
        "mean_false_positives_per_image": statistics.fmean(false_positives) if false_positives else 0.0,
    }
    if model is not None:
        metrics["gpu_info"] = _gpu_info(model)
    return metrics


def select_visualization_examples(
    results: list[InferenceResult],
    *,
    num_good: int = 5,
    num_medium: int = 5,
    num_fail: int = 5,
) -> dict[str, list[InferenceResult]]:
    """Bucket results by top1 IoU for easy success/failure visualization."""
    good = [r for r in results if r.metrics.top1_iou >= GOOD_IOU_THRESHOLD]
    medium = [r for r in results if MEDIUM_IOU_THRESHOLD <= r.metrics.top1_iou < GOOD_IOU_THRESHOLD]
    fail = [r for r in results if r.metrics.top1_iou < MEDIUM_IOU_THRESHOLD]

    return {
        "good": sorted(good, key=lambda r: r.metrics.top1_iou, reverse=True)[:num_good],
        "medium": sorted(medium, key=lambda r: r.metrics.top1_iou, reverse=True)[:num_medium],
        "fail": sorted(fail, key=lambda r: r.metrics.top1_iou)[:num_fail],
    }


def predictions_to_rows(results: list[InferenceResult]) -> list[dict]:
    """Flatten InferenceResults into predictions.csv rows (one per sample)."""
    rows = []
    for r in results:
        sample = r.sample
        top = r.predictions[0] if r.predictions else None
        gx1, gy1, gx2, gy2 = sample.bbox_xyxy
        px1, py1, px2, py2 = top.bbox_xyxy if top else (None, None, None, None)
        rows.append(
            {
                "dataset": sample.dataset_name,
                "split": sample.split,
                "image_id": sample.image_id,
                "expression": sample.expression,
                "gt_x1": gx1,
                "gt_y1": gy1,
                "gt_x2": gx2,
                "gt_y2": gy2,
                "pred_x1": px1,
                "pred_y1": py1,
                "pred_x2": px2,
                "pred_y2": py2,
                "confidence": top.score if top else None,
                "top1_iou": r.metrics.top1_iou,
                "best_iou": r.metrics.best_iou,
                "num_predictions": r.metrics.num_predictions,
                "num_false_positives": r.metrics.num_false_positives,
                "latency_ms": r.metrics.latency_ms,
                "success_50": r.metrics.success_50,
                "success_75": r.metrics.success_75,
            }
        )
    return rows


def _fmt_box(box) -> str:
    return "[" + ", ".join(f"{v:.1f}" for v in box) + "]"


def _classify_result(delta: float) -> str:
    if delta > _IOU_TIE_EPSILON:
        return "IMPROVED"
    if delta < -_IOU_TIE_EPSILON:
        return "HURT"
    return "UNCHANGED"


def comparison_rows(results: list[InferenceResult]) -> list[dict]:
    """Per-sample baseline-vs-reranked comparison rows (comparison.csv).

    Only samples a reranker actually ran on (i.e. `run_evaluation` was
    called with `reranker=...`) produce a row.
    """
    rows = []
    for r in results:
        if r.reranking_result is None or r.baseline_metrics is None:
            continue

        rr = r.reranking_result
        baseline_top = r.pre_rerank_predictions[0] if r.pre_rerank_predictions else None
        reranked_top = r.predictions[0] if r.predictions else None
        delta = r.metrics.top1_iou - r.baseline_metrics.top1_iou

        rows.append(
            {
                "image_id": r.sample.image_id,
                "expression": r.sample.expression,
                "expression_type": classify_expression(r.sample.expression, rr.constraints).value,
                "baseline_top1_iou": r.baseline_metrics.top1_iou,
                "reranked_top1_iou": r.metrics.top1_iou,
                "iou_delta": delta,
                "baseline_selected_candidate": _fmt_box(baseline_top.bbox_xyxy) if baseline_top else None,
                "reranked_selected_candidate": _fmt_box(reranked_top.bbox_xyxy) if reranked_top else None,
                "reranker_applied": rr.reranking_applied,
                "parsed_horizontal": rr.constraints.horizontal,
                "parsed_vertical": rr.constraints.vertical,
                "parsed_ordinal": rr.constraints.ordinal,
                "parsed_ordinal_direction": rr.constraints.ordinal_direction,
                "detector_confidence": rr.detector_confidence,
                "spatial_score": rr.spatial_score,
                "final_score": rr.final_score,
                "result": _classify_result(delta),
            }
        )
    return rows


def _wrong_instance_count(results: list[InferenceResult], metric_attr: str) -> int:
    """Samples where the correct box was detected (best_iou>=0.5) but not ranked top-1."""
    count = 0
    for r in results:
        metrics = getattr(r, metric_attr)
        if metrics is not None and metrics.best_iou >= 0.5 and metrics.top1_iou < 0.5:
            count += 1
    return count


def reranker_metrics(results: list[InferenceResult]) -> dict:
    """Baseline-vs-reranker comparison metrics; empty dict if no sample used a reranker."""
    with_rerank = [r for r in results if r.reranking_result is not None and r.baseline_metrics is not None]
    if not with_rerank:
        return {}

    applied = [r for r in with_rerank if r.reranking_result.reranking_applied]
    spatial = [
        r
        for r in with_rerank
        if r.reranking_result.constraints.ordinal is None
        and (r.reranking_result.constraints.horizontal or r.reranking_result.constraints.vertical or r.reranking_result.constraints.center)
    ]
    ordinal = [r for r in with_rerank if r.reranking_result.constraints.ordinal is not None]
    ambiguous = [
        r
        for r in with_rerank
        if classify_expression(r.sample.expression, r.reranking_result.constraints) == ExpressionStatus.AMBIGUOUS
    ]

    deltas = [r.metrics.top1_iou - r.baseline_metrics.top1_iou for r in with_rerank]
    improved = sum(1 for d in deltas if d > _IOU_TIE_EPSILON)
    hurt = sum(1 for d in deltas if d < -_IOU_TIE_EPSILON)
    unchanged = len(deltas) - improved - hurt

    applied_deltas = [
        r.metrics.top1_iou - r.baseline_metrics.top1_iou for r in with_rerank if r.reranking_result.reranking_applied
    ]

    def recall_subset(subset: list[InferenceResult], threshold: float, attr: str) -> float:
        ious = [getattr(r, attr).top1_iou for r in subset]
        return recall_at(ious, threshold)

    baseline_ious = [r.baseline_metrics.top1_iou for r in with_rerank]
    reranked_ious = [r.metrics.top1_iou for r in with_rerank]

    return {
        "reranker_applied_count": len(applied),
        "spatial_expression_count": len(spatial),
        "ordinal_expression_count": len(ordinal),
        "ambiguous_expression_count": len(ambiguous),
        "reranker_improved_count": improved,
        "reranker_hurt_count": hurt,
        "reranker_unchanged_count": unchanged,
        "mean_iou_improvement_when_applied": statistics.fmean(applied_deltas) if applied_deltas else 0.0,
        "spatial_only_recall_at_50_baseline": recall_subset(spatial, 0.5, "baseline_metrics"),
        "spatial_only_recall_at_50_reranked": recall_subset(spatial, 0.5, "metrics"),
        "ordinal_only_recall_at_50_baseline": recall_subset(ordinal, 0.5, "baseline_metrics"),
        "ordinal_only_recall_at_50_reranked": recall_subset(ordinal, 0.5, "metrics"),
        "baseline_mean_top1_iou": statistics.fmean(baseline_ious),
        "reranked_mean_top1_iou": statistics.fmean(reranked_ious),
        "baseline_recall_at_50": recall_at(baseline_ious, 0.5),
        "reranked_recall_at_50": recall_at(reranked_ious, 0.5),
        "baseline_recall_at_75": recall_at(baseline_ious, 0.75),
        "reranked_recall_at_75": recall_at(reranked_ious, 0.75),
        "baseline_wrong_instance_failure_count": _wrong_instance_count(with_rerank, "baseline_metrics"),
        "reranked_wrong_instance_failure_count": _wrong_instance_count(with_rerank, "metrics"),
    }


def select_comparison_examples(
    results: list[InferenceResult],
    *,
    num_improved: int = 10,
    num_regressed: int = 10,
    num_unchanged: int = 5,
) -> dict[str, list[InferenceResult]]:
    """Bucket reranked results by IoU delta for side-by-side visualization."""
    with_rerank = [r for r in results if r.reranking_result is not None and r.baseline_metrics is not None]

    def delta(r: InferenceResult) -> float:
        return r.metrics.top1_iou - r.baseline_metrics.top1_iou

    improved = sorted((r for r in with_rerank if delta(r) > _IOU_TIE_EPSILON), key=delta, reverse=True)
    regressed = sorted((r for r in with_rerank if delta(r) < -_IOU_TIE_EPSILON), key=delta)
    unchanged = [r for r in with_rerank if abs(delta(r)) <= _IOU_TIE_EPSILON]

    return {
        "improved": improved[:num_improved],
        "regressed": regressed[:num_regressed],
        "unchanged": unchanged[:num_unchanged],
    }


# ---------------------------------------------------------------------------
# Full-split validation reporting (oracle recall, subset breakdowns,
# regression/improvement CSVs, latency isolation). None of this changes the
# reranking algorithm itself -- it only reports on it more thoroughly.
# ---------------------------------------------------------------------------


def _delta(r: InferenceResult) -> float:
    return r.metrics.top1_iou - r.baseline_metrics.top1_iou


def _with_rerank(results: list[InferenceResult]) -> list[InferenceResult]:
    return [r for r in results if r.reranking_result is not None and r.baseline_metrics is not None]


def regression_rows(results: list[InferenceResult]) -> list[dict]:
    """Samples where reranking made top1_iou worse (reranked_iou < baseline_iou)."""
    rows = []
    for r in _with_rerank(results):
        delta = _delta(r)
        if delta >= -_IOU_TIE_EPSILON:
            continue
        rr = r.reranking_result
        baseline_top = r.pre_rerank_predictions[0] if r.pre_rerank_predictions else None
        reranked_top = r.predictions[0] if r.predictions else None
        rows.append(
            {
                "image_id": r.sample.image_id,
                "expression": r.sample.expression,
                "baseline_iou": r.baseline_metrics.top1_iou,
                "reranked_iou": r.metrics.top1_iou,
                "iou_delta": delta,
                "baseline_candidate": _fmt_box(baseline_top.bbox_xyxy) if baseline_top else None,
                "reranked_candidate": _fmt_box(reranked_top.bbox_xyxy) if reranked_top else None,
                "parsed_constraints": (
                    f"h={rr.constraints.horizontal} v={rr.constraints.vertical} "
                    f"ordinal={rr.constraints.ordinal}/{rr.constraints.ordinal_direction} center={rr.constraints.center}"
                ),
                "baseline_confidence": baseline_top.score if baseline_top else None,
                "reranked_confidence": reranked_top.score if reranked_top else None,
                "spatial_score": rr.spatial_score,
                "failure_reason": "",  # filled in manually after visual review, see analysis.md
            }
        )
    rows.sort(key=lambda row: row["iou_delta"])  # most-negative (worst) first
    return rows


def improvement_rows(results: list[InferenceResult]) -> list[dict]:
    """Samples where reranking made top1_iou better, sorted by biggest gain first."""
    rows = []
    for r in _with_rerank(results):
        delta = _delta(r)
        if delta <= _IOU_TIE_EPSILON:
            continue
        rr = r.reranking_result
        baseline_top = r.pre_rerank_predictions[0] if r.pre_rerank_predictions else None
        reranked_top = r.predictions[0] if r.predictions else None
        rows.append(
            {
                "image_id": r.sample.image_id,
                "expression": r.sample.expression,
                "baseline_iou": r.baseline_metrics.top1_iou,
                "reranked_iou": r.metrics.top1_iou,
                "iou_delta": delta,
                "baseline_candidate": _fmt_box(baseline_top.bbox_xyxy) if baseline_top else None,
                "reranked_candidate": _fmt_box(reranked_top.bbox_xyxy) if reranked_top else None,
                "parsed_constraints": (
                    f"h={rr.constraints.horizontal} v={rr.constraints.vertical} "
                    f"ordinal={rr.constraints.ordinal}/{rr.constraints.ordinal_direction} center={rr.constraints.center}"
                ),
                "baseline_confidence": baseline_top.score if baseline_top else None,
                "reranked_confidence": reranked_top.score if reranked_top else None,
                "spatial_score": rr.spatial_score,
            }
        )
    rows.sort(key=lambda row: row["iou_delta"], reverse=True)
    return rows


def oracle_recall_metrics(results: list[InferenceResult], ks: tuple[int, ...] = (1, 3, 5)) -> dict:
    """Fraction of samples where any of the detector's top-k candidates hits GT.

    Uses the raw (pre-rerank, confidence-ordered) candidates -- this
    measures Grounding DINO's own candidate *generation*, independent of
    any reranking, so it can be compared against top-1 recall to tell
    generation failures apart from ranking failures.
    """
    out = {}
    for k in ks:
        hits = 0
        for r in results:
            candidates = r.pre_rerank_predictions if r.pre_rerank_predictions is not None else r.predictions
            if oracle_recall_at_k(r.sample.bbox_xyxy, candidates, k):
                hits += 1
        out[f"oracle_recall_at_{k}"] = hits / len(results) if results else 0.0
    return out


def _spatial_group(constraints) -> str | None:
    has_h = constraints.horizontal is not None
    has_v = constraints.vertical is not None
    if has_h and has_v:
        return "combined"
    if has_h:
        return constraints.horizontal
    if has_v:
        return constraints.vertical
    if constraints.center:
        return "center"
    return None


def spatial_subset_metrics(results: list[InferenceResult]) -> dict[str, dict]:
    """Per-constraint-group (left/right/top/bottom/center/combined) breakdown."""
    with_rerank = _with_rerank(results)
    groups: dict[str, list[InferenceResult]] = {}
    for r in with_rerank:
        group = _spatial_group(r.reranking_result.constraints)
        if group is None or r.reranking_result.constraints.ordinal is not None:
            continue
        groups.setdefault(group, []).append(r)

    out = {}
    for name, subset in groups.items():
        baseline_ious = [r.baseline_metrics.top1_iou for r in subset]
        reranked_ious = [r.metrics.top1_iou for r in subset]
        deltas = [_delta(r) for r in subset]
        out[name] = {
            "sample_count": len(subset),
            "baseline_recall_at_50": recall_at(baseline_ious, 0.5),
            "reranked_recall_at_50": recall_at(reranked_ious, 0.5),
            "baseline_recall_at_75": recall_at(baseline_ious, 0.75),
            "reranked_recall_at_75": recall_at(reranked_ious, 0.75),
            "mean_iou_delta": statistics.fmean(deltas) if deltas else 0.0,
            "num_improved": sum(1 for d in deltas if d > _IOU_TIE_EPSILON),
            "num_regressed": sum(1 for d in deltas if d < -_IOU_TIE_EPSILON),
        }
    return out


def ordinal_subset_metrics(results: list[InferenceResult]) -> dict:
    """Breakdown restricted to samples with a resolvable ordinal constraint."""
    with_rerank = _with_rerank(results)
    ordinal = [r for r in with_rerank if r.reranking_result.constraints.ordinal is not None]
    unresolvable = [r for r in ordinal if "ordinal_unresolvable" in r.reranking_result.reason]

    baseline_ious = [r.baseline_metrics.top1_iou for r in ordinal]
    reranked_ious = [r.metrics.top1_iou for r in ordinal]
    deltas = [_delta(r) for r in ordinal]

    return {
        "resolvable_ordinal_count": len(ordinal),
        "baseline_recall_at_50": recall_at(baseline_ious, 0.5),
        "reranked_recall_at_50": recall_at(reranked_ious, 0.5),
        "baseline_mean_iou": statistics.fmean(baseline_ious) if baseline_ious else 0.0,
        "reranked_mean_iou": statistics.fmean(reranked_ious) if reranked_ious else 0.0,
        "num_improved": sum(1 for d in deltas if d > _IOU_TIE_EPSILON),
        "num_regressed": sum(1 for d in deltas if d < -_IOU_TIE_EPSILON),
        "unresolvable_ordinal_count": len(unresolvable),
    }


def expression_breakdown_rows(results: list[InferenceResult]) -> list[dict]:
    """One row per ExpressionStatus category (STANDARD/SPATIAL/ORDINAL/AMBIGUOUS/UNSUPPORTED)."""
    with_rerank = _with_rerank(results)
    groups: dict[str, list[InferenceResult]] = {status.value: [] for status in ExpressionStatus}
    for r in with_rerank:
        status = classify_expression(r.sample.expression, r.reranking_result.constraints)
        groups[status.value].append(r)

    rows = []
    for name, subset in groups.items():
        baseline_ious = [r.baseline_metrics.top1_iou for r in subset]
        reranked_ious = [r.metrics.top1_iou for r in subset]
        rows.append(
            {
                "expression_type": name,
                "sample_count": len(subset),
                "baseline_recall_at_50": recall_at(baseline_ious, 0.5),
                "reranked_recall_at_50": recall_at(reranked_ious, 0.5),
                "baseline_mean_iou": statistics.fmean(baseline_ious) if baseline_ious else 0.0,
                "reranked_mean_iou": statistics.fmean(reranked_ious) if reranked_ious else 0.0,
            }
        )
    return rows


def latency_breakdown(results: list[InferenceResult]) -> dict:
    """Isolate Grounding DINO inference time from reranking time.

    `metrics.latency_ms` is always model-only (timed around `model.predict`
    alone, in `run_inference`); reranker latency is timed separately around
    just the reranker call. Neither includes CSV writing or visualization.
    """
    model_latencies = [r.metrics.latency_ms for r in results]
    rerank_latencies = [r.reranker_latency_ms for r in results if r.reranker_latency_ms is not None]
    total_latencies = [
        r.metrics.latency_ms + (r.reranker_latency_ms or 0.0) for r in results
    ]

    def stats(values: list[float]) -> dict:
        return {
            "p50_ms": _percentile(values, 50),
            "p95_ms": _percentile(values, 95),
            "mean_ms": statistics.fmean(values) if values else 0.0,
        }

    return {
        "model_inference": stats(model_latencies),
        "spatial_reranking": stats(rerank_latencies),
        "end_to_end": stats(total_latencies),
    }


# ---------------------------------------------------------------------------
# Three-way comparison (baseline / prior reranker run / this run, typically
# reranker v1 vs v2). Reuses the generic full-split fields on InferenceResult/RerankingResult(V2) above --
# v2-only fields (target_noun, filter_result, etc.) are read defensively
# with getattr since v1's RerankingResult doesn't have them.
# ---------------------------------------------------------------------------


def comparison_v2_rows(results: list[InferenceResult], prior_lookup: dict[tuple[int, str], dict]) -> list[dict]:
    """Per-sample baseline vs. prior run (e.g. reranker v1) vs. this run.

    `prior_lookup` maps (image_id, expression) -> that prior run's
    comparison.csv row (loaded by the caller); samples with no match get
    `day3_5_iou=None` rather than being dropped.
    """
    rows = []
    for r in _with_rerank(results):
        rr = r.reranking_result
        key = (r.sample.image_id, r.sample.expression)
        prior = prior_lookup.get(key)

        baseline_top = r.pre_rerank_predictions[0] if r.pre_rerank_predictions else None
        current_top = r.predictions[0] if r.predictions else None
        baseline_iou = r.baseline_metrics.top1_iou
        day3_75_iou = r.metrics.top1_iou
        day3_5_iou = float(prior["reranked_top1_iou"]) if prior else None

        filter_result = getattr(rr, "filter_result", None)
        target_noun = getattr(rr, "target_noun", None)
        parse_confidence = getattr(rr, "parse_confidence", None)

        rows.append(
            {
                "image_id": r.sample.image_id,
                "expression": r.sample.expression,
                "target_noun": target_noun,
                "expression_type": classify_expression(r.sample.expression, rr.constraints).value,
                "parse_confidence": parse_confidence.value if parse_confidence is not None else None,
                "baseline_iou": baseline_iou,
                "day3_5_iou": day3_5_iou,
                "day3_75_iou": day3_75_iou,
                "day3_75_delta_vs_baseline": day3_75_iou - baseline_iou,
                "day3_75_delta_vs_day3_5": (day3_75_iou - day3_5_iou) if day3_5_iou is not None else None,
                "baseline_candidate": _fmt_box(baseline_top.bbox_xyxy) if baseline_top else None,
                "day3_5_candidate": prior["reranked_selected_candidate"] if prior else None,
                "day3_75_candidate": _fmt_box(current_top.bbox_xyxy) if current_top else None,
                "filter_applied": filter_result.filter_applied if filter_result else None,
                "filter_fallback": filter_result.filter_fallback if filter_result else None,
                "num_candidates_before_filter": getattr(rr, "candidate_count_before_filter", None),
                "num_candidates_after_filter": getattr(rr, "candidate_count_after_filter", None),
                "center_mode": getattr(rr, "center_mode", None),
                "subregion_suppression_applied": bool(getattr(rr, "subregion_suppressed_indices", [])),
                "reranker_applied": rr.reranking_applied,
                "reranker_override_margin": getattr(rr, "override_margin", None),
                "result_vs_day3_5": (
                    _classify_result(day3_75_iou - day3_5_iou) if day3_5_iou is not None else None
                ),
            }
        )
    return rows


def _classify_fix(result: InferenceResult) -> str:
    """Best-guess (not certain) label for which v2 mechanism stopped a regression."""
    from grounding.expression_parser import parse_expression as parse_expression_v1

    rr = result.reranking_result
    filter_result = getattr(rr, "filter_result", None)
    if filter_result is not None and filter_result.filter_applied:
        return "semantic filtering"
    if getattr(rr, "subregion_suppressed_indices", None):
        return "sub-region suppression"
    if rr.constraints.center:
        return "cluster-relative center"
    v1_constraints = parse_expression_v1(result.sample.expression)
    if not v1_constraints.supported and rr.constraints.supported:
        return "vocabulary expansion"
    if getattr(rr, "margin_met", None) is False:
        return "override margin"
    return "other"


def fixed_regressions_rows(
    results: list[InferenceResult],
    prior_regressed_keys: set[tuple[int, str]],
) -> list[dict]:
    """Prior-run (e.g. reranker v1) regressions that are no longer regressions here."""
    rows = []
    for r in _with_rerank(results):
        key = (r.sample.image_id, r.sample.expression)
        if key not in prior_regressed_keys:
            continue
        delta_vs_baseline = _delta(r)
        if delta_vs_baseline < -_IOU_TIE_EPSILON:
            continue  # still a regression here too -- not fixed
        rows.append(
            {
                "image_id": r.sample.image_id,
                "expression": r.sample.expression,
                "baseline_iou": r.baseline_metrics.top1_iou,
                "day3_75_iou": r.metrics.top1_iou,
                "fix_category": _classify_fix(r),
            }
        )
    return rows
