"""Batch evaluation of a GroundingModel over a set of GroundingSamples."""
from __future__ import annotations

import statistics
from dataclasses import dataclass

from data.schemas import GroundingSample
from evaluation.grounding_metrics import recall_at
from grounding.base import GroundingModel
from grounding.inference import InferenceResult, run_inference

# IoU bucket boundaries for visualization/failure-analysis selection.
GOOD_IOU_THRESHOLD = 0.75
MEDIUM_IOU_THRESHOLD = 0.25


@dataclass(frozen=True)
class EvaluationResults:
    results: list[InferenceResult]
    metrics: dict


def run_evaluation(model: GroundingModel, samples: list[GroundingSample]) -> EvaluationResults:
    """Run `model` over every sample, retaining zero-detection failures."""
    results = [run_inference(model, sample) for sample in samples]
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
