"""Metrics for evaluating open-vocabulary grounding predictions."""
from __future__ import annotations

from dataclasses import dataclass

from data.boxes import box_area, box_is_valid
from grounding.base import GroundingPrediction

BoxXYXY = tuple[float, float, float, float]


def iou_xyxy(box_a: BoxXYXY, box_b: BoxXYXY) -> float:
    """Intersection-over-union of two (x1, y1, x2, y2) boxes.

    Returns 0.0 for degenerate/invalid boxes instead of raising, since a
    model can legitimately emit a malformed box and that must count as a
    non-match rather than crash evaluation.
    """
    if not box_is_valid(box_a) or not box_is_valid(box_b):
        return 0.0

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    intersection = box_area((inter_x1, inter_y1, inter_x2, inter_y2))
    union = box_area(box_a) + box_area(box_b) - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def rank_predictions(predictions: list[GroundingPrediction]) -> list[GroundingPrediction]:
    """Sort predictions by descending confidence (stable for equal scores)."""
    return sorted(predictions, key=lambda p: p.score, reverse=True)


def top1_iou(gt_box: BoxXYXY, predictions: list[GroundingPrediction], *, assume_sorted: bool = False) -> float:
    """IoU of the "top-1" prediction against GT, or 0.0 if none.

    By default, top-1 means highest-confidence regardless of input order
    (robust to an unsorted list). Pass `assume_sorted=True` to instead trust
    `predictions[0]` as-is -- required when a caller (e.g. the spatial
    reranker) has deliberately reordered candidates by something other than
    raw confidence; re-ranking by score here would silently undo that.
    """
    if not predictions:
        return 0.0
    top = predictions[0] if assume_sorted else rank_predictions(predictions)[0]
    return iou_xyxy(gt_box, top.bbox_xyxy)


def best_iou(gt_box: BoxXYXY, predictions: list[GroundingPrediction]) -> float:
    """Highest IoU against GT across all predictions, or 0.0 if none."""
    if not predictions:
        return 0.0
    return max(iou_xyxy(gt_box, p.bbox_xyxy) for p in predictions)


def oracle_recall_at_k(
    gt_box: BoxXYXY,
    predictions: list[GroundingPrediction],
    k: int,
    *,
    threshold: float = 0.5,
) -> bool:
    """True if any of the top-k (by detector confidence) candidates hits GT.

    Separates candidate-*generation* capability (did the detector even
    produce a good box, anywhere in its top k) from candidate-*ranking*
    (did it end up in position 1). Always ranks by confidence regardless of
    any downstream reranking, since this measures the detector alone.
    """
    if not predictions:
        return False
    top_k = rank_predictions(predictions)[:k]
    return any(iou_xyxy(gt_box, p.bbox_xyxy) >= threshold for p in top_k)


def recall_at(ious: list[float], threshold: float) -> float:
    """Fraction of (per-sample) IoU values at/above `threshold`. 0.0 if empty."""
    if not ious:
        return 0.0
    return sum(1 for v in ious if v >= threshold) / len(ious)


def count_false_positives(
    gt_box: BoxXYXY,
    predictions: list[GroundingPrediction],
    *,
    iou_threshold: float = 0.5,
) -> int:
    """Number of predicted boxes that do not sufficiently overlap the GT box."""
    return sum(1 for p in predictions if iou_xyxy(gt_box, p.bbox_xyxy) < iou_threshold)


@dataclass(frozen=True)
class SampleMetrics:
    """Per-sample grounding metrics for one (image, expression) evaluation."""

    top1_iou: float
    best_iou: float
    num_predictions: int
    num_false_positives: int
    success_50: bool
    success_75: bool
    latency_ms: float


def evaluate_sample(
    gt_box: BoxXYXY,
    predictions: list[GroundingPrediction],
    latency_ms: float,
    *,
    assume_sorted: bool = False,
) -> SampleMetrics:
    """Compute all per-sample metrics for one grounding prediction.

    A model producing zero boxes is a failed sample, not an excluded one:
    its IoUs are 0.0 and both success flags are False. See `top1_iou` for
    `assume_sorted`.
    """
    t1_iou = top1_iou(gt_box, predictions, assume_sorted=assume_sorted)
    b_iou = best_iou(gt_box, predictions)
    return SampleMetrics(
        top1_iou=t1_iou,
        best_iou=b_iou,
        num_predictions=len(predictions),
        num_false_positives=count_false_positives(gt_box, predictions),
        success_50=t1_iou >= 0.5,
        success_75=t1_iou >= 0.75,
        latency_ms=latency_ms,
    )
