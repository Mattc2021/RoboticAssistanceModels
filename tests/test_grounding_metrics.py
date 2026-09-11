import pytest

from evaluation.grounding_metrics import (
    best_iou,
    count_false_positives,
    evaluate_sample,
    iou_xyxy,
    rank_predictions,
    recall_at,
    top1_iou,
)
from grounding.base import GroundingPrediction


def pred(bbox, score=1.0, label="obj"):
    return GroundingPrediction(bbox_xyxy=bbox, score=score, label=label)


def test_iou_identical_boxes():
    box = (10.0, 10.0, 50.0, 60.0)
    assert iou_xyxy(box, box) == pytest.approx(1.0)


def test_iou_non_overlapping_boxes():
    a = (0.0, 0.0, 10.0, 10.0)
    b = (20.0, 20.0, 30.0, 30.0)
    assert iou_xyxy(a, b) == 0.0


def test_iou_partial_overlap():
    a = (0.0, 0.0, 10.0, 10.0)
    b = (5.0, 5.0, 15.0, 15.0)
    # intersection = 5x5 = 25, union = 100 + 100 - 25 = 175
    assert iou_xyxy(a, b) == pytest.approx(25.0 / 175.0)


@pytest.mark.parametrize(
    "bad_box",
    [
        (10.0, 0.0, 5.0, 10.0),  # x2 < x1
        (0.0, 0.0, 0.0, 10.0),  # zero width
        (-1.0, 0.0, 10.0, 10.0),  # negative coordinate
    ],
)
def test_iou_invalid_boxes_return_zero(bad_box):
    good_box = (0.0, 0.0, 10.0, 10.0)
    assert iou_xyxy(bad_box, good_box) == 0.0
    assert iou_xyxy(good_box, bad_box) == 0.0


def test_best_iou_and_top1_iou_empty_predictions():
    gt = (0.0, 0.0, 10.0, 10.0)
    assert best_iou(gt, []) == 0.0
    assert top1_iou(gt, []) == 0.0


def test_top1_iou_uses_highest_confidence_prediction():
    gt = (0.0, 0.0, 10.0, 10.0)
    predictions = [
        pred((0.0, 0.0, 10.0, 10.0), score=0.4),  # perfect match, but lower score
        pred((20.0, 20.0, 30.0, 30.0), score=0.9),  # no overlap, but top confidence
    ]
    assert top1_iou(gt, predictions) == 0.0
    assert best_iou(gt, predictions) == pytest.approx(1.0)


def test_rank_predictions_sorts_by_descending_score():
    predictions = [pred((0, 0, 1, 1), score=0.2), pred((0, 0, 1, 1), score=0.9), pred((0, 0, 1, 1), score=0.5)]
    ranked = rank_predictions(predictions)
    assert [p.score for p in ranked] == [0.9, 0.5, 0.2]


def test_recall_at_50():
    ious = [0.8, 0.6, 0.4, 0.9]
    assert recall_at(ious, 0.5) == pytest.approx(0.75)


def test_recall_at_75():
    ious = [0.8, 0.6, 0.4, 0.9]
    assert recall_at(ious, 0.75) == pytest.approx(0.5)


def test_recall_at_empty_list():
    assert recall_at([], 0.5) == 0.0


def test_count_false_positives():
    gt = (0.0, 0.0, 10.0, 10.0)
    predictions = [
        pred((0.0, 0.0, 10.0, 10.0), score=0.9),  # matches GT
        pred((50.0, 50.0, 60.0, 60.0), score=0.5),  # false positive
        pred((51.0, 51.0, 61.0, 61.0), score=0.4),  # false positive
    ]
    assert count_false_positives(gt, predictions) == 2


def test_evaluate_sample_zero_detections_is_a_recorded_failure():
    gt = (0.0, 0.0, 10.0, 10.0)
    metrics = evaluate_sample(gt, [], latency_ms=12.5)

    assert metrics.num_predictions == 0
    assert metrics.top1_iou == 0.0
    assert metrics.best_iou == 0.0
    assert metrics.success_50 is False
    assert metrics.success_75 is False
    assert metrics.latency_ms == 12.5


def test_evaluate_sample_successful_detection():
    gt = (0.0, 0.0, 10.0, 10.0)
    predictions = [pred((0.0, 0.0, 10.0, 10.0), score=0.9)]
    metrics = evaluate_sample(gt, predictions, latency_ms=8.0)

    assert metrics.success_50 is True
    assert metrics.success_75 is True
    assert metrics.num_false_positives == 0


def test_top1_iou_assume_sorted_trusts_given_order():
    # Regression test: a reranker that reorders candidates by something
    # other than confidence must have that order respected, not silently
    # overridden by re-sorting on raw confidence.
    gt = (0.0, 0.0, 10.0, 10.0)
    predictions = [
        pred((0.0, 0.0, 10.0, 10.0), score=0.4),  # reranked to #1, perfect match
        pred((20.0, 20.0, 30.0, 30.0), score=0.9),  # highest confidence, no overlap
    ]
    assert top1_iou(gt, predictions, assume_sorted=False) == 0.0  # default: still confidence-ranked
    assert top1_iou(gt, predictions, assume_sorted=True) == pytest.approx(1.0)

    metrics = evaluate_sample(gt, predictions, latency_ms=5.0, assume_sorted=True)
    assert metrics.top1_iou == pytest.approx(1.0)
    assert metrics.success_50 is True
