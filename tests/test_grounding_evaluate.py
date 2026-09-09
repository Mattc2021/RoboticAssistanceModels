from pathlib import Path

import pytest

from data.schemas import GroundingSample
from evaluation.grounding_metrics import SampleMetrics
from grounding.base import GroundingPrediction
from grounding.evaluate import aggregate_metrics, predictions_to_rows, select_visualization_examples
from grounding.inference import InferenceResult


def make_sample(image_id=1, expression="a red car"):
    return GroundingSample(
        image_path=Path("fake.jpg"),
        image_id=image_id,
        expression=expression,
        bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
        split="val",
        dataset_name="refcoco",
    )


def make_result(image_id, top1_iou, *, num_predictions=1, latency_ms=10.0):
    sample = make_sample(image_id=image_id)
    predictions = (
        [GroundingPrediction(bbox_xyxy=(0.0, 0.0, 10.0, 10.0), score=0.9, label="car")]
        if num_predictions > 0
        else []
    )
    metrics = SampleMetrics(
        top1_iou=top1_iou,
        best_iou=top1_iou,
        num_predictions=num_predictions,
        num_false_positives=0,
        success_50=top1_iou >= 0.5,
        success_75=top1_iou >= 0.75,
        latency_ms=latency_ms,
    )
    return InferenceResult(sample=sample, predictions=predictions, metrics=metrics)


def test_aggregate_metrics_basic():
    results = [make_result(1, 0.9), make_result(2, 0.6), make_result(3, 0.1, num_predictions=0)]
    metrics = aggregate_metrics(results)

    assert metrics["number_samples"] == 3
    assert metrics["failed_detection_count"] == 1
    assert metrics["recall_at_50"] == pytest.approx(2 / 3)
    assert metrics["recall_at_75"] == pytest.approx(1 / 3)
    assert metrics["target_accuracy"] == metrics["recall_at_50"]


def test_aggregate_metrics_empty_results():
    metrics = aggregate_metrics([])
    assert metrics["number_samples"] == 0
    assert metrics["mean_top1_iou"] == 0.0
    assert metrics["recall_at_50"] == 0.0


def test_select_visualization_examples_buckets_by_iou():
    results = [
        make_result(1, 0.9),   # good
        make_result(2, 0.5),   # medium
        make_result(3, 0.1),   # fail
        make_result(4, 0.0, num_predictions=0),  # fail (no detection)
    ]
    buckets = select_visualization_examples(results, num_good=5, num_medium=5, num_fail=5)

    assert [r.sample.image_id for r in buckets["good"]] == [1]
    assert [r.sample.image_id for r in buckets["medium"]] == [2]
    assert sorted(r.sample.image_id for r in buckets["fail"]) == [3, 4]


def test_select_visualization_examples_respects_limits():
    results = [make_result(i, 0.9) for i in range(10)]
    buckets = select_visualization_examples(results, num_good=3, num_medium=3, num_fail=3)
    assert len(buckets["good"]) == 3


def test_predictions_to_rows_includes_gt_and_prediction_columns():
    rows = predictions_to_rows([make_result(1, 0.85)])
    row = rows[0]
    assert row["image_id"] == 1
    assert row["dataset"] == "refcoco"
    assert row["top1_iou"] == 0.85
    assert row["pred_x1"] == 0.0
    assert row["success_50"] is True


def test_predictions_to_rows_handles_zero_detections():
    rows = predictions_to_rows([make_result(1, 0.0, num_predictions=0)])
    row = rows[0]
    assert row["pred_x1"] is None
    assert row["confidence"] is None
    assert row["num_predictions"] == 0
