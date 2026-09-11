from pathlib import Path

import pytest

from data.schemas import GroundingSample
from evaluation.grounding_metrics import SampleMetrics, oracle_recall_at_k
from grounding.base import GroundingPrediction
from grounding.evaluate import (
    expression_breakdown_rows,
    improvement_rows,
    latency_breakdown,
    oracle_recall_metrics,
    ordinal_subset_metrics,
    regression_rows,
    spatial_subset_metrics,
)
from grounding.expression_parser import parse_expression
from grounding.inference import InferenceResult
from grounding.spatial_reranker import RerankingResult


def pred(bbox, score=1.0, label="obj"):
    return GroundingPrediction(bbox_xyxy=bbox, score=score, label=label)


def make_sample(image_id, expression):
    return GroundingSample(
        image_path=Path("fake.jpg"),
        image_id=image_id,
        expression=expression,
        bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
        split="val",
        dataset_name="refcoco",
    )


def make_reranked_result(
    image_id,
    expression,
    *,
    baseline_iou,
    reranked_iou,
    reranking_applied=True,
    pre_rerank=None,
    predictions=None,
    reranker_latency_ms=1.0,
    model_latency_ms=100.0,
):
    sample = make_sample(image_id, expression)
    constraints = parse_expression(expression)
    pre_rerank = pre_rerank or [pred((0.0, 0.0, 10.0, 10.0), 0.5)]
    predictions = predictions or pre_rerank

    baseline_metrics = SampleMetrics(
        top1_iou=baseline_iou, best_iou=max(baseline_iou, reranked_iou), num_predictions=len(pre_rerank),
        num_false_positives=0, success_50=baseline_iou >= 0.5, success_75=baseline_iou >= 0.75,
        latency_ms=model_latency_ms,
    )
    metrics = SampleMetrics(
        top1_iou=reranked_iou, best_iou=max(baseline_iou, reranked_iou), num_predictions=len(predictions),
        num_false_positives=0, success_50=reranked_iou >= 0.5, success_75=reranked_iou >= 0.75,
        latency_ms=model_latency_ms,
    )
    reranking_result = RerankingResult(
        original_rank=1 if reranking_applied else 0,
        new_rank=0,
        detector_confidence=pre_rerank[0].score,
        spatial_score=0.5,
        final_score=0.6,
        constraints=constraints,
        reranking_applied=reranking_applied,
        reason="spatial reranking" if reranking_applied else "unsupported expression",
    )
    return InferenceResult(
        sample=sample,
        predictions=predictions,
        metrics=metrics,
        pre_rerank_predictions=pre_rerank,
        baseline_metrics=baseline_metrics,
        reranking_result=reranking_result,
        reranker_latency_ms=reranker_latency_ms,
    )


def test_oracle_recall_at_k_true_within_topk():
    gt = (0.0, 0.0, 10.0, 10.0)
    predictions = [pred((50.0, 50.0, 60.0, 60.0), 0.9), pred((0.0, 0.0, 10.0, 10.0), 0.5)]
    assert oracle_recall_at_k(gt, predictions, k=1) is False
    assert oracle_recall_at_k(gt, predictions, k=2) is True


def test_oracle_recall_at_k_empty():
    assert oracle_recall_at_k((0, 0, 10, 10), [], k=5) is False


def test_oracle_recall_metrics_aggregate():
    results = [
        make_reranked_result(1, "left dog", baseline_iou=0.9, reranked_iou=0.9,
                              pre_rerank=[pred((0.0, 0.0, 10.0, 10.0), 0.9)]),
        make_reranked_result(2, "right dog", baseline_iou=0.0, reranked_iou=0.0,
                              pre_rerank=[pred((90.0, 90.0, 99.0, 99.0), 0.9)]),
    ]
    metrics = oracle_recall_metrics(results, ks=(1,))
    assert metrics["oracle_recall_at_1"] == pytest.approx(0.5)


def test_regression_rows_only_includes_hurt_samples():
    results = [
        make_reranked_result(1, "left dog", baseline_iou=0.9, reranked_iou=0.2),  # regressed
        make_reranked_result(2, "right dog", baseline_iou=0.2, reranked_iou=0.9),  # improved
        make_reranked_result(3, "up dog", baseline_iou=0.5, reranked_iou=0.5),  # unchanged
    ]
    rows = regression_rows(results)
    assert len(rows) == 1
    assert rows[0]["image_id"] == 1
    assert rows[0]["iou_delta"] < 0
    assert rows[0]["failure_reason"] == ""


def test_improvement_rows_sorted_descending():
    results = [
        make_reranked_result(1, "left dog", baseline_iou=0.1, reranked_iou=0.3),  # +0.2
        make_reranked_result(2, "right dog", baseline_iou=0.0, reranked_iou=0.9),  # +0.9
    ]
    rows = improvement_rows(results)
    assert [r["image_id"] for r in rows] == [2, 1]


def test_spatial_subset_metrics_groups_by_constraint():
    results = [
        make_reranked_result(1, "left dog", baseline_iou=0.2, reranked_iou=0.8),
        make_reranked_result(2, "right dog", baseline_iou=0.8, reranked_iou=0.8),
        make_reranked_result(3, "bottom right dog", baseline_iou=0.0, reranked_iou=0.9),
    ]
    subsets = spatial_subset_metrics(results)
    assert subsets["left"]["sample_count"] == 1
    assert subsets["right"]["sample_count"] == 1
    assert subsets["combined"]["sample_count"] == 1
    assert subsets["left"]["num_improved"] == 1


def test_ordinal_subset_metrics_counts_unresolvable():
    results = [
        make_reranked_result(1, "2nd duck from right", baseline_iou=0.0, reranked_iou=0.9),
        make_reranked_result(
            2, "5th duck from right", baseline_iou=0.3, reranked_iou=0.3, reranking_applied=False,
        ),
    ]
    # Force the second one's reason to look like a genuine ordinal_unresolvable fallback.
    results[1] = InferenceResult(
        sample=results[1].sample,
        predictions=results[1].predictions,
        metrics=results[1].metrics,
        pre_rerank_predictions=results[1].pre_rerank_predictions,
        baseline_metrics=results[1].baseline_metrics,
        reranking_result=RerankingResult(
            original_rank=0, new_rank=0, detector_confidence=0.3, spatial_score=None, final_score=0.3,
            constraints=results[1].reranking_result.constraints, reranking_applied=False,
            reason="ordinal_unresolvable: need 5 candidate(s), have 1",
        ),
        reranker_latency_ms=1.0,
    )
    metrics = ordinal_subset_metrics(results)
    assert metrics["resolvable_ordinal_count"] == 2
    assert metrics["unresolvable_ordinal_count"] == 1
    assert metrics["num_improved"] == 1


def test_expression_breakdown_rows_covers_all_categories():
    results = [
        make_reranked_result(1, "left dog", baseline_iou=0.2, reranked_iou=0.8),
        make_reranked_result(2, "a normal dog description", baseline_iou=0.5, reranked_iou=0.5, reranking_applied=False),
        make_reranked_result(3, "yep", baseline_iou=0.0, reranked_iou=0.0, reranking_applied=False),
    ]
    rows = expression_breakdown_rows(results)
    types = {row["expression_type"] for row in rows}
    assert {"STANDARD", "SPATIAL", "ORDINAL", "AMBIGUOUS", "UNSUPPORTED"} == types
    spatial_row = next(r for r in rows if r["expression_type"] == "SPATIAL")
    assert spatial_row["sample_count"] == 1


def test_latency_breakdown_separates_model_and_reranker_time():
    results = [
        make_reranked_result(1, "left dog", baseline_iou=0.2, reranked_iou=0.8,
                              model_latency_ms=100.0, reranker_latency_ms=2.0),
        make_reranked_result(2, "right dog", baseline_iou=0.2, reranked_iou=0.8,
                              model_latency_ms=200.0, reranker_latency_ms=4.0),
    ]
    report = latency_breakdown(results)
    assert report["model_inference"]["mean_ms"] == pytest.approx(150.0)
    assert report["spatial_reranking"]["mean_ms"] == pytest.approx(3.0)
    assert report["end_to_end"]["mean_ms"] == pytest.approx(153.0)
