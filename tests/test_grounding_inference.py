from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data.schemas import GroundingSample
from grounding.base import GroundingModel, GroundingPrediction
from grounding.inference import run_inference
from grounding.spatial_reranker import SpatialReranker


class _FakeModel(GroundingModel):
    """Returns two fixed candidates regardless of input, confidence-sorted
    like the real GroundingDINOModel does."""

    def __init__(self, predictions):
        self.predictions = predictions

    def predict(self, image, text):
        return self.predictions


def _make_sample(tmp_path: Path, bbox) -> GroundingSample:
    image_path = tmp_path / "img.jpg"
    Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8)).save(image_path)
    return GroundingSample(
        image_path=image_path,
        image_id=1,
        expression="right woman",
        bbox_xyxy=bbox,
        split="val",
        dataset_name="refcoco",
    )


def test_run_inference_without_reranker_matches_day2_behavior(tmp_path):
    predictions = [
        GroundingPrediction(bbox_xyxy=(0.0, 0.0, 10.0, 10.0), score=0.9, label="woman"),
        GroundingPrediction(bbox_xyxy=(180.0, 0.0, 190.0, 10.0), score=0.41, label="woman"),
    ]
    # GT matches the *second* (correct-side) candidate.
    sample = _make_sample(tmp_path, bbox=(180.0, 0.0, 190.0, 10.0))
    model = _FakeModel(predictions)

    result = run_inference(model, sample)

    assert result.metrics.top1_iou == 0.0  # highest confidence (wrong box) wins, as in the zero-shot baseline
    assert result.reranking_result is None
    assert result.baseline_metrics is None


def test_run_inference_with_reranker_actually_changes_the_scored_metrics(tmp_path):
    """End-to-end regression test for the bug where the reranker's reordering
    was silently discarded because metrics computation re-sorted by raw
    confidence internally. If this regresses, reranker_applied_count in a
    real run stays >0 but iou deltas stay exactly 0 for every sample."""
    predictions = [
        GroundingPrediction(bbox_xyxy=(0.0, 0.0, 10.0, 10.0), score=0.9, label="woman"),
        GroundingPrediction(bbox_xyxy=(180.0, 0.0, 190.0, 10.0), score=0.41, label="woman"),
    ]
    sample = _make_sample(tmp_path, bbox=(180.0, 0.0, 190.0, 10.0))
    model = _FakeModel(predictions)
    reranker = SpatialReranker(confidence_weight=0.4, spatial_weight=0.6)

    result = run_inference(model, sample, reranker=reranker)

    assert result.baseline_metrics.top1_iou == 0.0
    assert result.reranking_result.reranking_applied is True
    assert result.metrics.top1_iou == pytest.approx(1.0)
