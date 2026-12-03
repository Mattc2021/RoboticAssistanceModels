"""Run a GroundingModel on a single GroundingSample."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from PIL import Image as PILImage

from data.schemas import GroundingSample
from evaluation.grounding_metrics import SampleMetrics, evaluate_sample
from grounding.base import GroundingModel, GroundingPrediction
from grounding.spatial_reranker import RerankingResult

RerankerFn = Callable[..., tuple[list[GroundingPrediction], RerankingResult]]


@dataclass(frozen=True)
class InferenceResult:
    sample: GroundingSample
    predictions: list[GroundingPrediction]
    metrics: SampleMetrics
    pre_rerank_predictions: list[GroundingPrediction] | None = None
    baseline_metrics: SampleMetrics | None = None
    reranking_result: RerankingResult | None = None
    reranker_latency_ms: float | None = None


def run_inference(
    model: GroundingModel,
    sample: GroundingSample,
    *,
    reranker: RerankerFn | None = None,
) -> InferenceResult:
    """Load the sample's image, run the model, and score predictions against GT.

    Latency covers only `model.predict` (not image I/O), matching what an
    online rover pipeline would pay per query once the image is in memory.

    When `reranker` is given, it reorders the detector's raw predictions
    before scoring; both the raw (baseline) and reranked metrics are kept so
    the two can be compared sample-by-sample. Passing no reranker reproduces
    the zero-shot baseline exactly.
    """
    image = PILImage.open(sample.image_path).convert("RGB")

    start = time.perf_counter()
    raw_predictions = model.predict(image, sample.expression)
    latency_ms = (time.perf_counter() - start) * 1000.0

    if reranker is None:
        metrics = evaluate_sample(sample.bbox_xyxy, raw_predictions, latency_ms)
        return InferenceResult(sample=sample, predictions=raw_predictions, metrics=metrics)

    baseline_metrics = evaluate_sample(sample.bbox_xyxy, raw_predictions, latency_ms)

    rerank_start = time.perf_counter()
    predictions, reranking_result = reranker(
        raw_predictions, sample.expression, image_width=image.width, image_height=image.height
    )
    reranker_latency_ms = (time.perf_counter() - rerank_start) * 1000.0

    # The reranker has already decided the final order; re-ranking by raw
    # confidence here (the default) would silently discard that decision.
    metrics = evaluate_sample(sample.bbox_xyxy, predictions, latency_ms, assume_sorted=True)

    return InferenceResult(
        sample=sample,
        predictions=predictions,
        metrics=metrics,
        pre_rerank_predictions=raw_predictions,
        baseline_metrics=baseline_metrics,
        reranking_result=reranking_result,
        reranker_latency_ms=reranker_latency_ms,
    )
