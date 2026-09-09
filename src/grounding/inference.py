"""Run a GroundingModel on a single GroundingSample."""
from __future__ import annotations

import time
from dataclasses import dataclass

from PIL import Image as PILImage

from data.schemas import GroundingSample
from evaluation.grounding_metrics import SampleMetrics, evaluate_sample
from grounding.base import GroundingModel, GroundingPrediction


@dataclass(frozen=True)
class InferenceResult:
    sample: GroundingSample
    predictions: list[GroundingPrediction]
    metrics: SampleMetrics


def run_inference(model: GroundingModel, sample: GroundingSample) -> InferenceResult:
    """Load the sample's image, run the model, and score predictions against GT.

    Latency covers only `model.predict` (not image I/O), matching what an
    online rover pipeline would pay per query once the image is in memory.
    """
    image = PILImage.open(sample.image_path).convert("RGB")

    start = time.perf_counter()
    predictions = model.predict(image, sample.expression)
    latency_ms = (time.perf_counter() - start) * 1000.0

    metrics = evaluate_sample(sample.bbox_xyxy, predictions, latency_ms)
    return InferenceResult(sample=sample, predictions=predictions, metrics=metrics)
