"""Grounding DINO adapter (zero-shot, no fine-tuning).

Uses the Hugging Face `transformers` port of Grounding DINO rather than the
original IDEA-Research/GroundingDINO repo, which requires compiling a
custom CUDA extension -- an unnecessary build-tooling dependency (and a
Windows headache) for a model we are only running zero-shot, not training.
"""
from __future__ import annotations

import torch
from PIL.Image import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from grounding.base import GroundingModel, GroundingPrediction

DEFAULT_CHECKPOINT = "IDEA-Research/grounding-dino-tiny"


def _resolve_device(device: str | None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _normalize_prompt(text: str) -> str:
    """Grounding DINO expects lowercased text ending in a period."""
    text = text.strip().lower()
    if not text.endswith("."):
        text += "."
    return text


def _format_predictions(
    boxes: list[list[float]],
    scores: list[float],
    labels: list[str],
) -> list[GroundingPrediction]:
    """Build sorted GroundingPredictions from parallel box/score/label lists."""
    predictions = [
        GroundingPrediction(
            bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
            score=float(score),
            label=label,
        )
        for (x1, y1, x2, y2), score, label in zip(boxes, scores, labels)
    ]
    predictions.sort(key=lambda p: p.score, reverse=True)
    return predictions


class GroundingDINOModel(GroundingModel):
    """Zero-shot Grounding DINO, loaded once and reused across calls."""

    def __init__(
        self,
        checkpoint: str = DEFAULT_CHECKPOINT,
        *,
        device: str | None = None,
        confidence_threshold: float = 0.3,
        text_threshold: float = 0.25,
    ) -> None:
        self.checkpoint = checkpoint
        self.device = _resolve_device(device)
        self.confidence_threshold = confidence_threshold
        self.text_threshold = text_threshold

        self.processor = AutoProcessor.from_pretrained(checkpoint)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(checkpoint)
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, image: Image, text: str) -> list[GroundingPrediction]:
        prompt = _normalize_prompt(text)
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)

        width, height = image.size
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            threshold=self.confidence_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[(height, width)],
        )[0]

        return _format_predictions(
            results["boxes"].tolist(),
            results["scores"].tolist(),
            results["text_labels"],
        )
