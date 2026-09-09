"""Generic open-vocabulary grounding interface.

The rest of the application depends on `GroundingModel`, never on a
specific backend (Grounding DINO, OWL-ViT, Florence, ...), so backends can
be swapped without touching inference/evaluation code.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from PIL.Image import Image


@dataclass(frozen=True)
class GroundingPrediction:
    """One predicted (box, confidence, phrase) triple for a grounding query."""

    bbox_xyxy: tuple[float, float, float, float]
    score: float
    label: str


class GroundingModel(ABC):
    """A model that grounds a free-form text expression in an image."""

    @abstractmethod
    def predict(self, image: Image, text: str) -> list[GroundingPrediction]:
        """Return zero or more candidate boxes for `text` in `image`.

        Boxes are in absolute image pixel coordinates (x1, y1, x2, y2).
        Predictions are sorted by descending confidence. An empty list means
        no detection above the model's confidence threshold.
        """
        raise NotImplementedError
