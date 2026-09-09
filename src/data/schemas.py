"""Core data schemas for visual grounding datasets."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from data.boxes import box_is_valid


@dataclass(frozen=True)
class GroundingSample:
    """A single (image, referring expression, box) grounding example."""

    image_path: Path | None
    image_id: int
    expression: str
    bbox_xyxy: tuple[float, float, float, float]
    split: str
    dataset_name: str

    def __post_init__(self) -> None:
        if self.image_path is not None and not isinstance(self.image_path, Path):
            object.__setattr__(self, "image_path", Path(self.image_path))

        if not isinstance(self.expression, str) or not self.expression.strip():
            raise ValueError("GroundingSample.expression must be a non-empty string")

        if len(self.bbox_xyxy) != 4:
            raise ValueError(f"bbox_xyxy must have exactly 4 values, got {self.bbox_xyxy!r}")

        if not box_is_valid(self.bbox_xyxy):
            raise ValueError(f"GroundingSample has an invalid bbox_xyxy: {self.bbox_xyxy!r}")

        if not self.split:
            raise ValueError("GroundingSample.split must be a non-empty string")

        if not self.dataset_name:
            raise ValueError("GroundingSample.dataset_name must be a non-empty string")
