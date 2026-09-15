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


# ---------------------------------------------------------------------------
# Day 5: persistent, serialization-oriented dataset records.
#
# GroundingSample above is the *runtime* representation used while a model
# is actually running (Day 1-4.75) -- it is untouched by the below. These
# are the *curated dataset* representations that scripts/promote_session.py
# writes to datasets/custom/{grounding,tracking}/, deliberately kept
# separate so a future schema change here never has to touch the perception
# code that's already earned its stability through the existing test suite.
# ---------------------------------------------------------------------------

DATASET_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class GroundingSampleRecord:
    """A curated still-image grounding sample, promoted from some experiment."""

    sample_id: str

    image_path: str | None
    prompt: str

    bbox_xyxy: tuple[float, float, float, float] | None

    image_width: int | None
    image_height: int | None

    target_category: str | None = None
    attributes: list[str] | None = None

    num_competing_objects: int | None = None

    source_type: str = ""
    source_run: str = ""
    source_frame_id: int | None = None

    outcome: str | None = None
    failure_type: str | None = None

    split: str | None = None

    schema_version: str = DATASET_SCHEMA_VERSION


@dataclass(frozen=True)
class TrackingSequenceRecord:
    """One target_id's worth of frames within one live_grounding.py session."""

    sequence_id: str
    session_id: str
    target_id: int

    prompt: str

    start_frame: int
    end_frame: int

    frame_count: int
    duration_seconds: float

    target_category: str | None = None

    environment_id: str | None = None
    object_instance_id: str | None = None

    contains_occlusion: bool = False
    contains_camera_motion: bool = False
    contains_target_motion: bool = False

    acquisition_success: bool = False
    reacquisition_attempted: bool = False
    reacquisition_success: bool | None = None

    identity_switch_count: int = 0

    source_session: str = ""

    split: str | None = None

    schema_version: str = DATASET_SCHEMA_VERSION


@dataclass(frozen=True)
class TrackingFrameRecord:
    """One frame within a TrackingSequenceRecord."""

    sequence_id: str
    frame_id: int
    timestamp: float
    image_path: str | None

    target_id: int
    prompt: str

    bbox_xyxy: tuple[float, float, float, float] | None
    bbox_source: str

    target_visible: bool
    tracker_success: bool

    detector_confidence: float | None
    reranker_score: float | None

    dino_called: bool
    semantic_verification: bool

    reacquisition_attempt: bool
    reacquisition_success: bool

    identity_switch: bool

    bbox_jitter: float | None

    schema_version: str = DATASET_SCHEMA_VERSION
