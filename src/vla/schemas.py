"""Canonical, LeRobot-independent rover VLA data contract.

This is OUR schema; `src/vla/lerobot_adapter.py` is the only place that
translates a RoverEpisode into LeRobot's data conventions. Every future
data source (Habitat sim, teleoperation, a classical-navigation expert)
converts into a RoverEpisode first; LeRobot is a training-framework detail
downstream of that, not our application's core data model.

Revised for the actual rover hardware (see configs/hardware.yaml): the
rover carries two Waveshare IMX219 cameras (front_left, front_right) and no
depth sensor, so depth has been removed from this schema entirely rather
than kept as an always-nullable field -- there is nothing to make
optional. front_left is the primary VLA camera; front_right is recorded on
every observation (each with its own independent timestamp -- never assume
`front_left.timestamp_s == front_right.timestamp_s`) but is only consumed
by later, explicitly multi-camera experiments, not by the V1 LeRobot
adapter. The RPLIDAR C1 and IMU are navigation/hardware-owned and never
appear here -- see src/vla/hardware.py.

Frozen dataclasses (RoverTask, RoverEpisodeMetadata) raise in
`__post_init__` for structurally invalid values -- fail fast at
construction time, the same "never silently repair" philosophy as Day 5's
dataset schemas. RoverState/RoverAction/CameraObservation/RoverObservation/
RoverStep/RoverEpisode are plain (mutable) dataclasses, but still validate
their inputs at construction. Dataset-level checks that need to accumulate
a report instead of raising (missing media, non-monotonic timestamps,
out-of-bounds actions) live in `src/vla/validation.py`.

Units and sign conventions (frozen -- do not change without bumping
ROVER_EPISODE_SCHEMA_VERSION):
    x_m, y_m               meters, map/world frame
    yaw_rad                radians; 0 faces +x; positive = counterclockwise
                            (right-hand rule about +z, i.e. a left turn)
    linear_velocity_mps    meters/second; positive = forward, negative = reverse
    angular_velocity_radps radians/second; positive = counterclockwise/left,
                            negative = clockwise/right
    timestamp_s             seconds, monotonic from episode start (0.0 at the
                            first step) -- never a wall-clock/absolute date;
                            an original absolute timestamp may be kept
                            separately as provenance metadata if needed later
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

ROVER_EPISODE_SCHEMA_VERSION = "1.0"

STATE_FIELDS = ("x_m", "y_m", "yaw_rad", "linear_velocity_mps", "angular_velocity_radps")
ACTION_FIELDS = ("linear_velocity_mps", "angular_velocity_radps")

VALID_SOURCES = ("simulation", "teleop", "classical_navigation", "synthetic_fixture")

PRIMARY_CAMERA = "front_left"
SECONDARY_CAMERA = "front_right"


def _require_finite(label: str, *values: float) -> None:
    for v in values:
        if not math.isfinite(v):
            raise ValueError(f"{label} must be finite, got {values!r}")


@dataclass(frozen=True)
class RoverTask:
    """The natural-language instruction for an episode, stored verbatim.

    Not parsed here -- expression parsing (as in src/grounding/) is the
    modular pipeline's job, not the VLA dataset layer's.
    """

    instruction: str

    def __post_init__(self) -> None:
        if not isinstance(self.instruction, str) or not self.instruction.strip():
            raise ValueError("RoverTask.instruction must be a non-empty string")


@dataclass
class RoverState:
    """Minimal platform-independent state: s_t = [x, y, yaw, v, omega]."""

    x_m: float
    y_m: float
    yaw_rad: float
    linear_velocity_mps: float
    angular_velocity_radps: float

    def __post_init__(self) -> None:
        _require_finite("RoverState", *self.as_vector())

    def as_vector(self) -> tuple[float, float, float, float, float]:
        return (self.x_m, self.y_m, self.yaw_rad, self.linear_velocity_mps, self.angular_velocity_radps)


@dataclass
class RoverAction:
    """The learned action space: a_t = [v_t, omega_t]. Nothing lower-level
    (PWM, per-wheel voltage, motor duty cycle) is allowed into this contract.
    """

    linear_velocity_mps: float
    angular_velocity_radps: float

    def __post_init__(self) -> None:
        _require_finite("RoverAction", *self.as_vector())

    def as_vector(self) -> tuple[float, float]:
        return (self.linear_velocity_mps, self.angular_velocity_radps)


@dataclass
class CameraObservation:
    """One camera's frame at one moment. `image_path` is a media reference
    (per Day 5's convention) -- never an embedded array in the persisted
    form. Each camera carries its own timestamp; two cameras on the same
    RoverObservation are NOT assumed to be hardware-synchronized."""

    image_path: str
    timestamp_s: float

    def __post_init__(self) -> None:
        if not self.image_path:
            raise ValueError("CameraObservation.image_path must be non-empty")
        _require_finite("CameraObservation.timestamp_s", self.timestamp_s)


@dataclass
class RoverObservation:
    """A single timestep's observation. `front_left` is required (it is the
    primary VLA camera -- see configs/hardware.yaml); `front_right` is
    recorded when available but is not required and is ignored by the V1
    LeRobot adapter. No depth, no LiDAR, no SLAM pose, no Grounding DINO
    output -- see this module's docstring for why."""

    timestamp_s: float
    front_left: CameraObservation
    state: RoverState
    front_right: Optional[CameraObservation] = None

    def __post_init__(self) -> None:
        _require_finite("RoverObservation.timestamp_s", self.timestamp_s)


@dataclass
class RoverStep:
    """observation_t -> action_t: the expert action taken in response to
    that exact observation. No separate top-level timestamp -- use
    `step.observation.timestamp_s`, the single source of truth for when
    this step occurred."""

    observation: RoverObservation
    action: RoverAction


@dataclass(frozen=True)
class RoverEpisodeMetadata:
    """Provenance and generalization-analysis fields. Fields not yet
    available for a given source are left None -- never fabricated."""

    episode_id: str
    source: str
    source_run: Optional[str] = None
    source_version: Optional[str] = None
    source_commit: Optional[str] = None
    environment_id: Optional[str] = None
    object_category: Optional[str] = None
    object_instance_id: Optional[str] = None
    start_configuration_id: Optional[str] = None
    target_configuration_id: Optional[str] = None
    success: Optional[bool] = None
    failure_reason: Optional[str] = None
    lighting_condition: Optional[str] = None
    occlusion_condition: Optional[str] = None
    operator: Optional[str] = None
    schema_version: str = ROVER_EPISODE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.episode_id:
            raise ValueError("RoverEpisodeMetadata.episode_id must be non-empty")
        if self.source not in VALID_SOURCES:
            raise ValueError(f"source must be one of {VALID_SOURCES}, got {self.source!r}")


@dataclass
class RoverEpisode:
    """One demonstration: a task, its steps in temporal order, and metadata."""

    episode_id: str
    task: RoverTask
    steps: list[RoverStep]
    metadata: RoverEpisodeMetadata

    def __post_init__(self) -> None:
        if not self.episode_id:
            raise ValueError("RoverEpisode.episode_id must be non-empty")
        if self.metadata.episode_id != self.episode_id:
            raise ValueError(
                f"episode_id mismatch: RoverEpisode={self.episode_id!r} "
                f"metadata={self.metadata.episode_id!r}"
            )
