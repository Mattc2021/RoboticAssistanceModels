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
    x_m, y_m                 meters, map/world frame
    yaw_rad                  radians; 0 faces +x; positive = counterclockwise
                             (right-hand rule about +z, i.e. a left turn)
    linear_velocity_mps      meters/second; positive = forward, negative = reverse
    angular_velocity_radps   radians/second; positive = counterclockwise/left,
                             negative = clockwise/right
    left_wheel_velocity_mps  meters/second; positive = wheel motion that drives
                             the rover forward, negative = backward
    right_wheel_velocity_mps meters/second; same canonical sign convention as
                             the left wheel (positive = forward). If a physical
                             motor is wired/mounted inverted, the hardware
                             adapter below this schema must normalize it --
                             this contract never carries a raw, unnormalized sign.
    timestamp_s               seconds, monotonic from episode start (0.0 at the
                             first step) -- never a wall-clock/absolute date;
                             an original absolute timestamp may be kept
                             separately as provenance metadata if needed later

Schema 2.0 (historical/experimental): the learned action is RoverAction =
[left_wheel_velocity_mps, right_wheel_velocity_mps], in meters/second.
The currently observed physical ROS2 command interface is body-space Twist
(/cmd_vel); therefore a verified hardware/control adapter must translate
between canonical wheel m/s and the rover's actual command interface. Nothing
below the canonical boundary (ODrive turns/second, PWM, current, torque) is
exposed here. No such adapter was ever built, so schema 2.0 was never used to
promote real physical data; it is kept, not deleted, for historical fixtures
and tests. Schema 1.0 (historical/simulation): the action is
LegacyVelocityAction = [linear_velocity_mps, angular_velocity_radps].

Schema 3.0 (current physical rover contract): first hardware integration
showed what the rover actually exposes over ROS2 -- raw per-wheel ODrive
telemetry (encoder counts, position/velocity in turns), and a body-space
Twist command (the same /cmd_vel_joy interface already consumed downstream
by the motor-driver node). It does NOT expose x_m/y_m/yaw_rad (no
localization), wheel velocity in m/s (no gear ratio/wheel diameter/wheel
track is confirmed -- see src/vla/teleop/ros2_sources.py's TODO(HARDWARE)),
or a verified controller-accepted command stream. Schema 3.0 reflects that
reality rather than fabricating fields schema 1.0/2.0 assumed:
    - canonical state is PhysicalRoverState (the six raw ODrive fields);
    - the action is LegacyVelocityAction, REUSED verbatim (same field names,
      types, and sign convention as schema 1.0) rather than duplicated,
      because schema 3.0's command is the identical body-space Twist
      quantity -- the design intent is that SmolVLA learns to output the
      same command the rover already consumes directly, with no
      wheel-m/s or geometry conversion anywhere in this pipeline;
    - the model-facing state subset defaults to just
      [left_velocity_turns_s, right_velocity_turns_s] (see
      DEFAULT_MODEL_STATE_FIELDS_BY_SCHEMA) -- raw turns/second, never
      converted to m/s.
Schema 1.0/2.0 are kept exactly as they were (historical/legacy contracts,
never redefined or reinterpreted); episodes of different schema versions
are never mixed in one training dataset.

SUPERSEDED DESIGN DECISION: an earlier revision of this schema defined
RoverAction as [left_motor_torque_nm, right_motor_torque_nm] (newton-meters).
The rover builder clarified that the motor-control software works in wheel
velocity, not torque, and that the motor-driver node (not the VLA/dataset
layer) owns the velocity -> turns/second -> ODrive conversion. That torque
design was never used for a real training run; it is recorded here, not
erased, because the Day 6.5/teleop-collection history in docs/vla.md and
docs/teleop_collection.md references it. Schema 2.0's own wheel-m/s design
was itself superseded by schema 3.0 for the same reason: first real
hardware integration showed the rover does not expose that interface either.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Union

ROVER_EPISODE_SCHEMA_VERSION = "2.0"
LEGACY_VELOCITY_SCHEMA_VERSION = "1.0"
PHYSICAL_TELEOP_SCHEMA_VERSION = "3.0"
SUPPORTED_SCHEMA_VERSIONS = (
    LEGACY_VELOCITY_SCHEMA_VERSION, ROVER_EPISODE_SCHEMA_VERSION, PHYSICAL_TELEOP_SCHEMA_VERSION,
)

STATE_FIELDS = ("x_m", "y_m", "yaw_rad", "linear_velocity_mps", "angular_velocity_radps")
PHYSICAL_STATE_FIELDS = (
    "left_encoder_count", "right_encoder_count",
    "left_position_turns", "right_position_turns",
    "left_velocity_turns_s", "right_velocity_turns_s",
)
ACTION_FIELDS = ("left_wheel_velocity_mps", "right_wheel_velocity_mps")
LEGACY_VELOCITY_ACTION_FIELDS = ("linear_velocity_mps", "angular_velocity_radps")

STATE_FIELDS_BY_SCHEMA = {
    LEGACY_VELOCITY_SCHEMA_VERSION: STATE_FIELDS,
    ROVER_EPISODE_SCHEMA_VERSION: STATE_FIELDS,
    PHYSICAL_TELEOP_SCHEMA_VERSION: PHYSICAL_STATE_FIELDS,
}
# Schema 3.0's model-facing default (Phase 6/7): a small subset of the canonical
# physical state, raw turns/second, never converted to m/s. Schema 1.0/2.0's default
# here is the FULL canonical state -- this is WriterConfig's own pre-existing default
# (previously hardcoded as `state_fields: tuple[str, ...] = STATE_FIELDS`), kept
# byte-identical; only schema 3.0 gets a reduced default.
DEFAULT_MODEL_STATE_FIELDS_BY_SCHEMA = {
    LEGACY_VELOCITY_SCHEMA_VERSION: STATE_FIELDS,
    ROVER_EPISODE_SCHEMA_VERSION: STATE_FIELDS,
    PHYSICAL_TELEOP_SCHEMA_VERSION: ("left_velocity_turns_s", "right_velocity_turns_s"),
}
ACTION_FIELDS_BY_SCHEMA = {
    LEGACY_VELOCITY_SCHEMA_VERSION: LEGACY_VELOCITY_ACTION_FIELDS,
    ROVER_EPISODE_SCHEMA_VERSION: ACTION_FIELDS,
    # Reused verbatim, not duplicated -- see the module docstring's Schema 3.0 section.
    PHYSICAL_TELEOP_SCHEMA_VERSION: LEGACY_VELOCITY_ACTION_FIELDS,
}

ACTION_SOURCES = ("controller_accepted", "operator_requested")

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


# TODO(HARDWARE): The physical source of every RoverState field below is unconfirmed on the
# real rover -- this applies to schema 1.0/2.0 only. x_m/y_m/yaw_rad need a localization source
# (not yet chosen -- navigation-owned, never fabricated here); linear/angular velocity need
# either odometry or a kinematic estimate from the two wheel velocities (wheelbase-dependent,
# not yet implemented). None of these are invented: schema 1.0/2.0 promotion keeps rejecting an
# episode that is missing any of the five, per Day 6.5's strict RoverState contract, until the
# hardware team confirms what the rover actually reports. Schema 3.0 (current physical contract)
# does not have this problem -- see PhysicalRoverState below, which records exactly the raw
# telemetry the rover actually publishes, nothing derived or assumed.
@dataclass
class RoverState:
    """Schema 1.0/2.0 state: s_t = [x, y, yaw, v, omega]. Historical/legacy --
    see PhysicalRoverState for the current physical (schema 3.0) state."""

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
class PhysicalRoverState:
    """Schema 3.0 canonical state: the six raw ODrive telemetry fields the
    rover actually publishes over ROS2 (src/vla/teleop/ros2_sources.py),
    recorded verbatim. No localization (x_m/y_m/yaw_rad), no wheel velocity
    in m/s -- those require hardware inputs (a localization source; gear
    ratio/wheel diameter) that are not yet confirmed. Encoder counts and
    position/velocity in turns are exactly what the rover reports; nothing
    here is derived or fabricated."""

    left_encoder_count: float
    right_encoder_count: float
    left_position_turns: float
    right_position_turns: float
    left_velocity_turns_s: float
    right_velocity_turns_s: float

    def __post_init__(self) -> None:
        _require_finite("PhysicalRoverState", *self.as_vector())

    def as_vector(self) -> tuple[float, float, float, float, float, float]:
        return (
            self.left_encoder_count, self.right_encoder_count,
            self.left_position_turns, self.right_position_turns,
            self.left_velocity_turns_s, self.right_velocity_turns_s,
        )


@dataclass
class RoverAction:
    """Schema 2.0 action: a_t = [left_wheel_velocity_mps, right_wheel_velocity_mps]
    in meters/second. The real rover currently exposes body-space Twist at
    /cmd_vel, so a verified adapter may be required between this canonical
    action and the motor-driver interface. Turns/second, PWM, current, and
    torque remain below this contract and are never emitted by the VLA.
    """

    left_wheel_velocity_mps: float
    right_wheel_velocity_mps: float

    def __post_init__(self) -> None:
        _require_finite("RoverAction", *self.as_vector())

    def as_vector(self) -> tuple[float, float]:
        return (self.left_wheel_velocity_mps, self.right_wheel_velocity_mps)


@dataclass
class LegacyVelocityAction:
    """Schema 1.0 action: a_t = [v_t, omega_t]. Kept only to read and train on
    existing velocity-based episodes; never reinterpreted as torque.
    """

    linear_velocity_mps: float
    angular_velocity_radps: float

    def __post_init__(self) -> None:
        _require_finite("LegacyVelocityAction", *self.as_vector())

    def as_vector(self) -> tuple[float, float]:
        return (self.linear_velocity_mps, self.angular_velocity_radps)


ActionType = Union[RoverAction, LegacyVelocityAction]
ACTION_CLASS_BY_SCHEMA = {
    LEGACY_VELOCITY_SCHEMA_VERSION: LegacyVelocityAction,
    ROVER_EPISODE_SCHEMA_VERSION: RoverAction,
    # Reused verbatim (see module docstring) -- schema 3.0's action is the same
    # body-space Twist quantity as schema 1.0, not a new/duplicate type.
    PHYSICAL_TELEOP_SCHEMA_VERSION: LegacyVelocityAction,
}

StateType = Union[RoverState, PhysicalRoverState]
STATE_CLASS_BY_SCHEMA = {
    LEGACY_VELOCITY_SCHEMA_VERSION: RoverState,
    ROVER_EPISODE_SCHEMA_VERSION: RoverState,
    PHYSICAL_TELEOP_SCHEMA_VERSION: PhysicalRoverState,
}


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
    state: StateType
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
    action: ActionType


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
    action_source: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.episode_id:
            raise ValueError("RoverEpisodeMetadata.episode_id must be non-empty")
        if self.source not in VALID_SOURCES:
            raise ValueError(f"source must be one of {VALID_SOURCES}, got {self.source!r}")
        if self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(f"schema_version must be one of {SUPPORTED_SCHEMA_VERSIONS}, got {self.schema_version!r}")
        if self.action_source is not None and self.action_source not in ACTION_SOURCES:
            raise ValueError(f"action_source must be one of {ACTION_SOURCES} or None, got {self.action_source!r}")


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
        expected_action = ACTION_CLASS_BY_SCHEMA[self.metadata.schema_version]
        wrong_action = [i for i, step in enumerate(self.steps) if not isinstance(step.action, expected_action)]
        if wrong_action:
            raise ValueError(
                f"schema {self.metadata.schema_version} episode requires {expected_action.__name__} actions; "
                f"steps {wrong_action[:5]} do not match"
            )
        expected_state = STATE_CLASS_BY_SCHEMA[self.metadata.schema_version]
        wrong_state = [i for i, step in enumerate(self.steps) if not isinstance(step.observation.state, expected_state)]
        if wrong_state:
            raise ValueError(
                f"schema {self.metadata.schema_version} episode requires {expected_state.__name__} state; "
                f"steps {wrong_state[:5]} do not match"
            )