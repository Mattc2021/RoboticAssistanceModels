"""Loads configs/teleop_collection.yaml into typed objects and builds the
source set. Unknown source types are rejected, never defaulted to a real
transport.

ROS2 source types (ros2_image / ros2_odrive / ros2_twist) share ONE
Ros2TeleopBridge per config load (see vla.teleop.ros2_sources) -- the bridge
is built lazily, only if a ros2_* source is actually configured, so loading
the default (ros2-free) config never touches rclpy. The shared bridge is
returned on LoadedTeleopConfig.ros2_bridge so a caller (e.g.
scripts/collect_rover_dataset.py) can shut it down cleanly on exit; it is
None whenever no ros2_* source was configured.

configs/teleop_collection.yaml itself is intentionally left as the
ROS-free "unconfigured" template -- the existing test suite copies/mutates
that exact file as a safe-by-default example, and normal `pytest` must
never require a ROS2 installation (see docs/teleop_collection.md's
"Physical ROS2 data path" section). The real rover configuration lives in
configs/teleop_collection.ros2_rover.yaml instead; only this loader's
accepted-type vocabulary is shared between the two files."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

from vla.converters.teleop import TeleopAlignmentConfig
from vla.teleop.ros2_sources import (
    ODRIVE_FIELD_NAMES,
    Ros2CameraSource,
    Ros2OdriveTelemetrySource,
    Ros2TeleopBridge,
    Ros2TwistCommandSource,
)
from vla.teleop.session import CollectionConfig, SourceSet
from vla.teleop.sources import (
    MockMotorSink,
    NoFeedbackMotorSink,
    UnconfiguredCameraSource,
    UnconfiguredMotorSink,
    UnconfiguredRobotStateSource,
    UnconfiguredTeleopCommandSource,
    WebcamDevCameraSource,
)
from vla.validation import WheelVelocityActionBounds

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TELEOP_CONFIG = REPO_ROOT / "configs" / "teleop_collection.yaml"

CAMERA_TYPES = ("unconfigured", "webcam_dev", "ros2_image")
MOTOR_TYPES = ("unconfigured", "mock", "no_feedback")
_TELEMETRY_TYPES = ("unconfigured", "ros2_odrive")
_COMMAND_TYPES = ("unconfigured", "ros2_twist")


class TeleopConfigError(ValueError):
    pass


@dataclass(frozen=True)
class LoadedTeleopConfig:
    collection: CollectionConfig
    sources: SourceSet
    alignment: TeleopAlignmentConfig
    wheel_velocity_bounds: Optional[WheelVelocityActionBounds]
    source_types: dict[str, str]
    config_errors: list[str]
    ros2_bridge: Optional[Ros2TeleopBridge] = None


_WHEEL_VELOCITY_BOUNDS_FIELDS = (
    "left_wheel_velocity_min_mps", "left_wheel_velocity_max_mps",
    "right_wheel_velocity_min_mps", "right_wheel_velocity_max_mps",
)


def _wheel_velocity_bounds_block(raw: dict) -> Optional[WheelVelocityActionBounds]:
    """None means NOT CONFIGURED -- never a fabricated default. Real limits
    must come from the hardware team (see docs/teleop_collection.md,
    TODO(HARDWARE): confirm min/max per-wheel velocity limits)."""
    block = raw.get("wheel_velocity_bounds")
    if block is None:
        return None
    if not isinstance(block, dict) or any(block.get(f) is None for f in _WHEEL_VELOCITY_BOUNDS_FIELDS):
        raise TeleopConfigError(
            f"wheel_velocity_bounds must be null, or a mapping with all of {_WHEEL_VELOCITY_BOUNDS_FIELDS}"
        )
    return WheelVelocityActionBounds(**{f: float(block[f]) for f in _WHEEL_VELOCITY_BOUNDS_FIELDS})


def _source_block(raw: dict, name: str) -> dict:
    block = raw.get("sources", {}).get(name)
    if not isinstance(block, dict) or "type" not in block:
        raise TeleopConfigError(f"sources.{name}.type is required")
    return block


class _LazyBridge:
    """Builds the one shared Ros2TeleopBridge on first use, not at config
    load time -- loading a config that declares no ros2_* source must
    never construct an rclpy node (or require rclpy to be installed)."""

    def __init__(self, node_name: str):
        self._node_name = node_name
        self._bridge: Optional[Ros2TeleopBridge] = None

    def get(self) -> Ros2TeleopBridge:
        if self._bridge is None:
            self._bridge = Ros2TeleopBridge(self._node_name)
        return self._bridge

    @property
    def built(self) -> Optional[Ros2TeleopBridge]:
        return self._bridge


def _build_camera(name: str, block: dict, bridge_holder: _LazyBridge):
    kind = block["type"]
    if kind not in CAMERA_TYPES:
        raise TeleopConfigError(f"sources.{name}.type {kind!r} is not one of {CAMERA_TYPES}")
    if kind == "unconfigured":
        return UnconfiguredCameraSource(name, optional=bool(block.get("optional", False)))
    if kind == "ros2_image":
        topic = block.get("topic")
        if not topic:
            raise TeleopConfigError(f"sources.{name}.topic is required for type 'ros2_image'")
        return Ros2CameraSource(name, bridge_holder.get(), topic, optional=bool(block.get("optional", False)),
                                device_id=block.get("device_id"))
    source = WebcamDevCameraSource(name, index=int(block.get("device_index", 0)))
    source.optional = bool(block.get("optional", False))
    return source


def _build_telemetry(name: str, block: dict, bridge_holder: _LazyBridge):
    kind = block["type"]
    if kind not in _TELEMETRY_TYPES:
        raise TeleopConfigError(f"sources.{name}.type {kind!r} is not one of {_TELEMETRY_TYPES}")
    if kind == "unconfigured":
        return UnconfiguredRobotStateSource(name)
    topics = block.get("topics")
    if not isinstance(topics, dict) or any(f not in topics for f in ODRIVE_FIELD_NAMES):
        raise TeleopConfigError(f"sources.{name}.topics must list a topic for every one of {ODRIVE_FIELD_NAMES}")

    # Each ODrive field may be configured as either:
    #   field: /topic
    # or:
    #   field:
    #     topic: /topic
    #     message_type: std_msgs/Float64
    # This avoids assuming encoder counts, positions, and velocities all use
    # the same scalar message type.
    for field_name in ODRIVE_FIELD_NAMES:
        spec = topics[field_name]
        if isinstance(spec, str):
            if not spec.strip():
                raise TeleopConfigError(f"sources.{name}.topics.{field_name} must not be empty")
        elif isinstance(spec, dict):
            if not str(spec.get("topic") or "").strip():
                raise TeleopConfigError(f"sources.{name}.topics.{field_name}.topic is required")
        else:
            raise TeleopConfigError(
                f"sources.{name}.topics.{field_name} must be a topic string or mapping"
            )

    return Ros2OdriveTelemetrySource(
        name,
        bridge_holder.get(),
        topics,
        msg_type_name=block.get("message_type", "std_msgs/Float32"),
        max_skew_s=float(block.get("max_skew_s", 0.075)),
    )


def _build_command(name: str, block: dict, bridge_holder: _LazyBridge):
    kind = block["type"]
    if kind not in _COMMAND_TYPES:
        raise TeleopConfigError(f"sources.{name}.type {kind!r} is not one of {_COMMAND_TYPES}")
    if kind == "unconfigured":
        return UnconfiguredTeleopCommandSource(name)
    topic = block.get("topic")
    if not topic:
        raise TeleopConfigError(f"sources.{name}.topic is required for type 'ros2_twist'")
    return Ros2TwistCommandSource(name, bridge_holder.get(), topic)


def load_teleop_config(path: Optional[Path] = None) -> LoadedTeleopConfig:
    path = Path(path) if path else DEFAULT_TELEOP_CONFIG
    if not path.is_file():
        raise TeleopConfigError(f"config not found: {path}")
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    session = raw.get("session") or {}
    operator = str(session.get("operator") or "").strip()
    telemetry_fields = tuple(raw.get("telemetry_fields") or ())
    command_fields = tuple(raw.get("command_fields") or ())

    bridge_holder = _LazyBridge(node_name=str(session.get("ros2_node_name") or "teleop_data_logger_bridge"))

    source_types: dict[str, str] = {}
    front_left_block = _source_block(raw, "front_left")
    state_block = _source_block(raw, "robot_telemetry")
    command_block = _source_block(raw, "teleop_input")
    motor_block = _source_block(raw, "motor_controller")
    if motor_block["type"] not in MOTOR_TYPES:
        raise TeleopConfigError(f"sources.motor_controller.type {motor_block['type']!r} is not one of {MOTOR_TYPES}")

    front_left = _build_camera("front_left", front_left_block, bridge_holder)
    front_right = None
    if "front_right" in (raw.get("sources") or {}):
        front_right = _build_camera("front_right", _source_block(raw, "front_right"), bridge_holder)

    state_src = _build_telemetry("robot_telemetry", state_block, bridge_holder)
    command_src = _build_command("teleop_input", command_block, bridge_holder)
    if motor_block["type"] == "unconfigured":
        motor_src = UnconfiguredMotorSink("motor_controller")
    elif motor_block["type"] == "no_feedback":
        motor_src = NoFeedbackMotorSink("motor_controller")
    else:
        motor_src = MockMotorSink()

    for name, block in (("front_left", front_left_block), ("robot_telemetry", state_block),
                        ("teleop_input", command_block), ("motor_controller", motor_block)):
        source_types[name] = block["type"]
    if front_right is not None:
        source_types["front_right"] = _source_block(raw, "front_right")["type"]

    # TODO(SAFETY): estop.available=true is rejected until a software ESTOP is designed and
    # reviewed. Unblocked by the safety owner's decision on the physical E-stop path.
    estop_available = bool((raw.get("estop") or {}).get("available", False))
    if estop_available:
        raise TeleopConfigError("estop.available=true: no software ESTOP interface exists in this repository. "
                                "Set it to false and use the team's physical E-stop process.")

    config_errors: list[str] = []
    if not operator:
        config_errors.append("session.operator is empty")
    if not telemetry_fields:
        config_errors.append("telemetry_fields is empty -- list only the rover state fields it actually reports (hardware question 13)")
    if not command_fields:
        config_errors.append("command_fields is empty -- list the command fields actually recorded (hardware question 1)")

    # Placeholders below are used ONLY when config_errors is non-empty, and
    # preflight reports those errors as FAIL, so nothing is ever recorded with them.
    collection = CollectionConfig(
        raw_root=Path(session.get("raw_root") or "datasets/raw/teleop"),
        operator=operator or "UNSET",
        telemetry_fields=telemetry_fields or ("UNSET",),
        command_fields=command_fields,
        camera_queue_size=int(session.get("camera_queue_size", 8)),
        min_free_disk_gb=float(session.get("min_free_disk_gb", 5.0)),
        estop_available=estop_available,
    )

    alignment_raw = raw.get("alignment") or {}
    alignment = TeleopAlignmentConfig(
        state_tolerance_s=float(alignment_raw.get("state_tolerance_s", 0.05)),
        command_tolerance_s=float(alignment_raw.get("command_tolerance_s", 0.05)),
        command_max_age_s=float(alignment_raw.get("command_max_age_s", 0.15)),
        camera_tolerance_s=float(alignment_raw.get("camera_tolerance_s", 0.02)),
        min_usable_frames=int(alignment_raw.get("min_usable_frames", 10)),
    )

    sources = SourceSet(front_left=front_left, state=state_src, command=command_src, motor=motor_src, front_right=front_right)
    return LoadedTeleopConfig(
        collection=collection,
        sources=sources,
        alignment=alignment,
        wheel_velocity_bounds=_wheel_velocity_bounds_block(raw),
        source_types=source_types,
        config_errors=config_errors,
        ros2_bridge=bridge_holder.built,
    )

