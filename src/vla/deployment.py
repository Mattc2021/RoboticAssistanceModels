"""Part 10 of the continuous-action SmolVLA deployment-path investigation:
the pure decision logic for the continuous deployment safety wrapper.

Pipeline:

    SmolVLA -> [v, omega] -> finite/range validation -> safety clamp ->
    stale-data watchdog -> deadman gate -> (ROS2 node publishes this as
    /cmd_vel_vla -- see src/vla/teleop/ros2_sources.py's VlaSafetyNode)

Deliberately ROS-agnostic and import-safe everywhere (no rclpy, no
geometry_msgs) so the actual safety decision logic is unit-testable
without a ROS2 installation. The ROS2 publisher is intentionally kept in
src/vla/teleop/ros2_sources.py rather than a separate file here --
test_hardware_config.py's test_no_lidar_sdk_import_anywhere_under_src_vla
guard treats that module as the SOLE one under src/vla/ allowed to import
rclpy/ROS2 message packages, so this module stays rclpy-free by
construction rather than by convention alone.

NEVER enables autonomous motion by itself: this module only computes what
Twist WOULD be safe to publish for one instant. Nothing here connects to
a real twist_mux, launches a node, or is added to any mux config --
VlaSafetyNode must be started and wired in manually, and joystick/manual
teleop MUST be configured at a HIGHER twist_mux priority than whatever
topic this wrapper publishes to, so a human can always override it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SafetyWrapperConfig:
    """None of these are hardcoded production defaults -- the robot/safety owner must set
    them explicitly, same placeholder-bounds caveat as configs/vla.yaml's safety.action_bounds."""
    max_linear_velocity: float
    max_angular_velocity: float
    command_timeout_s: float

    def __post_init__(self) -> None:
        if self.max_linear_velocity <= 0:
            raise ValueError(f"max_linear_velocity must be > 0, got {self.max_linear_velocity}")
        if self.max_angular_velocity <= 0:
            raise ValueError(f"max_angular_velocity must be > 0, got {self.max_angular_velocity}")
        if self.command_timeout_s <= 0:
            raise ValueError(f"command_timeout_s must be > 0, got {self.command_timeout_s}")


@dataclass
class WatchdogInputs:
    """Freshness of everything the wrapper depends on, as of `now`. The caller (the ROS2
    node) measures these real timestamps; this module only compares them against
    config.command_timeout_s -- it never reads a clock or a topic itself."""
    camera_timestamp: Optional[float]
    state_timestamp: Optional[float]
    model_output_timestamp: Optional[float]
    deadman_enabled: bool


@dataclass(frozen=True)
class SafeTwist:
    linear_velocity: float
    angular_velocity: float
    # Why this value was produced -- "ok" is the only reason that is NOT a forced zero Twist.
    reason: str


REASON_OK = "ok"
REASON_INVALID_OUTPUT = "invalid_output"
REASON_STALE_DATA = "stale_data"
REASON_DEADMAN_RELEASED = "deadman_released"
REASON_EMERGENCY_STOP = "emergency_stop"


def _is_stale(timestamp: Optional[float], now: float, timeout_s: float) -> bool:
    if timestamp is None:
        return True
    return (now - timestamp) > timeout_s


def compute_safe_twist(
    linear_velocity: float, angular_velocity: float, *,
    now: float, watchdog: WatchdogInputs, config: SafetyWrapperConfig,
    enforce_deadman: bool = True,
) -> SafeTwist:
    """A STOP (zero Twist) is always a valid, immediately-returnable result of this
    function for every failure reason below -- there is no "don't publish" state; the
    caller always has something safe to publish (Part 10 requirement 6).

    `enforce_deadman` (default True, so every existing/real-publish caller is
    byte-for-byte unaffected) lets a caller explicitly opt OUT of the deadman check --
    added for the live runner's compile/runtime warmup health check, which must judge
    model/runtime health (finite output, camera/state/model-output freshness)
    independently of operator deadman state, while the real motion-publication path
    (VlaSafetyNode.publish_model_output) always keeps enforce_deadman=True and must
    never be given an easy way to bypass the deadman gate."""
    if not (math.isfinite(linear_velocity) and math.isfinite(angular_velocity)):
        return SafeTwist(0.0, 0.0, REASON_INVALID_OUTPUT)

    if enforce_deadman and not watchdog.deadman_enabled:
        return SafeTwist(0.0, 0.0, REASON_DEADMAN_RELEASED)

    if (_is_stale(watchdog.camera_timestamp, now, config.command_timeout_s)
            or _is_stale(watchdog.state_timestamp, now, config.command_timeout_s)
            or _is_stale(watchdog.model_output_timestamp, now, config.command_timeout_s)):
        return SafeTwist(0.0, 0.0, REASON_STALE_DATA)

    clamped_v = max(-config.max_linear_velocity, min(config.max_linear_velocity, linear_velocity))
    clamped_omega = max(-config.max_angular_velocity, min(config.max_angular_velocity, angular_velocity))
    return SafeTwist(clamped_v, clamped_omega, REASON_OK)


def emergency_stop() -> SafeTwist:
    """Unconditional zero Twist, independent of any watchdog/deadman state -- a dedicated
    "stop now" path (e.g. for a service call or signal handler) that never depends on the
    same machinery it might need to override if that machinery itself is misbehaving."""
    return SafeTwist(0.0, 0.0, REASON_EMERGENCY_STOP)
