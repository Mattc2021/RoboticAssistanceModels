"""ROS2 adapters for the abstract teleop source interfaces in
src/vla/teleop/sources.py, built against the real rover ROS2 graph observed
during first hardware integration (see docs/teleop_collection.md's "Physical
ROS2 data path" section for the full topic list and what remains unverified).

ROS-specific imports (rclpy, sensor_msgs, geometry_msgs, cv_bridge) are
isolated to this module and imported lazily, inside functions, never at
module import time -- importing this module on a non-ROS machine (every dev
machine used in this project so far) always succeeds. Only *constructing* a
Ros2TeleopBridge (or calling a function that genuinely needs rclpy) requires
the real ROS2 installation, and raises Ros2NotAvailableError with a clear
message rather than a bare ImportError traceback.

Message parsing (image decoding, timestamp extraction, Twist/Joy/JointState
field extraction, ODrive scalar reading) is implemented as plain functions
over duck-typed inputs, so all of it is unit-testable with small, plain
Python stand-in objects -- no rclpy/sensor_msgs/geometry_msgs/cv_bridge
installation is needed to test the parsing logic, only to run a real ROS2
graph.

Architecture (Task 2): ONE shared Ros2TeleopBridge owns the rclpy context,
one Node, one executor + spin thread, every subscription, and thread-safe
latest-value caches. Concrete adapters (Ros2CameraSource,
Ros2OdriveTelemetrySource, Ros2TwistCommandSource) read from a shared
bridge instance instead of each creating their own node. Diagnostic-only
topics (joy, /cmd_vel, /cmd_vel_nav, /joint_states) are cached on the same
bridge but are not wrapped in an abstract Source -- they are read directly
by scripts/check_ros2_rover_interfaces.py and are never part of the
recorded action.

Naming (Task 8): the observed topology is joystick -> /joy ->
teleop_twist_joy -> /cmd_vel_joy -> twist_mux -> /cmd_vel -> odrive_driver,
but the odrive_driver side of that chain is not yet proven. /cmd_vel_joy is
therefore "operator_requested_twist" and /cmd_vel is "selected_twist" --
never "controller_accepted_wheel_velocity" until that mapping is verified.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

from vla.teleop.sources import (
    CameraFrame,
    CameraSource,
    CommandSample,
    RobotStateSource,
    SourceStatus,
    StateSample,
    TeleopCommandSource,
)


class Ros2NotAvailableError(RuntimeError):
    """rclpy, or a required ROS2 message package, could not be imported.

    Raised with a clear, specific message -- never a bare ImportError
    traceback -- so it is obvious this machine needs a sourced ROS2
    installation (e.g. `source /opt/ros/<distro>/setup.bash`), not a pip
    package, and so that this module stays importable everywhere."""


def _require_rclpy():
    try:
        import rclpy
        from rclpy.node import Node
    except ImportError as exc:
        raise Ros2NotAvailableError(
            "rclpy is not importable. This adapter requires a sourced ROS2 installation, "
            f"not a pip package. Original error: {exc}"
        ) from exc
    return rclpy, Node


def _require_message_modules():
    try:
        import geometry_msgs.msg  # noqa: F401
        import sensor_msgs.msg  # noqa: F401
        import std_msgs.msg  # noqa: F401
    except ImportError as exc:
        raise Ros2NotAvailableError(
            f"A required ROS2 message package is not importable. Original error: {exc}"
        ) from exc


def resolve_message_type(type_name: str):
    """Resolves a "pkg/Type" or "pkg/msg/Type" string (as used in
    configs/teleop_collection.yaml) to the real message class. Raises
    Ros2NotAvailableError if the package cannot be imported -- never
    returns a fake stand-in."""
    import importlib

    parts = [p for p in type_name.split("/") if p]
    if len(parts) == 2:
        package, class_name = parts
    elif len(parts) == 3 and parts[1] == "msg":
        package, class_name = parts[0], parts[2]
    else:
        raise ValueError(f"Unrecognized ROS2 message type name: {type_name!r} (expected 'pkg/Type' or 'pkg/msg/Type')")
    module_name = f"{package}.msg"
    try:
        module = importlib.import_module(module_name)
        return getattr(module, class_name)
    except (ImportError, AttributeError) as exc:
        raise Ros2NotAvailableError(f"Could not import message type {type_name!r}: {exc}") from exc


# =============================================================================
# Pure parsing / conversion functions -- no rclpy needed, fully unit-testable
# =============================================================================

# --- timestamp policy (Task 3/4/6) -------------------------------------------
#
# sensor_msgs/Image and sensor_msgs/Joy carry a header with a stamp; that
# stamp is used whenever it looks genuinely set (non-zero). geometry_msgs/
# Twist and the std_msgs scalar types ODrive telemetry uses have NO header
# at all, so they always use receipt time (the host's monotonic clock at
# the moment the subscription callback fired) -- there is no other option,
# and every source that does this says so explicitly via its
# `clock_source`/`last_timestamp_source` attributes, never silently.


def header_stamp_to_seconds(stamp: Any) -> Optional[float]:
    """ROS Time (sec, nanosec) -> float seconds, or None if the stamp looks
    uninitialized (0, 0) -- the common sign a driver never set it."""
    sec = getattr(stamp, "sec", None)
    nanosec = getattr(stamp, "nanosec", None)
    if sec is None or nanosec is None:
        return None
    if sec == 0 and nanosec == 0:
        return None
    return float(sec) + float(nanosec) * 1e-9


def resolve_timestamp(msg: Any, *, receipt_time_s: float) -> tuple[float, str]:
    """(timestamp_s, source) where source is "header" or "receipt". Uses
    the message's header.stamp when present and non-zero; otherwise falls
    back to the given receipt time and says so (Task 3)."""
    header = getattr(msg, "header", None)
    stamp = getattr(header, "stamp", None) if header is not None else None
    header_s = header_stamp_to_seconds(stamp) if stamp is not None else None
    if header_s is not None:
        return header_s, "header"
    return receipt_time_s, "receipt"


# --- image decoding (Task 3) --------------------------------------------------

# layout name -> (channel order as stored, channel count)
_ENCODING_LAYOUTS = {
    "rgb8": ("rgb", 3), "bgr8": ("bgr", 3),
    "rgba8": ("rgba", 4), "bgra8": ("bgra", 4),
    "mono8": ("mono", 1),
}


def image_message_to_rgb_array(msg: Any, *, cv_bridge_factory: Optional[Callable[[], Any]] = None) -> np.ndarray:
    """H x W x 3 uint8 RGB, per CameraFrame's convention
    (src/vla/teleop/sources.py). The common raw encodings
    (rgb8/bgr8/rgba8/bgra8/mono8) are decoded directly, with no cv_bridge
    dependency. Anything else falls back to cv_bridge if it is available;
    otherwise raises a clear error rather than guessing a layout."""
    encoding = getattr(msg, "encoding", None)
    height, width = int(msg.height), int(msg.width)

    if encoding in _ENCODING_LAYOUTS:
        layout, channels = _ENCODING_LAYOUTS[encoding]
        raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        packed_row_bytes = width * channels
        step = int(getattr(msg, "step", 0) or packed_row_bytes)
        if step < packed_row_bytes:
            raise ValueError(
                f"Image step {step} is smaller than packed row size {packed_row_bytes} "
                f"for encoding {encoding!r} at {width}x{height}"
            )
        expected = height * step
        if raw.size < expected:
            raise ValueError(
                f"Image data too short for encoding {encoding!r} at {width}x{height} with step={step}: "
                f"got {raw.size} bytes, need {expected}"
            )
        rows = raw[:expected].reshape(height, step)
        array = rows[:, :packed_row_bytes].reshape(height, width, channels)
        if layout == "bgr":
            array = array[:, :, ::-1]
        elif layout == "bgra":
            array = array[:, :, [2, 1, 0]]
        elif layout == "rgba":
            array = array[:, :, :3]
        elif layout == "mono":
            array = np.repeat(array, 3, axis=2)
        return np.ascontiguousarray(array)

    bridge = (cv_bridge_factory or _default_cv_bridge_factory)()
    cv_image = bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
    return np.ascontiguousarray(cv_image)


def _default_cv_bridge_factory():
    try:
        from cv_bridge import CvBridge
    except ImportError as exc:
        raise Ros2NotAvailableError(f"cv_bridge is not importable: {exc}") from exc
    return CvBridge()


# --- Twist extraction (Task 6/7) ---------------------------------------------

def twist_to_fields(msg: Any) -> dict[str, float]:
    """geometry_msgs/Twist -> {linear_velocity_mps, angular_velocity_radps}.
    These are BODY-SPACE velocity commands -- never reinterpreted here as
    left/right_wheel_velocity_mps (Task 6); that mapping is unverified."""
    return {"linear_velocity_mps": float(msg.linear.x), "angular_velocity_radps": float(msg.angular.z)}


# --- Joy mapping (Task 5) -----------------------------------------------------

@dataclass(frozen=True)
class JoyMapping:
    """Which raw Joy axes/buttons map to which convenience fields --
    configuration, never a hard-coded controller assumption."""
    left_right_axis: Optional[int] = None
    forward_back_axis: Optional[int] = None
    deadman_button: Optional[int] = None


def joy_raw_fields(msg: Any) -> dict[str, list[float]]:
    return {"axes": [float(v) for v in getattr(msg, "axes", [])],
            "buttons": [float(v) for v in getattr(msg, "buttons", [])]}


def joy_to_fields(msg: Any, mapping: JoyMapping) -> dict[str, float]:
    """Raw axes/buttons plus whichever convenience fields the configured
    mapping actually covers (an out-of-range index is skipped, not an
    error -- a controller with fewer axes than configured just reports less)."""
    raw = joy_raw_fields(msg)
    fields: dict[str, float] = {}
    axes, buttons = raw["axes"], raw["buttons"]
    if mapping.left_right_axis is not None and 0 <= mapping.left_right_axis < len(axes):
        fields["joy_left_right"] = axes[mapping.left_right_axis]
    if mapping.forward_back_axis is not None and 0 <= mapping.forward_back_axis < len(axes):
        fields["joy_forward_back"] = axes[mapping.forward_back_axis]
    if mapping.deadman_button is not None and 0 <= mapping.deadman_button < len(buttons):
        fields["rb_deadman"] = buttons[mapping.deadman_button]
    return fields


# --- ODrive raw telemetry (Task 4) -------------------------------------------

ODRIVE_FIELD_NAMES = (
    "left_encoder_count", "right_encoder_count",
    "left_position_turns", "right_position_turns",
    "left_velocity_turns_s", "right_velocity_turns_s",
)


def extract_scalar(msg: Any) -> float:
    """Works uniformly across std_msgs/Float32, Float64, Int32, Int64 --
    they all expose `.data`."""
    value = getattr(msg, "data", None)
    if value is None:
        raise ValueError(f"message has no 'data' field to extract a scalar from: {msg!r}")
    return float(value)


# --- JointState (Task 9, optional/diagnostic only) ---------------------------

def joint_state_to_fields(msg: Any) -> dict[str, Any]:
    return {
        "names": list(getattr(msg, "name", [])),
        "positions": [float(v) for v in getattr(msg, "position", [])],
        "velocities": [float(v) for v in getattr(msg, "velocity", [])],
    }


# --- hardware sign diagnostic (Task 16, diagnostic-only, never production) --

@dataclass(frozen=True)
class SignCandidate:
    left_sign: float
    right_sign: float


DEFAULT_SIGN_CANDIDATE = SignCandidate(left_sign=-1.0, right_sign=1.0)


def apply_diagnostic_sign_candidate(
    left_velocity_turns_s: float, right_velocity_turns_s: float, candidate: SignCandidate = DEFAULT_SIGN_CANDIDATE,
) -> tuple[float, float]:
    """Diagnostic-only: what the raw ODrive velocities would look like
    under a candidate left/right sign flip. NEVER applied to stored raw
    telemetry (raw stays exactly as received, per the recorder's own
    immutability guarantee) and NEVER used to perform Schema 2.0 promotion
    -- see scripts/check_ros2_rover_interfaces.py, the only caller."""
    return left_velocity_turns_s * candidate.left_sign, right_velocity_turns_s * candidate.right_sign


# TODO(HARDWARE): The production m/s conversion is documented, not implemented:
#     wheel_velocity_mps = motor_turns_s / gear_ratio * pi * wheel_diameter_m
# This needs three confirmed hardware inputs, none of which exist yet and none
# of which are guessed here: (1) whether ODrive-reported turns are motor-shaft
# turns or wheel turns, (2) the gear ratio, (3) the driven wheel diameter.
# Until confirmed, raw ODrive telemetry is recorded as left/right_velocity_turns_s
# and Schema 2.0 promotion from it stays blocked (see docs/teleop_collection.md).


# =============================================================================
# Ros2TeleopBridge -- the one shared rclpy context/node/executor (Task 2)
# =============================================================================


@dataclass
class _CacheEntry:
    # timestamp_s is always the host-monotonic receipt clock used for
    # cross-topic alignment. A publisher header stamp is preserved separately
    # so unlike clock domains are never compared numerically.
    timestamp_s: float
    timestamp_source: str  # "receipt_alignment"
    value: Any
    received_at_s: float
    generation: int
    source_timestamp_s: Optional[float] = None
    source_timestamp_source: str = "none"  # "header" | "none"


class Ros2TeleopBridge:
    """Owns exactly one rclpy context, one Node, one executor + spin
    thread, and every subscription teleop collection or diagnostics need,
    with thread-safe latest-value caches keyed by a caller-chosen name.
    Camera callbacks (and every other callback) only store the raw message
    and a timestamp -- no decoding happens on the ROS thread (Task 15);
    decoding happens lazily in the adapter's own read()."""

    def __init__(self, node_name: str = "teleop_data_logger_bridge"):
        rclpy, Node = _require_rclpy()
        from rclpy.executors import SingleThreadedExecutor

        self._lock = threading.Lock()
        self._cache: dict[str, _CacheEntry] = {}
        self._subscriptions: dict[str, Any] = {}
        self._message_types: dict[str, Any] = {}
        self._generations: dict[str, int] = {}
        self._arrival_times: dict[str, deque[float]] = {}
        self._owns_rclpy_init = not rclpy.ok()
        if self._owns_rclpy_init:
            rclpy.init(args=None)
        self._node = Node(node_name)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._spin_thread = threading.Thread(target=self._executor.spin, name="ros2-teleop-bridge-spin", daemon=True)
        self._spin_thread.start()

    # --- generic subscribe/cache plumbing -----------------------------------

    def subscribe(self, key: str, topic: str, msg_type: Any, *, has_header: bool, qos: Any = None) -> None:
        """Subscribes `topic` (of `msg_type`) and caches the latest message
        under `key`. `has_header` picks the timestamp policy: True tries
        the message's own header.stamp first (Task 3); False always uses
        receipt time, since the message type has no header at all (every
        Twist and std_msgs scalar topic here -- Task 4/6)."""
        def _callback(msg: Any) -> None:
            now = time.monotonic()
            source_timestamp_s = None
            source_timestamp_source = "none"
            if has_header:
                header = getattr(msg, "header", None)
                stamp = getattr(header, "stamp", None) if header is not None else None
                source_timestamp_s = header_stamp_to_seconds(stamp) if stamp is not None else None
                if source_timestamp_s is not None:
                    source_timestamp_source = "header"
            with self._lock:
                generation = self._generations.get(key, 0) + 1
                self._generations[key] = generation
                self._arrival_times.setdefault(key, deque(maxlen=256)).append(now)
                self._cache[key] = _CacheEntry(
                    timestamp_s=now,
                    timestamp_source="receipt_alignment",
                    value=msg,
                    received_at_s=now,
                    generation=generation,
                    source_timestamp_s=source_timestamp_s,
                    source_timestamp_source=source_timestamp_source,
                )

        sub = self._node.create_subscription(msg_type, topic, _callback, qos if qos is not None else 10)
        self._subscriptions[key] = sub
        self._message_types[key] = msg_type

    def latest(self, key: str) -> Optional[_CacheEntry]:
        with self._lock:
            return self._cache.get(key)

    def arrival_times(self, key: str) -> list[float]:
        with self._lock:
            return list(self._arrival_times.get(key, ()))

    def rate_hz(self, key: str) -> Optional[float]:
        return _estimate_rate_hz(self.arrival_times(key))

    def observed_message_type_name(self, key: str) -> Optional[str]:
        entry = self.latest(key)
        if entry is None:
            return None
        msg = entry.value
        return f"{type(msg).__module__}.{type(msg).__name__}"

    def topic_publisher_count(self, topic: str) -> int:
        """0 if rclpy cannot answer yet (e.g. right after subscribing, before
        discovery completes) -- treated by callers as 'not confirmed', never
        as proof the topic is absent."""
        try:
            return len(self._node.get_publishers_info_by_topic(topic))
        except Exception:
            return 0

    def shutdown(self) -> None:
        """Safe to call multiple times, and safe to call even if start-up
        only partially completed."""
        try:
            self._executor.shutdown()
        except Exception:
            pass
        try:
            if self._spin_thread.is_alive() and threading.current_thread() is not self._spin_thread:
                self._spin_thread.join(timeout=2.0)
        except Exception:
            pass
        try:
            self._node.destroy_node()
        except Exception:
            pass
        if self._owns_rclpy_init:
            try:
                import rclpy

                rclpy.shutdown()
            except Exception:
                pass


def wait_for_sample(bridge: Ros2TeleopBridge, key: str, *, timeout_s: float, poll_interval_s: float = 0.02):
    """Wait for a cached sample and return callback receipt history.

    Rate estimation uses callback timestamps maintained by the bridge rather
    than this polling loop, avoiding aliasing a 20 Hz topic down to the poll
    rate.
    """
    deadline = time.monotonic() + timeout_s
    last_entry = None
    while True:
        entry = bridge.latest(key)
        if entry is not None:
            last_entry = entry
        if time.monotonic() >= deadline:
            break
        time.sleep(poll_interval_s)
    if hasattr(bridge, "arrival_times"):
        arrivals = bridge.arrival_times(key)
    else:
        arrivals = [last_entry.received_at_s] if last_entry is not None else []
    return last_entry, arrivals


def _estimate_rate_hz(received_at_s: list[float]) -> Optional[float]:
    if len(received_at_s) < 2:
        return None
    deltas = [b - a for a, b in zip(received_at_s, received_at_s[1:]) if b > a]
    if not deltas:
        return None
    mean_dt = sum(deltas) / len(deltas)
    return (1.0 / mean_dt) if mean_dt > 0 else None


# =============================================================================
# Concrete adapters (Task 3/4/7)
# =============================================================================


class Ros2CameraSource(CameraSource):
    """CameraSource over a sensor_msgs/Image topic. Front-left maps to
    /camera/left/image_raw and front-right to /camera/right/image_raw by
    convention, but the topic is always configured, never hard-coded
    (Task 3/11)."""

    def __init__(self, name: str, bridge: Ros2TeleopBridge, topic: str, *, optional: bool = False,
                device_id: Optional[str] = None, preflight_timeout_s: float = 3.0):
        _require_message_modules()
        import sensor_msgs.msg

        self.name = name
        self.optional = optional
        self.topic = topic
        self.message_type_name = "sensor_msgs/msg/Image"
        self.device_id = device_id or topic
        self.clock_source = "host_monotonic_receipt_alignment; ROS header retained diagnostically"
        self.last_timestamp_source: Optional[str] = None
        self.last_source_timestamp_s: Optional[float] = None
        self._last_generation_read = 0
        self._bridge = bridge
        self._preflight_timeout_s = preflight_timeout_s
        self._key = f"camera:{name}"
        bridge.subscribe(self._key, topic, sensor_msgs.msg.Image, has_header=True)

    def preflight(self) -> SourceStatus:
        if self._bridge.topic_publisher_count(self.topic) == 0:
            detail = f"no publisher seen yet on {self.topic}"
            entry, _ = wait_for_sample(self._bridge, self._key, timeout_s=self._preflight_timeout_s)
            if entry is None:
                return SourceStatus(self.name, ok=False, detail=detail, optional=self.optional)
        entry, _ = wait_for_sample(self._bridge, self._key, timeout_s=self._preflight_timeout_s)
        if entry is None:
            return SourceStatus(self.name, ok=False,
                                detail=f"no frame received on {self.topic} within {self._preflight_timeout_s}s",
                                optional=self.optional)
        try:
            image_message_to_rgb_array(entry.value)
        except Exception as exc:  # noqa: BLE001 -- surfaced as a preflight failure, not a crash
            return SourceStatus(self.name, ok=False, detail=f"received a frame on {self.topic} but could not decode it: {exc}",
                                optional=self.optional)
        return SourceStatus(self.name, ok=True,
                            detail=f"{self.topic} ({entry.timestamp_source} timestamp)", optional=self.optional)

    def read(self) -> Optional[CameraFrame]:
        entry = self._bridge.latest(self._key)
        if entry is None or entry.generation == self._last_generation_read:
            return None
        self._last_generation_read = entry.generation
        self.last_timestamp_source = entry.source_timestamp_source
        self.last_source_timestamp_s = entry.source_timestamp_s
        image = image_message_to_rgb_array(entry.value)
        return CameraFrame(
            camera_name=self.name,
            timestamp_s=entry.timestamp_s,
            device_id=self.device_id,
            image=image,
        )



class Ros2OdriveTelemetrySource(RobotStateSource):
    """Read-only aggregate over six independently published ODrive scalars.

    All persisted timestamps use host-monotonic callback receipt time. A
    snapshot is emitted at most once per new generation signature and only
    when every required field is present within max_skew_s, preventing stale
    mixed-age rows from looking coherent.
    """

    declared_fields = ODRIVE_FIELD_NAMES

    def __init__(
        self,
        name: str,
        bridge: Ros2TeleopBridge,
        topics: dict[str, Any],
        *,
        msg_type_name: str = "std_msgs/Float32",
        preflight_timeout_s: float = 3.0,
        max_skew_s: float = 0.075,
    ):
        missing = [f for f in ODRIVE_FIELD_NAMES if f not in topics]
        if missing:
            raise ValueError(
                f"Ros2OdriveTelemetrySource requires a topic for every one of {ODRIVE_FIELD_NAMES}; missing {missing}"
            )
        if max_skew_s < 0:
            raise ValueError("max_skew_s must be >= 0")

        self.name = name
        self.clock_source = "host_monotonic_receipt_alignment"
        self._bridge = bridge
        self._preflight_timeout_s = preflight_timeout_s
        self._max_skew_s = max_skew_s
        self._keys = {f: f"odrive:{f}" for f in ODRIVE_FIELD_NAMES}
        self._last_generation_signature: Optional[tuple[int, ...]] = None
        self._topics: dict[str, str] = {}
        self._message_types_by_field: dict[str, str] = {}

        for field_name, spec in topics.items():
            if isinstance(spec, str):
                topic = spec
                field_type_name = msg_type_name
            elif isinstance(spec, dict):
                topic = str(spec.get("topic") or "")
                field_type_name = str(spec.get("message_type") or msg_type_name)
            else:
                raise ValueError(f"ODrive topic spec for {field_name!r} must be a string or mapping")
            if not topic:
                raise ValueError(f"ODrive topic for {field_name!r} is empty")
            self._topics[field_name] = topic
            self._message_types_by_field[field_name] = field_type_name
            bridge.subscribe(
                self._keys[field_name],
                topic,
                resolve_message_type(field_type_name),
                has_header=False,
            )

        self.message_type_name = ",".join(sorted(set(self._message_types_by_field.values())))

    @property
    def topic(self) -> str:
        return ",".join(f"{f}={t}" for f, t in sorted(self._topics.items()))

    def preflight(self) -> SourceStatus:
        missing_publishers = [
            f for f, topic in self._topics.items()
            if self._bridge.topic_publisher_count(topic) == 0
        ]
        rates: list[float] = []
        for f in ODRIVE_FIELD_NAMES:
            wait_for_sample(self._bridge, self._keys[f], timeout_s=self._preflight_timeout_s)
            rate = self._bridge.rate_hz(self._keys[f])
            if rate is not None:
                rates.append(rate)

        sample = self.read()
        if sample is None:
            entries = [self._bridge.latest(self._keys[f]) for f in ODRIVE_FIELD_NAMES]
            if any(entry is None for entry in entries):
                detail = "not all telemetry fields have produced a sample"
            else:
                timestamps = [entry.timestamp_s for entry in entries if entry is not None]
                skew = max(timestamps) - min(timestamps)
                detail = f"latest telemetry snapshot exceeds max_skew_s={self._max_skew_s:.3f} (skew={skew:.3f}s)"
            if missing_publishers:
                detail += f"; no publisher for {missing_publishers}"
            return SourceStatus(self.name, ok=False, detail=detail)

        non_finite = [f for f, v in sample.fields.items() if v is None or not math.isfinite(v)]
        if non_finite:
            return SourceStatus(self.name, ok=False, detail=f"non-finite/missing values: {non_finite}")
        rate_text = f", approx {sum(rates) / len(rates):.1f} Hz" if rates else ""
        return SourceStatus(self.name, ok=True, detail=f"coherent snapshot at t={sample.timestamp_s:.3f}{rate_text}")

    def read(self) -> Optional[StateSample]:
        entries = [self._bridge.latest(self._keys[f]) for f in ODRIVE_FIELD_NAMES]
        if any(entry is None for entry in entries):
            return None
        resolved = [entry for entry in entries if entry is not None]
        signature = tuple(entry.generation for entry in resolved)
        if signature == self._last_generation_signature:
            return None

        timestamps = [entry.timestamp_s for entry in resolved]
        if max(timestamps) - min(timestamps) > self._max_skew_s:
            return None

        fields = {
            field_name: extract_scalar(entry.value)
            for field_name, entry in zip(ODRIVE_FIELD_NAMES, resolved)
        }
        self._last_generation_signature = signature
        return StateSample(timestamp_s=max(timestamps), fields=fields)


class Ros2TwistCommandSource(TeleopCommandSource):
    """TeleopCommandSource over ONE configured Twist topic -- by default
    /cmd_vel_joy ("operator_requested_twist", Task 8). Always reports
    kind="operator_requested": this adapter never claims to know what the
    motor controller actually accepted, since that mapping is unverified
    (Task 7/8)."""

    def __init__(self, name: str, bridge: Ros2TeleopBridge, topic: str, *, preflight_timeout_s: float = 3.0):
        _require_message_modules()
        import geometry_msgs.msg

        self.name = name
        self.topic = topic
        self.message_type_name = "geometry_msgs/msg/Twist"
        self.clock_source = "ros2_receipt_time (geometry_msgs/Twist has no header stamp)"
        self._bridge = bridge
        self._preflight_timeout_s = preflight_timeout_s
        self._key = f"twist:{name}"
        self._last_generation_read = 0
        bridge.subscribe(self._key, topic, geometry_msgs.msg.Twist, has_header=False)

    def preflight(self) -> SourceStatus:
        entry, received = wait_for_sample(self._bridge, self._key, timeout_s=self._preflight_timeout_s)
        if entry is None:
            publisher_note = "" if self._bridge.topic_publisher_count(self.topic) else " (no publisher seen either)"
            return SourceStatus(self.name, ok=False,
                                detail=f"no command received on {self.topic} within {self._preflight_timeout_s}s "
                                       f"-- move the controller{publisher_note}")
        rate = self._bridge.rate_hz(self._key) or _estimate_rate_hz(received)
        rate_text = f", approx {rate:.1f} Hz" if rate else ""
        return SourceStatus(self.name, ok=True, detail=f"{self.topic} active{rate_text}")

    def read(self) -> Optional[CommandSample]:
        entry = self._bridge.latest(self._key)
        if entry is None or entry.generation == self._last_generation_read:
            return None
        self._last_generation_read = entry.generation
        return CommandSample(
            timestamp_s=entry.timestamp_s,
            fields=twist_to_fields(entry.value),
            kind="operator_requested",
        )
"""ROS2 adapters for the abstract teleop source interfaces in
src/vla/teleop/sources.py, built against the real rover ROS2 graph observed
during first hardware integration (see docs/teleop_collection.md's "Physical
ROS2 data path" section for the full topic list and what remains unverified).

ROS-specific imports (rclpy, sensor_msgs, geometry_msgs, cv_bridge) are
isolated to this module and imported lazily, inside functions, never at
module import time -- importing this module on a non-ROS machine (every dev
machine used in this project so far) always succeeds. Only *constructing* a
Ros2TeleopBridge (or calling a function that genuinely needs rclpy) requires
the real ROS2 installation, and raises Ros2NotAvailableError with a clear
message rather than a bare ImportError traceback.

Message parsing (image decoding, timestamp extraction, Twist/Joy/JointState
field extraction, ODrive scalar reading) is implemented as plain functions
over duck-typed inputs, so all of it is unit-testable with small, plain
Python stand-in objects -- no rclpy/sensor_msgs/geometry_msgs/cv_bridge
installation is needed to test the parsing logic, only to run a real ROS2
graph.

Architecture (Task 2): ONE shared Ros2TeleopBridge owns the rclpy context,
one Node, one executor + spin thread, every subscription, and thread-safe
latest-value caches. Concrete adapters (Ros2CameraSource,
Ros2OdriveTelemetrySource, Ros2TwistCommandSource) read from a shared
bridge instance instead of each creating their own node. Diagnostic-only
topics (joy, /cmd_vel, /cmd_vel_nav, /joint_states) are cached on the same
bridge but are not wrapped in an abstract Source -- they are read directly
by scripts/check_ros2_rover_interfaces.py and are never part of the
recorded action.

Naming (Task 8): the observed topology is joystick -> /joy ->
teleop_twist_joy -> /cmd_vel_joy -> twist_mux -> /cmd_vel -> odrive_driver,
but the odrive_driver side of that chain is not yet proven. /cmd_vel_joy is
therefore "operator_requested_twist" and /cmd_vel is "selected_twist" --
never "controller_accepted_wheel_velocity" until that mapping is verified.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

from vla.teleop.sources import (
    CameraFrame,
    CameraSource,
    CommandSample,
    RobotStateSource,
    SourceStatus,
    StateSample,
    TeleopCommandSource,
)


class Ros2NotAvailableError(RuntimeError):
    """rclpy, or a required ROS2 message package, could not be imported.

    Raised with a clear, specific message -- never a bare ImportError
    traceback -- so it is obvious this machine needs a sourced ROS2
    installation (e.g. `source /opt/ros/<distro>/setup.bash`), not a pip
    package, and so that this module stays importable everywhere."""


def _require_rclpy():
    try:
        import rclpy
        from rclpy.node import Node
    except ImportError as exc:
        raise Ros2NotAvailableError(
            "rclpy is not importable. This adapter requires a sourced ROS2 installation, "
            f"not a pip package. Original error: {exc}"
        ) from exc
    return rclpy, Node


def _require_message_modules():
    try:
        import geometry_msgs.msg  # noqa: F401
        import sensor_msgs.msg  # noqa: F401
        import std_msgs.msg  # noqa: F401
    except ImportError as exc:
        raise Ros2NotAvailableError(
            f"A required ROS2 message package is not importable. Original error: {exc}"
        ) from exc


def resolve_message_type(type_name: str):
    """Resolves a "pkg/Type" or "pkg/msg/Type" string (as used in
    configs/teleop_collection.yaml) to the real message class. Raises
    Ros2NotAvailableError if the package cannot be imported -- never
    returns a fake stand-in."""
    import importlib

    parts = [p for p in type_name.split("/") if p]
    if len(parts) == 2:
        package, class_name = parts
    elif len(parts) == 3 and parts[1] == "msg":
        package, class_name = parts[0], parts[2]
    else:
        raise ValueError(f"Unrecognized ROS2 message type name: {type_name!r} (expected 'pkg/Type' or 'pkg/msg/Type')")
    module_name = f"{package}.msg"
    try:
        module = importlib.import_module(module_name)
        return getattr(module, class_name)
    except (ImportError, AttributeError) as exc:
        raise Ros2NotAvailableError(f"Could not import message type {type_name!r}: {exc}") from exc


# =============================================================================
# Pure parsing / conversion functions -- no rclpy needed, fully unit-testable
# =============================================================================

# --- timestamp policy (Task 3/4/6) -------------------------------------------
#
# sensor_msgs/Image and sensor_msgs/Joy carry a header with a stamp; that
# stamp is used whenever it looks genuinely set (non-zero). geometry_msgs/
# Twist and the std_msgs scalar types ODrive telemetry uses have NO header
# at all, so they always use receipt time (the host's monotonic clock at
# the moment the subscription callback fired) -- there is no other option,
# and every source that does this says so explicitly via its
# `clock_source`/`last_timestamp_source` attributes, never silently.


def header_stamp_to_seconds(stamp: Any) -> Optional[float]:
    """ROS Time (sec, nanosec) -> float seconds, or None if the stamp looks
    uninitialized (0, 0) -- the common sign a driver never set it."""
    sec = getattr(stamp, "sec", None)
    nanosec = getattr(stamp, "nanosec", None)
    if sec is None or nanosec is None:
        return None
    if sec == 0 and nanosec == 0:
        return None
    return float(sec) + float(nanosec) * 1e-9


def resolve_timestamp(msg: Any, *, receipt_time_s: float) -> tuple[float, str]:
    """(timestamp_s, source) where source is "header" or "receipt". Uses
    the message's header.stamp when present and non-zero; otherwise falls
    back to the given receipt time and says so (Task 3)."""
    header = getattr(msg, "header", None)
    stamp = getattr(header, "stamp", None) if header is not None else None
    header_s = header_stamp_to_seconds(stamp) if stamp is not None else None
    if header_s is not None:
        return header_s, "header"
    return receipt_time_s, "receipt"


# --- image decoding (Task 3) --------------------------------------------------

# layout name -> (channel order as stored, channel count)
_ENCODING_LAYOUTS = {
    "rgb8": ("rgb", 3), "bgr8": ("bgr", 3),
    "rgba8": ("rgba", 4), "bgra8": ("bgra", 4),
    "mono8": ("mono", 1),
}


def image_message_to_rgb_array(msg: Any, *, cv_bridge_factory: Optional[Callable[[], Any]] = None) -> np.ndarray:
    """H x W x 3 uint8 RGB, per CameraFrame's convention
    (src/vla/teleop/sources.py). The common raw encodings
    (rgb8/bgr8/rgba8/bgra8/mono8) are decoded directly, with no cv_bridge
    dependency. Anything else falls back to cv_bridge if it is available;
    otherwise raises a clear error rather than guessing a layout."""
    encoding = getattr(msg, "encoding", None)
    height, width = int(msg.height), int(msg.width)

    if encoding in _ENCODING_LAYOUTS:
        layout, channels = _ENCODING_LAYOUTS[encoding]
        raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        packed_row_bytes = width * channels
        step = int(getattr(msg, "step", 0) or packed_row_bytes)
        if step < packed_row_bytes:
            raise ValueError(
                f"Image step {step} is smaller than packed row size {packed_row_bytes} "
                f"for encoding {encoding!r} at {width}x{height}"
            )
        expected = height * step
        if raw.size < expected:
            raise ValueError(
                f"Image data too short for encoding {encoding!r} at {width}x{height} with step={step}: "
                f"got {raw.size} bytes, need {expected}"
            )
        rows = raw[:expected].reshape(height, step)
        array = rows[:, :packed_row_bytes].reshape(height, width, channels)
        if layout == "bgr":
            array = array[:, :, ::-1]
        elif layout == "bgra":
            array = array[:, :, [2, 1, 0]]
        elif layout == "rgba":
            array = array[:, :, :3]
        elif layout == "mono":
            array = np.repeat(array, 3, axis=2)
        return np.ascontiguousarray(array)

    bridge = (cv_bridge_factory or _default_cv_bridge_factory)()
    cv_image = bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
    return np.ascontiguousarray(cv_image)


def _default_cv_bridge_factory():
    try:
        from cv_bridge import CvBridge
    except ImportError as exc:
        raise Ros2NotAvailableError(f"cv_bridge is not importable: {exc}") from exc
    return CvBridge()


# --- Twist extraction (Task 6/7) ---------------------------------------------

def twist_to_fields(msg: Any) -> dict[str, float]:
    """geometry_msgs/Twist -> {linear_velocity_mps, angular_velocity_radps}.
    These are BODY-SPACE velocity commands -- never reinterpreted here as
    left/right_wheel_velocity_mps (Task 6); that mapping is unverified."""
    return {"linear_velocity_mps": float(msg.linear.x), "angular_velocity_radps": float(msg.angular.z)}


# --- Joy mapping (Task 5) -----------------------------------------------------

@dataclass(frozen=True)
class JoyMapping:
    """Which raw Joy axes/buttons map to which convenience fields --
    configuration, never a hard-coded controller assumption."""
    left_right_axis: Optional[int] = None
    forward_back_axis: Optional[int] = None
    deadman_button: Optional[int] = None


def joy_raw_fields(msg: Any) -> dict[str, list[float]]:
    return {"axes": [float(v) for v in getattr(msg, "axes", [])],
            "buttons": [float(v) for v in getattr(msg, "buttons", [])]}


def joy_to_fields(msg: Any, mapping: JoyMapping) -> dict[str, float]:
    """Raw axes/buttons plus whichever convenience fields the configured
    mapping actually covers (an out-of-range index is skipped, not an
    error -- a controller with fewer axes than configured just reports less)."""
    raw = joy_raw_fields(msg)
    fields: dict[str, float] = {}
    axes, buttons = raw["axes"], raw["buttons"]
    if mapping.left_right_axis is not None and 0 <= mapping.left_right_axis < len(axes):
        fields["joy_left_right"] = axes[mapping.left_right_axis]
    if mapping.forward_back_axis is not None and 0 <= mapping.forward_back_axis < len(axes):
        fields["joy_forward_back"] = axes[mapping.forward_back_axis]
    if mapping.deadman_button is not None and 0 <= mapping.deadman_button < len(buttons):
        fields["rb_deadman"] = buttons[mapping.deadman_button]
    return fields


# --- ODrive raw telemetry (Task 4) -------------------------------------------

ODRIVE_FIELD_NAMES = (
    "left_encoder_count", "right_encoder_count",
    "left_position_turns", "right_position_turns",
    "left_velocity_turns_s", "right_velocity_turns_s",
)


def extract_scalar(msg: Any) -> float:
    """Works uniformly across std_msgs/Float32, Float64, Int32, Int64 --
    they all expose `.data`."""
    value = getattr(msg, "data", None)
    if value is None:
        raise ValueError(f"message has no 'data' field to extract a scalar from: {msg!r}")
    return float(value)


# --- JointState (Task 9, optional/diagnostic only) ---------------------------

def joint_state_to_fields(msg: Any) -> dict[str, Any]:
    return {
        "names": list(getattr(msg, "name", [])),
        "positions": [float(v) for v in getattr(msg, "position", [])],
        "velocities": [float(v) for v in getattr(msg, "velocity", [])],
    }


# --- hardware sign diagnostic (Task 16, diagnostic-only, never production) --

@dataclass(frozen=True)
class SignCandidate:
    left_sign: float
    right_sign: float


DEFAULT_SIGN_CANDIDATE = SignCandidate(left_sign=-1.0, right_sign=1.0)


def apply_diagnostic_sign_candidate(
    left_velocity_turns_s: float, right_velocity_turns_s: float, candidate: SignCandidate = DEFAULT_SIGN_CANDIDATE,
) -> tuple[float, float]:
    """Diagnostic-only: what the raw ODrive velocities would look like
    under a candidate left/right sign flip. NEVER applied to stored raw
    telemetry (raw stays exactly as received, per the recorder's own
    immutability guarantee) and NEVER used to perform Schema 2.0 promotion
    -- see scripts/check_ros2_rover_interfaces.py, the only caller."""
    return left_velocity_turns_s * candidate.left_sign, right_velocity_turns_s * candidate.right_sign


# TODO(HARDWARE): The production m/s conversion is documented, not implemented:
#     wheel_velocity_mps = motor_turns_s / gear_ratio * pi * wheel_diameter_m
# This needs three confirmed hardware inputs, none of which exist yet and none
# of which are guessed here: (1) whether ODrive-reported turns are motor-shaft
# turns or wheel turns, (2) the gear ratio, (3) the driven wheel diameter.
# Until confirmed, raw ODrive telemetry is recorded as left/right_velocity_turns_s
# and Schema 2.0 promotion from it stays blocked (see docs/teleop_collection.md).


# =============================================================================
# Ros2TeleopBridge -- the one shared rclpy context/node/executor (Task 2)
# =============================================================================


@dataclass
class _CacheEntry:
    # timestamp_s is always the host-monotonic receipt clock used for
    # cross-topic alignment. A publisher header stamp is preserved separately
    # so unlike clock domains are never compared numerically.
    timestamp_s: float
    timestamp_source: str  # "receipt_alignment"
    value: Any
    received_at_s: float
    generation: int
    source_timestamp_s: Optional[float] = None
    source_timestamp_source: str = "none"  # "header" | "none"


class Ros2TeleopBridge:
    """Owns exactly one rclpy context, one Node, one executor + spin
    thread, and every subscription teleop collection or diagnostics need,
    with thread-safe latest-value caches keyed by a caller-chosen name.
    Camera callbacks (and every other callback) only store the raw message
    and a timestamp -- no decoding happens on the ROS thread (Task 15);
    decoding happens lazily in the adapter's own read()."""

    def __init__(self, node_name: str = "teleop_data_logger_bridge"):
        rclpy, Node = _require_rclpy()
        from rclpy.executors import SingleThreadedExecutor

        self._lock = threading.Lock()
        self._cache: dict[str, _CacheEntry] = {}
        self._subscriptions: dict[str, Any] = {}
        self._message_types: dict[str, Any] = {}
        self._generations: dict[str, int] = {}
        self._arrival_times: dict[str, deque[float]] = {}
        self._owns_rclpy_init = not rclpy.ok()
        if self._owns_rclpy_init:
            rclpy.init(args=None)
        self._node = Node(node_name)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._spin_thread = threading.Thread(target=self._executor.spin, name="ros2-teleop-bridge-spin", daemon=True)
        self._spin_thread.start()

    # --- generic subscribe/cache plumbing -----------------------------------

    def subscribe(self, key: str, topic: str, msg_type: Any, *, has_header: bool, qos: Any = None) -> None:
        """Subscribes `topic` (of `msg_type`) and caches the latest message
        under `key`. `has_header` picks the timestamp policy: True tries
        the message's own header.stamp first (Task 3); False always uses
        receipt time, since the message type has no header at all (every
        Twist and std_msgs scalar topic here -- Task 4/6)."""
        def _callback(msg: Any) -> None:
            now = time.monotonic()
            source_timestamp_s = None
            source_timestamp_source = "none"
            if has_header:
                header = getattr(msg, "header", None)
                stamp = getattr(header, "stamp", None) if header is not None else None
                source_timestamp_s = header_stamp_to_seconds(stamp) if stamp is not None else None
                if source_timestamp_s is not None:
                    source_timestamp_source = "header"
            with self._lock:
                generation = self._generations.get(key, 0) + 1
                self._generations[key] = generation
                self._arrival_times.setdefault(key, deque(maxlen=256)).append(now)
                self._cache[key] = _CacheEntry(
                    timestamp_s=now,
                    timestamp_source="receipt_alignment",
                    value=msg,
                    received_at_s=now,
                    generation=generation,
                    source_timestamp_s=source_timestamp_s,
                    source_timestamp_source=source_timestamp_source,
                )

        sub = self._node.create_subscription(msg_type, topic, _callback, qos if qos is not None else 10)
        self._subscriptions[key] = sub
        self._message_types[key] = msg_type

    def latest(self, key: str) -> Optional[_CacheEntry]:
        with self._lock:
            return self._cache.get(key)

    def arrival_times(self, key: str) -> list[float]:
        with self._lock:
            return list(self._arrival_times.get(key, ()))

    def rate_hz(self, key: str) -> Optional[float]:
        return _estimate_rate_hz(self.arrival_times(key))

    def observed_message_type_name(self, key: str) -> Optional[str]:
        entry = self.latest(key)
        if entry is None:
            return None
        msg = entry.value
        return f"{type(msg).__module__}.{type(msg).__name__}"

    def topic_publisher_count(self, topic: str) -> int:
        """0 if rclpy cannot answer yet (e.g. right after subscribing, before
        discovery completes) -- treated by callers as 'not confirmed', never
        as proof the topic is absent."""
        try:
            return len(self._node.get_publishers_info_by_topic(topic))
        except Exception:
            return 0

    def shutdown(self) -> None:
        """Safe to call multiple times, and safe to call even if start-up
        only partially completed."""
        try:
            self._executor.shutdown()
        except Exception:
            pass
        try:
            if self._spin_thread.is_alive() and threading.current_thread() is not self._spin_thread:
                self._spin_thread.join(timeout=2.0)
        except Exception:
            pass
        try:
            self._node.destroy_node()
        except Exception:
            pass
        if self._owns_rclpy_init:
            try:
                import rclpy

                rclpy.shutdown()
            except Exception:
                pass


def wait_for_sample(bridge: Ros2TeleopBridge, key: str, *, timeout_s: float, poll_interval_s: float = 0.02):
    """Wait for a cached sample and return callback receipt history.

    Rate estimation uses callback timestamps maintained by the bridge rather
    than this polling loop, avoiding aliasing a 20 Hz topic down to the poll
    rate.
    """
    deadline = time.monotonic() + timeout_s
    last_entry = None
    while True:
        entry = bridge.latest(key)
        if entry is not None:
            last_entry = entry
        if time.monotonic() >= deadline:
            break
        time.sleep(poll_interval_s)
    if hasattr(bridge, "arrival_times"):
        arrivals = bridge.arrival_times(key)
    else:
        arrivals = [last_entry.received_at_s] if last_entry is not None else []
    return last_entry, arrivals


def _estimate_rate_hz(received_at_s: list[float]) -> Optional[float]:
    if len(received_at_s) < 2:
        return None
    deltas = [b - a for a, b in zip(received_at_s, received_at_s[1:]) if b > a]
    if not deltas:
        return None
    mean_dt = sum(deltas) / len(deltas)
    return (1.0 / mean_dt) if mean_dt > 0 else None


# =============================================================================
# Concrete adapters (Task 3/4/7)
# =============================================================================


class Ros2CameraSource(CameraSource):
    """CameraSource over a sensor_msgs/Image topic. Front-left maps to
    /camera/left/image_raw and front-right to /camera/right/image_raw by
    convention, but the topic is always configured, never hard-coded
    (Task 3/11)."""

    def __init__(self, name: str, bridge: Ros2TeleopBridge, topic: str, *, optional: bool = False,
                device_id: Optional[str] = None, preflight_timeout_s: float = 3.0):
        _require_message_modules()
        import sensor_msgs.msg

        self.name = name
        self.optional = optional
        self.topic = topic
        self.message_type_name = "sensor_msgs/msg/Image"
        self.device_id = device_id or topic
        self.clock_source = "host_monotonic_receipt_alignment; ROS header retained diagnostically"
        self.last_timestamp_source: Optional[str] = None
        self.last_source_timestamp_s: Optional[float] = None
        self._last_generation_read = 0
        self._bridge = bridge
        self._preflight_timeout_s = preflight_timeout_s
        self._key = f"camera:{name}"
        bridge.subscribe(self._key, topic, sensor_msgs.msg.Image, has_header=True)

    def preflight(self) -> SourceStatus:
        if self._bridge.topic_publisher_count(self.topic) == 0:
            detail = f"no publisher seen yet on {self.topic}"
            entry, _ = wait_for_sample(self._bridge, self._key, timeout_s=self._preflight_timeout_s)
            if entry is None:
                return SourceStatus(self.name, ok=False, detail=detail, optional=self.optional)
        entry, _ = wait_for_sample(self._bridge, self._key, timeout_s=self._preflight_timeout_s)
        if entry is None:
            return SourceStatus(self.name, ok=False,
                                detail=f"no frame received on {self.topic} within {self._preflight_timeout_s}s",
                                optional=self.optional)
        try:
            image_message_to_rgb_array(entry.value)
        except Exception as exc:  # noqa: BLE001 -- surfaced as a preflight failure, not a crash
            return SourceStatus(self.name, ok=False, detail=f"received a frame on {self.topic} but could not decode it: {exc}",
                                optional=self.optional)
        return SourceStatus(self.name, ok=True,
                            detail=f"{self.topic} ({entry.timestamp_source} timestamp)", optional=self.optional)

    def read(self) -> Optional[CameraFrame]:
        entry = self._bridge.latest(self._key)
        if entry is None or entry.generation == self._last_generation_read:
            return None
        self._last_generation_read = entry.generation
        self.last_timestamp_source = entry.source_timestamp_source
        self.last_source_timestamp_s = entry.source_timestamp_s
        image = image_message_to_rgb_array(entry.value)
        return CameraFrame(
            camera_name=self.name,
            timestamp_s=entry.timestamp_s,
            device_id=self.device_id,
            image=image,
        )



class Ros2OdriveTelemetrySource(RobotStateSource):
    """Read-only aggregate over six independently published ODrive scalars.

    All persisted timestamps use host-monotonic callback receipt time. A
    snapshot is emitted at most once per new generation signature and only
    when every required field is present within max_skew_s, preventing stale
    mixed-age rows from looking coherent.
    """

    declared_fields = ODRIVE_FIELD_NAMES

    def __init__(
        self,
        name: str,
        bridge: Ros2TeleopBridge,
        topics: dict[str, Any],
        *,
        msg_type_name: str = "std_msgs/Float32",
        preflight_timeout_s: float = 3.0,
        max_skew_s: float = 0.075,
    ):
        missing = [f for f in ODRIVE_FIELD_NAMES if f not in topics]
        if missing:
            raise ValueError(
                f"Ros2OdriveTelemetrySource requires a topic for every one of {ODRIVE_FIELD_NAMES}; missing {missing}"
            )
        if max_skew_s < 0:
            raise ValueError("max_skew_s must be >= 0")

        self.name = name
        self.clock_source = "host_monotonic_receipt_alignment"
        self._bridge = bridge
        self._preflight_timeout_s = preflight_timeout_s
        self._max_skew_s = max_skew_s
        self._keys = {f: f"odrive:{f}" for f in ODRIVE_FIELD_NAMES}
        self._last_generation_signature: Optional[tuple[int, ...]] = None
        self._topics: dict[str, str] = {}
        self._message_types_by_field: dict[str, str] = {}

        for field_name, spec in topics.items():
            if isinstance(spec, str):
                topic = spec
                field_type_name = msg_type_name
            elif isinstance(spec, dict):
                topic = str(spec.get("topic") or "")
                field_type_name = str(spec.get("message_type") or msg_type_name)
            else:
                raise ValueError(f"ODrive topic spec for {field_name!r} must be a string or mapping")
            if not topic:
                raise ValueError(f"ODrive topic for {field_name!r} is empty")
            self._topics[field_name] = topic
            self._message_types_by_field[field_name] = field_type_name
            bridge.subscribe(
                self._keys[field_name],
                topic,
                resolve_message_type(field_type_name),
                has_header=False,
            )

        self.message_type_name = ",".join(sorted(set(self._message_types_by_field.values())))

    @property
    def topic(self) -> str:
        return ",".join(f"{f}={t}" for f, t in sorted(self._topics.items()))

    def preflight(self) -> SourceStatus:
        missing_publishers = [
            f for f, topic in self._topics.items()
            if self._bridge.topic_publisher_count(topic) == 0
        ]
        rates: list[float] = []
        for f in ODRIVE_FIELD_NAMES:
            wait_for_sample(self._bridge, self._keys[f], timeout_s=self._preflight_timeout_s)
            rate = self._bridge.rate_hz(self._keys[f])
            if rate is not None:
                rates.append(rate)

        sample = self.read()
        if sample is None:
            entries = [self._bridge.latest(self._keys[f]) for f in ODRIVE_FIELD_NAMES]
            if any(entry is None for entry in entries):
                detail = "not all telemetry fields have produced a sample"
            else:
                timestamps = [entry.timestamp_s for entry in entries if entry is not None]
                skew = max(timestamps) - min(timestamps)
                detail = f"latest telemetry snapshot exceeds max_skew_s={self._max_skew_s:.3f} (skew={skew:.3f}s)"
            if missing_publishers:
                detail += f"; no publisher for {missing_publishers}"
            return SourceStatus(self.name, ok=False, detail=detail)

        non_finite = [f for f, v in sample.fields.items() if v is None or not math.isfinite(v)]
        if non_finite:
            return SourceStatus(self.name, ok=False, detail=f"non-finite/missing values: {non_finite}")
        rate_text = f", approx {sum(rates) / len(rates):.1f} Hz" if rates else ""
        return SourceStatus(self.name, ok=True, detail=f"coherent snapshot at t={sample.timestamp_s:.3f}{rate_text}")

    def read(self) -> Optional[StateSample]:
        entries = [self._bridge.latest(self._keys[f]) for f in ODRIVE_FIELD_NAMES]
        if any(entry is None for entry in entries):
            return None
        resolved = [entry for entry in entries if entry is not None]
        signature = tuple(entry.generation for entry in resolved)
        if signature == self._last_generation_signature:
            return None

        timestamps = [entry.timestamp_s for entry in resolved]
        if max(timestamps) - min(timestamps) > self._max_skew_s:
            return None

        fields = {
            field_name: extract_scalar(entry.value)
            for field_name, entry in zip(ODRIVE_FIELD_NAMES, resolved)
        }
        self._last_generation_signature = signature
        return StateSample(timestamp_s=max(timestamps), fields=fields)


class Ros2TwistCommandSource(TeleopCommandSource):
    """TeleopCommandSource over ONE configured Twist topic -- by default
    /cmd_vel_joy ("operator_requested_twist", Task 8). Always reports
    kind="operator_requested": this adapter never claims to know what the
    motor controller actually accepted, since that mapping is unverified
    (Task 7/8)."""

    def __init__(self, name: str, bridge: Ros2TeleopBridge, topic: str, *, preflight_timeout_s: float = 3.0):
        _require_message_modules()
        import geometry_msgs.msg

        self.name = name
        self.topic = topic
        self.message_type_name = "geometry_msgs/msg/Twist"
        self.clock_source = "ros2_receipt_time (geometry_msgs/Twist has no header stamp)"
        self._bridge = bridge
        self._preflight_timeout_s = preflight_timeout_s
        self._key = f"twist:{name}"
        self._last_generation_read = 0
        bridge.subscribe(self._key, topic, geometry_msgs.msg.Twist, has_header=False)

    def preflight(self) -> SourceStatus:
        entry, received = wait_for_sample(self._bridge, self._key, timeout_s=self._preflight_timeout_s)
        if entry is None:
            publisher_note = "" if self._bridge.topic_publisher_count(self.topic) else " (no publisher seen either)"
            return SourceStatus(self.name, ok=False,
                                detail=f"no command received on {self.topic} within {self._preflight_timeout_s}s "
                                       f"-- move the controller{publisher_note}")
        rate = self._bridge.rate_hz(self._key) or _estimate_rate_hz(received)
        rate_text = f", approx {rate:.1f} Hz" if rate else ""
        return SourceStatus(self.name, ok=True, detail=f"{self.topic} active{rate_text}")

    def read(self) -> Optional[CommandSample]:
        entry = self._bridge.latest(self._key)
        if entry is None:
            return None
        return CommandSample(timestamp_s=entry.timestamp_s, fields=twist_to_fields(entry.value), kind="operator_requested")