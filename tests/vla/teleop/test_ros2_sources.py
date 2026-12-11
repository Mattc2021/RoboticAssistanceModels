"""ROS2 adapter layer: pure parsing/conversion functions and the bridge's
polling/rate-estimation helpers, all exercised with plain Python stand-in
objects -- none of this requires rclpy or a real ROS2 graph to be
installed. The module itself (src/vla/teleop/ros2_sources.py) must also
stay importable on a machine with no ROS2 installation at all, which this
dev machine is -- that absence is used directly below as a real test of
the lazy-import error path, not a mock.
"""
from __future__ import annotations

import math
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from vla.teleop.ros2_sources import (
    DEFAULT_SIGN_CANDIDATE,
    ODRIVE_FIELD_NAMES,
    Ros2NotAvailableError,
    SignCandidate,
    _CacheEntry,
    _estimate_rate_hz,
    all_generations_advanced,
    apply_diagnostic_sign_candidate,
    extract_scalar,
    header_stamp_to_seconds,
    image_message_to_rgb_array,
    joint_state_to_fields,
    joy_raw_fields,
    joy_to_fields,
    resolve_message_type,
    resolve_timestamp,
    twist_to_fields,
    JoyMapping,
    wait_for_sample,
)


# --- module import / lazy-dependency error path ------------------------------


def test_module_imports_without_ros2_installed():
    # If this test file could even be collected, the module already imported cleanly
    # (no rclpy/sensor_msgs/geometry_msgs/cv_bridge import at module scope).
    import vla.teleop.ros2_sources  # noqa: F401


def test_bridge_construction_without_rclpy_raises_clear_error():
    import vla.teleop.ros2_sources as mod

    try:
        import rclpy  # noqa: F401
        pytest.skip("rclpy is actually installed on this machine; this path is not exercised")
    except ImportError:
        pass
    with pytest.raises(Ros2NotAvailableError, match="rclpy"):
        mod.Ros2TeleopBridge("test_bridge")


def test_resolve_message_type_rejects_bad_name():
    with pytest.raises(ValueError, match="Unrecognized"):
        resolve_message_type("not_a_valid_type_name")


def test_resolve_message_type_without_ros2_raises_clear_error():
    try:
        import std_msgs.msg  # noqa: F401
        pytest.skip("std_msgs is actually installed on this machine; this path is not exercised")
    except ImportError:
        pass
    with pytest.raises(Ros2NotAvailableError):
        resolve_message_type("std_msgs/Float32")


# --- timestamps ----------------------------------------------------------------


def test_header_stamp_to_seconds_combines_sec_and_nanosec():
    stamp = SimpleNamespace(sec=5, nanosec=500_000_000)
    assert header_stamp_to_seconds(stamp) == pytest.approx(5.5)


def test_header_stamp_to_seconds_treats_zero_zero_as_uninitialized():
    assert header_stamp_to_seconds(SimpleNamespace(sec=0, nanosec=0)) is None


def test_resolve_timestamp_prefers_header_when_set():
    msg = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=10, nanosec=0)))
    ts, source = resolve_timestamp(msg, receipt_time_s=999.0)
    assert ts == 10.0 and source == "header"


def test_resolve_timestamp_falls_back_to_receipt_when_header_zero():
    msg = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0)))
    ts, source = resolve_timestamp(msg, receipt_time_s=42.0)
    assert ts == 42.0 and source == "receipt"


def test_resolve_timestamp_falls_back_when_no_header_at_all():
    msg = SimpleNamespace(linear=SimpleNamespace(x=1.0), angular=SimpleNamespace(z=0.0))
    ts, source = resolve_timestamp(msg, receipt_time_s=7.0)
    assert ts == 7.0 and source == "receipt"


# --- image decoding --------------------------------------------------------------


def _fake_image_msg(encoding: str, height: int, width: int, fill):
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}[encoding]
    data = np.zeros((height, width, channels), dtype=np.uint8)
    data[:] = fill
    return SimpleNamespace(encoding=encoding, height=height, width=width, data=data.tobytes())


def test_rgb8_passes_through_unchanged():
    msg = _fake_image_msg("rgb8", 2, 3, fill=[10, 20, 30])
    out = image_message_to_rgb_array(msg)
    assert out.shape == (2, 3, 3)
    assert tuple(out[0, 0]) == (10, 20, 30)


def test_bgr8_is_channel_reversed_to_rgb():
    msg = _fake_image_msg("bgr8", 2, 3, fill=[30, 20, 10])  # stored as B,G,R
    out = image_message_to_rgb_array(msg)
    assert tuple(out[0, 0]) == (10, 20, 30)  # R,G,B


def test_rgba8_drops_alpha():
    msg = _fake_image_msg("rgba8", 1, 1, fill=[1, 2, 3, 255])
    out = image_message_to_rgb_array(msg)
    assert out.shape == (1, 1, 3)
    assert tuple(out[0, 0]) == (1, 2, 3)


def test_bgra8_reorders_and_drops_alpha():
    msg = _fake_image_msg("bgra8", 1, 1, fill=[3, 2, 1, 255])  # B,G,R,A
    out = image_message_to_rgb_array(msg)
    assert tuple(out[0, 0]) == (1, 2, 3)


def test_mono8_is_replicated_across_three_channels():
    msg = _fake_image_msg("mono8", 1, 2, fill=[200])
    out = image_message_to_rgb_array(msg)
    assert out.shape == (1, 2, 3)
    assert tuple(out[0, 0]) == (200, 200, 200)


def test_too_short_payload_raises_rather_than_silently_reshaping():
    msg = SimpleNamespace(encoding="rgb8", height=10, width=10, data=b"\x00" * 3)
    with pytest.raises(ValueError, match="too short"):
        image_message_to_rgb_array(msg)


def test_unknown_encoding_falls_back_to_cv_bridge_factory():
    calls = []

    class FakeBridge:
        def imgmsg_to_cv2(self, msg, desired_encoding):
            calls.append((msg, desired_encoding))
            return np.zeros((2, 2, 3), dtype=np.uint8)

    msg = SimpleNamespace(encoding="yuv422", height=2, width=2, data=b"\x00" * 16)
    out = image_message_to_rgb_array(msg, cv_bridge_factory=FakeBridge)
    assert out.shape == (2, 2, 3)
    assert calls and calls[0][1] == "rgb8"


def test_unknown_encoding_without_cv_bridge_raises_clear_error():
    try:
        import cv_bridge  # noqa: F401
        pytest.skip("cv_bridge is actually installed on this machine; this path is not exercised")
    except ImportError:
        pass
    msg = SimpleNamespace(encoding="yuv422", height=2, width=2, data=b"\x00" * 16)
    with pytest.raises(Ros2NotAvailableError):
        image_message_to_rgb_array(msg)


# --- Twist ------------------------------------------------------------------------


def test_twist_to_fields_reads_linear_x_and_angular_z():
    msg = SimpleNamespace(linear=SimpleNamespace(x=1.5), angular=SimpleNamespace(z=-0.25))
    assert twist_to_fields(msg) == {"linear_velocity_mps": 1.5, "angular_velocity_radps": -0.25}


# --- Joy -----------------------------------------------------------------------------


def test_joy_raw_fields_reports_all_axes_and_buttons():
    msg = SimpleNamespace(axes=[0.1, -0.2, 0.0], buttons=[0, 1])
    raw = joy_raw_fields(msg)
    assert raw == {"axes": [0.1, -0.2, 0.0], "buttons": [0.0, 1.0]}


def test_joy_to_fields_applies_configured_mapping():
    msg = SimpleNamespace(axes=[0.1, -0.2], buttons=[0, 1])
    mapping = JoyMapping(left_right_axis=0, forward_back_axis=1, deadman_button=1)
    fields = joy_to_fields(msg, mapping)
    assert fields == {"joy_left_right": 0.1, "joy_forward_back": -0.2, "rb_deadman": 1.0}


def test_joy_to_fields_skips_out_of_range_indices_rather_than_erroring():
    msg = SimpleNamespace(axes=[0.1], buttons=[])
    mapping = JoyMapping(left_right_axis=0, forward_back_axis=5, deadman_button=0)
    fields = joy_to_fields(msg, mapping)
    assert fields == {"joy_left_right": 0.1}


def test_joy_to_fields_with_no_mapping_returns_no_convenience_fields():
    msg = SimpleNamespace(axes=[0.1], buttons=[1])
    assert joy_to_fields(msg, JoyMapping()) == {}


# --- ODrive scalar extraction -----------------------------------------------------


def test_extract_scalar_reads_data_field():
    assert extract_scalar(SimpleNamespace(data=3.5)) == 3.5


def test_extract_scalar_without_data_field_raises():
    with pytest.raises(ValueError, match="no 'data' field"):
        extract_scalar(SimpleNamespace(not_data=1.0))


def test_odrive_field_names_has_six_fields_for_both_wheels():
    assert len(ODRIVE_FIELD_NAMES) == 6
    assert "left_velocity_turns_s" in ODRIVE_FIELD_NAMES
    assert "right_velocity_turns_s" in ODRIVE_FIELD_NAMES


# --- JointState (diagnostic only) -------------------------------------------------


def test_joint_state_to_fields_reads_names_positions_velocities():
    msg = SimpleNamespace(name=["left_wheel", "right_wheel"], position=[1.0, 2.0], velocity=[0.1, 0.2])
    fields = joint_state_to_fields(msg)
    assert fields == {"names": ["left_wheel", "right_wheel"], "positions": [1.0, 2.0], "velocities": [0.1, 0.2]}


# --- diagnostic sign-candidate helper ---------------------------------------------


def test_default_sign_candidate_flips_only_left():
    left, right = apply_diagnostic_sign_candidate(2.0, 3.0, DEFAULT_SIGN_CANDIDATE)
    assert left == -2.0 and right == 3.0


def test_sign_candidate_is_diagnostic_only_and_never_mutates_input_types():
    candidate = SignCandidate(left_sign=1.0, right_sign=-1.0)
    left, right = apply_diagnostic_sign_candidate(5.0, 5.0, candidate)
    assert (left, right) == (5.0, -5.0)


# --- bridge-level polling/rate helpers, via a fake bridge (no rclpy needed) -------


class _FakeBridge:
    """Implements only what wait_for_sample needs: .latest(key) -> entry-like
    or None. This is enough to test the polling/rate-estimation logic without
    any real rclpy subscription."""

    def __init__(self):
        self._lock = threading.Lock()
        self._entries: dict[str, _CacheEntry] = {}

    def push(self, key: str, *, timestamp_s: float, value, received_at_s: float):
        with self._lock:
            previous = self._entries.get(key)
            generation = 1 if previous is None else previous.generation + 1
            self._entries[key] = _CacheEntry(
                timestamp_s=timestamp_s,
                timestamp_source="receipt_alignment",
                value=value,
                received_at_s=received_at_s,
                generation=generation,
            )

    def latest(self, key: str):
        with self._lock:
            return self._entries.get(key)

    def arrival_times(self, key: str):
        with self._lock:
            entry = self._entries.get(key)
            return [] if entry is None else [entry.received_at_s]


def test_wait_for_sample_returns_none_on_timeout_when_nothing_arrives():
    bridge = _FakeBridge()
    entry, received = wait_for_sample(bridge, "missing", timeout_s=0.2, poll_interval_s=0.05)
    assert entry is None
    assert received == []


def test_wait_for_sample_returns_the_latest_value_once_available():
    bridge = _FakeBridge()
    bridge.push("k", timestamp_s=1.0, value="first", received_at_s=100.0)
    entry, received = wait_for_sample(bridge, "k", timeout_s=0.1, poll_interval_s=0.02)
    assert entry is not None and entry.value == "first"
    assert received == [100.0]


def test_wait_for_sample_returns_latest_arrival_history_from_bridge():
    bridge = _FakeBridge()

    def feeder():
        for i in range(3):
            time.sleep(0.03)
            bridge.push("k", timestamp_s=float(i), value=f"msg_{i}", received_at_s=float(i) * 0.05)

    thread = threading.Thread(target=feeder)
    thread.start()
    entry, received = wait_for_sample(bridge, "k", timeout_s=0.3, poll_interval_s=0.01)
    thread.join()
    assert entry is not None
    assert received == [entry.received_at_s]


def test_estimate_rate_hz_needs_at_least_two_samples():
    assert _estimate_rate_hz([1.0]) is None
    assert _estimate_rate_hz([]) is None


def test_estimate_rate_hz_computes_from_mean_interval():
    # 0.1s between each -> 10 Hz
    rate = _estimate_rate_hz([0.0, 0.1, 0.2, 0.3])
    assert rate == pytest.approx(10.0, rel=0.01)


def test_estimate_rate_hz_ignores_non_increasing_timestamps():
    assert _estimate_rate_hz([5.0, 5.0, 5.0]) is None


# --- thread-safety of the cache dict itself ---------------------------------------


def test_fake_bridge_cache_is_safe_under_concurrent_push_and_read():
    bridge = _FakeBridge()
    errors: list[Exception] = []

    def writer():
        for i in range(200):
            bridge.push("k", timestamp_s=float(i), value=i, received_at_s=float(i))

    def reader():
        for _ in range(200):
            try:
                bridge.latest("k")
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

    threads = [threading.Thread(target=writer), threading.Thread(target=reader), threading.Thread(target=reader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []

def test_image_decoder_respects_step_padding():
    from types import SimpleNamespace
    # 2x1 rgb image, each 3-byte pixel row padded to 4 bytes.
    msg = SimpleNamespace(
        encoding="rgb8",
        height=2,
        width=1,
        step=4,
        data=bytes([1, 2, 3, 99, 4, 5, 6, 88]),
    )
    arr = image_message_to_rgb_array(msg)
    assert arr.shape == (2, 1, 3)
    assert arr.tolist() == [[[1, 2, 3]], [[4, 5, 6]]]


def test_cache_entry_generation_increments_in_fake_bridge():
    bridge = _FakeBridge()
    bridge.push("k", timestamp_s=1.0, value="a", received_at_s=1.0)
    first = bridge.latest("k")
    bridge.push("k", timestamp_s=2.0, value="b", received_at_s=2.0)
    second = bridge.latest("k")
    assert second.generation == first.generation + 1

def test_all_generations_must_advance_before_new_odrive_snapshot():
    assert all_generations_advanced((1, 1, 1), None) is True
    assert all_generations_advanced((2, 2, 2), (1, 1, 1)) is True
    assert all_generations_advanced((2, 1, 2), (1, 1, 1)) is False


# --- stale preflight/pre-episode sample protection (reset_for_new_episode) --------
#
# Constructed via object.__new__ to exercise reset_for_new_episode()/read() in
# isolation, without needing rclpy to run the real __init__ (which subscribes
# through a real bridge). _FakeBridge supplies everything these two methods
# touch: .latest(key).


def _bare(cls, **attrs):
    instance = object.__new__(cls)
    for key, value in attrs.items():
        setattr(instance, key, value)
    return instance


def test_camera_source_reset_discards_a_sample_cached_before_episode_start():
    from vla.teleop.ros2_sources import Ros2CameraSource

    bridge = _FakeBridge()
    bridge.push("camera:front_left", timestamp_s=1.0, value=SimpleNamespace(stale=True), received_at_s=1.0)
    source = _bare(Ros2CameraSource, _bridge=bridge, _key="camera:front_left", name="front_left",
                  device_id="front_left", last_timestamp_source=None, last_source_timestamp_s=None,
                  _last_generation_read=0)

    # Before reset, the pre-existing (stale) sample would be treated as new.
    pre_reset_entry = bridge.latest("camera:front_left")
    assert pre_reset_entry.generation != source._last_generation_read

    source.reset_for_new_episode()
    assert source._last_generation_read == pre_reset_entry.generation

    # The stale sample alone must not produce a frame after reset.
    assert source.read() is None

    # Only a genuinely new (post-reset) arrival produces a frame.
    bridge.push("camera:front_left", timestamp_s=2.0, value=SimpleNamespace(stale=False), received_at_s=2.0)
    import vla.teleop.ros2_sources as ros2_sources_mod
    original_decode = ros2_sources_mod.image_message_to_rgb_array
    ros2_sources_mod.image_message_to_rgb_array = lambda msg: np.zeros((1, 1, 3), dtype=np.uint8)
    try:
        frame = source.read()
    finally:
        ros2_sources_mod.image_message_to_rgb_array = original_decode
    assert frame is not None
    assert frame.timestamp_s == 2.0


def test_twist_command_source_reset_discards_a_sample_cached_before_episode_start():
    from vla.teleop.ros2_sources import Ros2TwistCommandSource

    bridge = _FakeBridge()
    bridge.push("twist:teleop_input", timestamp_s=1.0, value=SimpleNamespace(linear=SimpleNamespace(x=9.0),
                                                                              angular=SimpleNamespace(z=9.0)),
               received_at_s=1.0)
    source = _bare(Ros2TwistCommandSource, _bridge=bridge, _key="twist:teleop_input", name="teleop_input",
                  _last_generation_read=0)

    source.reset_for_new_episode()
    assert source.read() is None  # the pre-episode command must never surface

    bridge.push("twist:teleop_input", timestamp_s=2.0, value=SimpleNamespace(linear=SimpleNamespace(x=0.5),
                                                                              angular=SimpleNamespace(z=-0.1)),
               received_at_s=2.0)
    sample = source.read()
    assert sample is not None
    assert sample.fields == {"linear_velocity_mps": 0.5, "angular_velocity_radps": -0.1}


def test_odrive_telemetry_reset_requires_every_field_to_refresh_before_next_snapshot():
    from vla.teleop.ros2_sources import Ros2OdriveTelemetrySource

    bridge = _FakeBridge()
    keys = {f: f"odrive:{f}" for f in ODRIVE_FIELD_NAMES}
    for f in ODRIVE_FIELD_NAMES:
        bridge.push(keys[f], timestamp_s=1.0, value=SimpleNamespace(data=1.0), received_at_s=1.0)

    source = _bare(Ros2OdriveTelemetrySource, _bridge=bridge, _keys=keys, name="robot_telemetry",
                  _max_skew_s=0.075, _last_generation_signature=None)

    source.reset_for_new_episode()
    assert source.read() is None  # all six fields are pre-episode; nothing has advanced yet

    # Refresh only five of six fields -- the sixth (still stale) must keep read() returning None.
    for f in ODRIVE_FIELD_NAMES[:-1]:
        bridge.push(keys[f], timestamp_s=2.0, value=SimpleNamespace(data=2.0), received_at_s=2.0)
    assert source.read() is None

    # Now refresh the last field too -- every field has advanced past its reset-time generation.
    bridge.push(keys[ODRIVE_FIELD_NAMES[-1]], timestamp_s=2.0, value=SimpleNamespace(data=2.0), received_at_s=2.0)
    sample = source.read()
    assert sample is not None
    assert all(v == 2.0 for v in sample.fields.values())


def test_odrive_telemetry_reset_with_nothing_cached_yet_allows_the_first_real_sample():
    from vla.teleop.ros2_sources import Ros2OdriveTelemetrySource

    bridge = _FakeBridge()
    keys = {f: f"odrive:{f}" for f in ODRIVE_FIELD_NAMES}
    source = _bare(Ros2OdriveTelemetrySource, _bridge=bridge, _keys=keys, name="robot_telemetry",
                  _max_skew_s=0.075, _last_generation_signature=None)

    source.reset_for_new_episode()  # nothing cached yet -- must not block the first legitimate sample
    assert source._last_generation_signature is None

    for f in ODRIVE_FIELD_NAMES:
        bridge.push(keys[f], timestamp_s=1.0, value=SimpleNamespace(data=1.0), received_at_s=1.0)
    assert source.read() is not None


# --- VlaSafetyNode, against a fake rclpy + geometry_msgs module tree ---------
#
# VlaSafetyNode had NO test coverage anywhere in this repo (not even the
# real-hardware-only tests in test_ros2_hardware_integration.py), which is
# exactly how a real Jetson runtime failure --
# "module 'geometry_msgs' has no attribute 'Twist'" -- shipped undetected:
# `import geometry_msgs.msg` followed by `self._geometry_msgs = geometry_msgs`
# binds the TOP-LEVEL geometry_msgs package (which has no Twist attribute of
# its own), not the geometry_msgs.msg submodule where Twist actually lives.
# `self._node.create_publisher(geometry_msgs.msg.Twist, ...)` right next to it
# uses the correct dotted path and always worked, which is why this bug only
# ever surfaced on the first real publish call, not at construction time.
#
# The fakes below install a minimal rclpy + geometry_msgs/sensor_msgs/std_msgs
# module tree into sys.modules (removed again by monkeypatch after the test)
# so VlaSafetyNode can be constructed and exercised with NO real ROS2
# installation. Critically, the fake top-level geometry_msgs module
# deliberately has no `Twist` attribute of its own (only geometry_msgs.msg
# does) -- this is what makes these tests fail against the buggy code with
# the exact same AttributeError seen on the Jetson, and pass once fixed.


class _FakeRclpyNode:
    def __init__(self, name):
        self.name = name
        self.publishers = []

    def create_publisher(self, msg_type, topic, qos):
        publisher = _FakeRclpyPublisher(msg_type, topic, qos)
        self.publishers.append(publisher)
        return publisher


class _FakeRclpyPublisher:
    def __init__(self, msg_type, topic, qos):
        self.msg_type = msg_type
        self.topic = topic
        self.qos = qos
        self.published = []

    def publish(self, msg):
        self.published.append(msg)


class _FakeTwist:
    def __init__(self):
        self.linear = SimpleNamespace(x=0.0, y=0.0, z=0.0)
        self.angular = SimpleNamespace(x=0.0, y=0.0, z=0.0)


def _install_fake_ros2_modules(monkeypatch):
    import sys
    import types

    fake_rclpy_node_module = types.ModuleType("rclpy.node")
    fake_rclpy_node_module.Node = _FakeRclpyNode

    fake_rclpy = types.ModuleType("rclpy")
    fake_rclpy.ok = lambda: True
    fake_rclpy.init = lambda args=None: None
    fake_rclpy.shutdown = lambda: None
    fake_rclpy.node = fake_rclpy_node_module

    fake_geometry_msgs_msg = types.ModuleType("geometry_msgs.msg")
    fake_geometry_msgs_msg.Twist = _FakeTwist
    fake_geometry_msgs = types.ModuleType("geometry_msgs")
    fake_geometry_msgs.msg = fake_geometry_msgs_msg
    # Deliberately NOT setting fake_geometry_msgs.Twist -- see module docstring above.

    fake_sensor_msgs_msg = types.ModuleType("sensor_msgs.msg")
    fake_sensor_msgs_msg.Image = type("Image", (), {})
    fake_sensor_msgs_msg.Joy = type("Joy", (), {})
    fake_sensor_msgs = types.ModuleType("sensor_msgs")
    fake_sensor_msgs.msg = fake_sensor_msgs_msg

    fake_std_msgs_msg = types.ModuleType("std_msgs.msg")
    fake_std_msgs = types.ModuleType("std_msgs")
    fake_std_msgs.msg = fake_std_msgs_msg

    for name, module in {
        "rclpy": fake_rclpy, "rclpy.node": fake_rclpy_node_module,
        "geometry_msgs": fake_geometry_msgs, "geometry_msgs.msg": fake_geometry_msgs_msg,
        "sensor_msgs": fake_sensor_msgs, "sensor_msgs.msg": fake_sensor_msgs_msg,
        "std_msgs": fake_std_msgs, "std_msgs.msg": fake_std_msgs_msg,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def _make_safety_node():
    from vla.deployment import SafetyWrapperConfig
    from vla.teleop.ros2_sources import VlaSafetyNode

    config = SafetyWrapperConfig(max_linear_velocity=1.0, max_angular_velocity=1.0, command_timeout_s=0.5)
    return VlaSafetyNode(config)


def test_vla_safety_node_constructs_without_real_rclpy(monkeypatch):
    _install_fake_ros2_modules(monkeypatch)
    node = _make_safety_node()
    assert len(node._node.publishers) == 1
    assert node._node.publishers[0].topic == "/cmd_vel_vla"


def test_vla_safety_node_publish_model_output_publishes_a_real_twist(monkeypatch):
    # This is the exact call path that raised "module 'geometry_msgs' has no
    # attribute 'Twist'" on the Jetson -- against the buggy code, this test
    # fails with that same AttributeError; it passes once self._geometry_msgs
    # is fixed to point at geometry_msgs.msg instead of the top-level package.
    _install_fake_ros2_modules(monkeypatch)
    node = _make_safety_node()
    node.note_camera_received(timestamp=100.0)
    node.note_state_received(timestamp=100.0)
    node.set_deadman(True)

    result = node.publish_model_output(0.3, 0.5, now=100.0)

    assert result.reason == "ok"
    published = node._publisher.published
    assert len(published) == 1
    assert isinstance(published[0], _FakeTwist)
    assert published[0].linear.x == pytest.approx(0.3)
    assert published[0].angular.z == pytest.approx(0.5)


def test_vla_safety_node_emergency_stop_publishes_a_zero_twist(monkeypatch):
    _install_fake_ros2_modules(monkeypatch)
    node = _make_safety_node()

    result = node.publish_emergency_stop()

    assert result.reason == "emergency_stop"
    published = node._publisher.published
    assert len(published) == 1
    assert isinstance(published[0], _FakeTwist)
    assert published[0].linear.x == 0.0
    assert published[0].angular.z == 0.0


def test_vla_safety_node_evaluate_model_output_never_publishes(monkeypatch):
    # Added for the live runner's compile-warmup health check:
    # evaluate_model_output must compute the IDENTICAL compute_safe_twist() decision as
    # publish_model_output but never call _publish_twist()/the real ROS2 publisher --
    # confirms /cmd_vel_vla stays the only, and only ever INTENTIONALLY, published topic.
    _install_fake_ros2_modules(monkeypatch)
    node = _make_safety_node()
    node.note_camera_received(timestamp=100.0)
    node.note_state_received(timestamp=100.0)
    node.set_deadman(True)

    result = node.evaluate_model_output(0.3, 0.5, now=100.0)

    assert result.reason == "ok"
    assert result.linear_velocity == pytest.approx(0.3)
    assert result.angular_velocity == pytest.approx(0.5)
    assert node._publisher.published == []


def test_vla_safety_node_evaluate_model_output_matches_publish_model_output_decision(monkeypatch):
    # Same inputs, same watchdog state -> the same SafeTwist decision either way (the
    # warmup health check must never diverge from what a real publish would have decided).
    _install_fake_ros2_modules(monkeypatch)
    node = _make_safety_node()
    node.note_camera_received(timestamp=100.0)
    node.note_state_received(timestamp=100.0)
    node.set_deadman(True)

    evaluated = node.evaluate_model_output(0.3, 0.5, now=100.0)
    published_result = node.publish_model_output(0.3, 0.5, now=100.0)

    assert evaluated == published_result
    assert len(node._publisher.published) == 1  # only the real publish call published anything


def test_vla_safety_node_evaluate_model_health_ignores_released_deadman(monkeypatch):
    # The actual bug fix: evaluate_model_health() must NOT reset/fail on a released
    # deadman when the call is otherwise healthy (finite + fresh) -- only
    # evaluate_model_output()/publish_model_output() enforce deadman.
    _install_fake_ros2_modules(monkeypatch)
    node = _make_safety_node()
    node.note_camera_received(timestamp=100.0)
    node.note_state_received(timestamp=100.0)
    node.set_deadman(False)

    health = node.evaluate_model_health(0.3, 0.5, now=100.0)
    output_eval = node.evaluate_model_output(0.3, 0.5, now=100.0)

    assert health.reason == "ok"
    assert output_eval.reason == "deadman_released"
    assert node._publisher.published == []  # neither call ever publishes


def test_vla_safety_node_evaluate_model_health_still_catches_staleness_and_invalid_output(monkeypatch):
    _install_fake_ros2_modules(monkeypatch)
    node = _make_safety_node()
    node.note_camera_received(timestamp=0.0)  # far in the past relative to now=100.0
    node.note_state_received(timestamp=100.0)
    node.set_deadman(False)

    stale = node.evaluate_model_health(0.3, 0.5, now=100.0)
    assert stale.reason == "stale_data"

    node.note_camera_received(timestamp=100.0)
    invalid = node.evaluate_model_health(float("nan"), 0.0, now=100.0)
    assert invalid.reason == "invalid_output"


def test_vla_safety_node_publish_model_output_still_enforces_deadman(monkeypatch):
    # Confirms the fix did not weaken the REAL publish path -- deadman is unaffected.
    _install_fake_ros2_modules(monkeypatch)
    node = _make_safety_node()
    node.note_camera_received(timestamp=100.0)
    node.note_state_received(timestamp=100.0)
    node.set_deadman(False)

    result = node.publish_model_output(0.3, 0.5, now=100.0)
    assert result.reason == "deadman_released"
    published = node._publisher.published
    assert len(published) == 1
    assert published[0].linear.x == 0.0 and published[0].angular.z == 0.0


def test_vla_safety_node_never_publishes_to_cmd_vel_or_cmd_vel_joy(monkeypatch):
    _install_fake_ros2_modules(monkeypatch)
    node = _make_safety_node()
    topics = {p.topic for p in node._node.publishers}
    assert topics == {"/cmd_vel_vla"}
    assert "/cmd_vel" not in topics and "/cmd_vel_joy" not in topics


# --- VlaSafetyNode fallback timestamps must share the ROS receipt clock domain ----
#
# A second real bug in this area: note_camera_received()/note_state_received()/
# publish_model_output() fell back to time.time() (wall-clock/epoch) when no
# timestamp was supplied, while every camera/state timestamp they're actually
# compared against comes from Ros2TeleopBridge's receipt callback
# (time.monotonic(), never wall-clock -- see that callback at the top of this
# file). Mixing the two silently produced ~epoch-sized "ages" and, in
# non-dry-run mode, would have made compute_safe_twist() classify every fresh
# sample as stale forever. These fallbacks are only reached when a caller
# omits the timestamp -- scripts/run_rover_vla.py always supplies one
# explicitly -- but they must still agree with the bridge's clock domain, not
# silently reintroduce epoch time, if anything ever calls them without one.


def test_vla_safety_node_camera_and_state_fallback_timestamps_use_monotonic_clock(monkeypatch):
    _install_fake_ros2_modules(monkeypatch)
    node = _make_safety_node()

    before = time.monotonic()
    node.note_camera_received()  # no explicit timestamp -> exercises the fallback
    node.note_state_received()
    after = time.monotonic()

    # If the fallback used time.time() (epoch, ~1.7e9), this would fail by a huge margin --
    # it would not land anywhere near [before, after] on the monotonic clock.
    assert before <= node._camera_timestamp <= after
    assert before <= node._state_timestamp <= after


def test_vla_safety_node_publish_model_output_now_fallback_uses_monotonic_clock(monkeypatch):
    _install_fake_ros2_modules(monkeypatch)
    node = _make_safety_node()
    receipt_time = 100.0
    node.note_camera_received(timestamp=receipt_time)
    node.note_state_received(timestamp=receipt_time)
    node.set_deadman(True)

    # Control both clock domains so the test cannot depend on clock resolution
    # or runner scheduling. Deliberately omit now to exercise the fallback.
    with monkeypatch.context() as clock:
        clock.setattr(time, "time", lambda: 1_700_000_000.0)
        clock.setattr(time, "monotonic", lambda: receipt_time + 0.1)
        fresh = node.publish_model_output(0.1, 0.1)

        # Advancing time without receiving new data must trip the watchdog.
        clock.setattr(time, "monotonic", lambda: receipt_time + node.config.command_timeout_s + 0.1)
        stale = node.publish_model_output(0.1, 0.1)

    assert fresh.reason == "ok"
    assert fresh.linear_velocity == pytest.approx(0.1)
    assert fresh.angular_velocity == pytest.approx(0.1)
    assert stale.reason == "stale_data"
    assert stale.linear_velocity == 0.0
    assert stale.angular_velocity == 0.0

    # Publication must never refresh a sensor's receipt timestamp.
    assert node._camera_timestamp == receipt_time
    assert node._state_timestamp == receipt_time
    published = node._publisher.published
    assert len(published) == 2
    assert published[0].linear.x == pytest.approx(0.1)
    assert published[0].angular.z == pytest.approx(0.1)
    assert published[1].linear.x == 0.0
    assert published[1].angular.z == 0.0
