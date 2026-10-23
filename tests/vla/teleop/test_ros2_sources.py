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


# --- diagnostic sign-candidate helper (Task 16) -----------------------------------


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


# --- thread-safety of the cache dict itself (Task 19) -----------------------------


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
    assert all_generations_advanced((1, 1, 1), (1, 1, 1)) is False
