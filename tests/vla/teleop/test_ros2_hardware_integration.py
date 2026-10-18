"""Real, expensive test against an actual ROS2 graph (rclpy + the rover's
nodes/topics). Requires a sourced ROS2 installation and a live graph publishing
geometry_msgs/Twist on /cmd_vel_joy -- run explicitly with
`pytest -m ros2_hardware`. Never runs under the default `pytest` (see
pyproject.toml's addopts and the ros2_hardware marker registration).

On any machine without rclpy (every dev machine used in this project so far),
this test skips with a clear reason rather than failing -- that is the
intended, honest status until this is actually run against the rover.
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.ros2_hardware


def test_twist_command_source_reads_a_real_cmd_vel_joy_sample():
    try:
        import rclpy  # noqa: F401
    except ImportError:
        pytest.skip("rclpy is not installed on this machine -- run this on the rover/dev laptop with ROS2 sourced")

    from vla.teleop.ros2_sources import Ros2TeleopBridge, Ros2TwistCommandSource

    bridge = Ros2TeleopBridge("pytest_ros2_hardware_integration")
    try:
        source = Ros2TwistCommandSource("teleop_input", bridge, "/cmd_vel_joy", preflight_timeout_s=5.0)
        status = source.preflight()
        if not status.ok:
            pytest.skip(f"no live /cmd_vel_joy publisher -- move the joystick and re-run: {status.detail}")
        sample = source.read()
        assert sample is not None
        assert "linear_velocity_mps" in sample.fields
        assert "angular_velocity_radps" in sample.fields
        assert sample.kind == "operator_requested"
    finally:
        bridge.shutdown()
