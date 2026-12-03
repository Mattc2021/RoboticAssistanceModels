"""Requires a physical laptop webcam. Excluded from the default run.

    pytest -m teleop_hardware

Exercises the DEV-ONLY webcam source. Its frames are never rover data.
"""
import pytest

from vla.teleop.sources import WebcamDevCameraSource

# TODO(TEST): Add a ros2_hardware test that reads one real frame from /camera/left/image_raw
# through Ros2CameraSource (the rover's cameras are read over ROS2, not direct CSI).
# tests/vla/teleop/test_ros2_hardware_integration.py only covers the Twist command so far.
# This file only covers the DEV-ONLY laptop webcam.
pytestmark = pytest.mark.teleop_hardware


def test_webcam_dev_source_opens_and_returns_labelled_frame():
    source = WebcamDevCameraSource("front_left", index=0)
    status = source.preflight()
    if not status.ok:
        pytest.skip(f"no webcam at index 0: {status.detail}")
    try:
        frame = source.read()
        assert frame is not None
        assert frame.device_id == "laptop_webcam_dev"
        assert frame.image.ndim == 3
    finally:
        source.close()
