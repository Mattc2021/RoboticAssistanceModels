"""Tests configs/hardware.yaml loading, and the architecture boundary it's
meant to guarantee: LiDAR/IMU never reach the VLA model, the action space
stays 2-D, and front_left is the primary camera. These are exactly the
three assertions the spec calls out explicitly -- kept as real, executable
tests rather than only a comment.
"""
from pathlib import Path

import pytest

from vla.hardware import CameraSpec, HardwareConfig, DEFAULT_HARDWARE_CONFIG_PATH, load_hardware_config


def test_default_hardware_config_path_points_at_real_file():
    assert DEFAULT_HARDWARE_CONFIG_PATH.is_file()


def test_hardware_config_loads_expected_values():
    config = load_hardware_config()
    assert config.compute_platform == "jetson_orin_nano"
    assert config.camera_model == "waveshare_imx219_83_stereo"
    assert config.baseline_m == pytest.approx(0.060)
    assert config.imu_model == "icm20948"
    assert config.lidar_model == "slamtec_rplidar_c1"
    assert config.lidar_owner == "navigation"


def test_sensor_ids_are_null_until_orin_bringup():
    config = load_hardware_config()
    assert config.front_left.sensor_id is None
    assert config.front_right.sensor_id is None


def test_camera_roles():
    config = load_hardware_config()
    assert config.front_left.role == "primary_vla_camera"
    assert config.front_right.role == "auxiliary_camera"
    assert config.front_left.enabled is True
    assert config.front_right.enabled is True


# --- the architecture boundary itself -----------------------------------------


def test_lidar_is_not_a_vla_input():
    config = load_hardware_config()
    assert config.lidar_vla_input is False


def test_imu_is_not_a_vla_input():
    config = load_hardware_config()
    assert config.imu_vla_input is False


def test_primary_camera_is_front_left():
    config = load_hardware_config()
    assert config.primary_camera == "front_left"


def test_hardware_config_rejects_lidar_as_vla_input():
    with pytest.raises(ValueError):
        HardwareConfig(
            compute_platform="jetson_orin_nano", camera_model="x", baseline_m=0.06,
            front_left=CameraSpec(True, None, "primary_vla_camera"),
            front_right=CameraSpec(True, None, "auxiliary_camera"),
            imu_model="icm20948", imu_enabled=True, imu_vla_input=False,
            lidar_model="slamtec_rplidar_c1", lidar_enabled=True, lidar_owner="navigation",
            lidar_vla_input=True, primary_camera="front_left",
        )


def test_hardware_config_rejects_wrong_primary_camera():
    with pytest.raises(ValueError):
        HardwareConfig(
            compute_platform="jetson_orin_nano", camera_model="x", baseline_m=0.06,
            front_left=CameraSpec(True, None, "primary_vla_camera"),
            front_right=CameraSpec(True, None, "auxiliary_camera"),
            imu_model="icm20948", imu_enabled=True, imu_vla_input=False,
            lidar_model="slamtec_rplidar_c1", lidar_enabled=True, lidar_owner="navigation",
            lidar_vla_input=False, primary_camera="front_right",
        )


FORBIDDEN_IMPORT_PREFIXES = (
    "import rplidar", "from rplidar",
    "import rclpy", "from rclpy",
    "import rospy", "from rospy",
    "import navigation", "from navigation",
    "import serial", "from serial",  # motor-driver / raw hardware serial control
)


def test_no_lidar_sdk_import_anywhere_under_src_vla():
    """Static guard: nothing under src/vla/ (recursively -- includes
    converters/, sim/) imports a LiDAR SDK, ROS1 client library, the
    navigation package, or a raw serial/motor-driver library. The RPLIDAR
    model name string ('slamtec_rplidar_c1') legitimately appears as config
    data in hardware.py/tests -- this only flags an actual import
    statement.

    `src/vla/teleop/ros2_sources.py` is the one deliberate, documented
    exception to the rclpy prefix: it is the sole module allowed to import
    rclpy/ROS2 message packages, and only lazily (inside functions/methods,
    never at module scope -- see its own module docstring and
    test_ros2_sources.py's "module imports without ROS2 installed" test).
    It reads camera/telemetry/joystick/twist topics for teleop data
    collection; it does not touch LiDAR, IMU, navigation, or raw serial
    motor control, and the guard below still enforces that for this file
    too."""
    vla_src = Path(__file__).resolve().parents[2] / "src" / "vla"
    ros2_exception_path = vla_src / "teleop" / "ros2_sources.py"
    offending = []
    for py_file in vla_src.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        allowed_here = ("import rclpy", "from rclpy") if py_file == ros2_exception_path else ()
        for line in text.splitlines():
            stripped = line.strip()
            if any(stripped.startswith(prefix) for prefix in FORBIDDEN_IMPORT_PREFIXES):
                if stripped.startswith(allowed_here):
                    continue
                offending.append(f"{py_file.relative_to(vla_src)}: {stripped}")
    assert offending == []


def test_ros2_sources_module_never_imports_rclpy_at_module_scope():
    """The guard test above allows rclpy imports only in ros2_sources.py,
    trusting that they are lazy (function-scoped). This confirms that trust
    with a real AST check rather than just a comment -- a module-level
    `import rclpy` would make the whole teleop package fail to import on
    every non-ROS dev machine, which is exactly what the lazy-import design
    exists to avoid."""
    import ast

    path = Path(__file__).resolve().parents[2] / "src" / "vla" / "teleop" / "ros2_sources.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    module_level_names = []
    for node in tree.body:  # tree.body is only module-level statements, not nested ones
        if isinstance(node, ast.Import):
            module_level_names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module_level_names.append(node.module)
    forbidden = {"rclpy", "sensor_msgs", "sensor_msgs.msg", "geometry_msgs", "geometry_msgs.msg",
                "std_msgs", "std_msgs.msg", "cv_bridge"}
    assert not (forbidden & set(module_level_names))


def test_lerobot_adapter_frames_never_contain_a_lidar_key():
    """The concrete version of `assert "lidar" not in initial_model_inputs`
    from the spec, run against the real fixture episode's real LeRobot
    frame output."""
    from vla.episode import load_episode
    from vla.lerobot_adapter import episode_to_lerobot_frames

    fixture = Path(__file__).resolve().parent / "fixtures" / "simple_rover_episode"
    episode = load_episode(fixture)
    frames = episode_to_lerobot_frames(episode)
    initial_model_inputs = set(frames[0].keys())
    assert not any("lidar" in key.lower() for key in initial_model_inputs)


def test_action_dimension_is_two():
    from vla.schemas import ACTION_FIELDS
    assert len(ACTION_FIELDS) == 2


def test_vla_config_primary_camera_matches_hardware_config():
    from vla.config import load_vla_config

    hardware = load_hardware_config()
    vla_config = load_vla_config()
    assert vla_config.cameras[0] == hardware.primary_camera
