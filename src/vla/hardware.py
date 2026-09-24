"""Loader for configs/hardware.yaml -- a descriptive record of the physical
rover, not driver code. This module never imports a sensor SDK (no
`rplidar`, no ROS) and never will for Day 6: the RPLIDAR C1 is
navigation-owned, and the IMU is not a VLA input. `HardwareConfig` enforces
that boundary at load time (raises if hardware.yaml ever tries to flip
`lidar.vla_input`/`imu.vla_input` to true, or point the VLA at a camera
other than the front-left one) so the constraint can't silently drift.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

DEFAULT_HARDWARE_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "hardware.yaml"


@dataclass(frozen=True)
class CameraSpec:
    enabled: bool
    sensor_id: Optional[str]
    role: str


@dataclass(frozen=True)
class HardwareConfig:
    compute_platform: str
    camera_model: str
    baseline_m: float
    front_left: CameraSpec
    front_right: CameraSpec
    imu_model: str
    imu_enabled: bool
    imu_vla_input: bool
    lidar_model: str
    lidar_enabled: bool
    lidar_owner: str
    lidar_vla_input: bool
    primary_camera: str

    def __post_init__(self) -> None:
        if self.lidar_vla_input:
            raise ValueError(
                "hardware.yaml sets lidar.vla_input=true -- the RPLIDAR C1 is "
                "navigation-owned and must never feed the VLA model directly "
                "(Day 6 scope). If this is a deliberate future change, it needs "
                "a schema revision, not a config flip."
            )
        if self.imu_vla_input:
            raise ValueError(
                "hardware.yaml sets imu.vla_input=true -- the IMU is not a Day 6 "
                "VLA input."
            )
        if self.primary_camera != "front_left":
            raise ValueError(
                f"hardware.yaml's vla.primary_camera is {self.primary_camera!r}, "
                "expected 'front_left' for Day 6's single-camera baseline."
            )


def load_hardware_config(path: Path | None = None) -> HardwareConfig:
    path = Path(path) if path is not None else DEFAULT_HARDWARE_CONFIG_PATH
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))

    cameras = raw["cameras"]
    return HardwareConfig(
        compute_platform=raw["compute"]["platform"],
        camera_model=cameras["model"],
        baseline_m=float(cameras["baseline_m"]),
        front_left=CameraSpec(
            enabled=bool(cameras["front_left"]["enabled"]),
            sensor_id=cameras["front_left"]["sensor_id"],
            role=cameras["front_left"]["role"],
        ),
        front_right=CameraSpec(
            enabled=bool(cameras["front_right"]["enabled"]),
            sensor_id=cameras["front_right"]["sensor_id"],
            role=cameras["front_right"]["role"],
        ),
        imu_model=raw["imu"]["model"],
        imu_enabled=bool(raw["imu"]["enabled"]),
        imu_vla_input=bool(raw["imu"]["vla_input"]),
        lidar_model=raw["lidar"]["model"],
        lidar_enabled=bool(raw["lidar"]["enabled"]),
        lidar_owner=raw["lidar"]["owner"],
        lidar_vla_input=bool(raw["lidar"]["vla_input"]),
        primary_camera=raw["vla"]["primary_camera"],
    )
