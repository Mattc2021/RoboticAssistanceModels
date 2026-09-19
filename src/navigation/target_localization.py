"""Enrich the existing TargetObservation with RGB-D localization fields."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Sequence

import numpy as np

from tracking.target_manager import TargetObservation


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.fx, self.fy, self.cx, self.cy)):
            raise ValueError("camera intrinsics must be finite")
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("fx and fy must be positive")


@dataclass(frozen=True)
class LocalizationConfig:
    min_depth_m: float = 0.15
    max_depth_m: float = 10.0
    center_fraction: float = 0.5
    minimum_valid_pixels: int = 4

    def __post_init__(self) -> None:
        if self.min_depth_m < 0 or self.max_depth_m <= self.min_depth_m:
            raise ValueError("invalid depth range")
        if not 0 < self.center_fraction <= 1:
            raise ValueError("center_fraction must be in (0, 1]")
        if self.minimum_valid_pixels < 1:
            raise ValueError("minimum_valid_pixels must be positive")


@dataclass(frozen=True)
class RigidTransform:
    matrix: np.ndarray

    def __post_init__(self) -> None:
        matrix = np.asarray(self.matrix, dtype=float)
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            raise ValueError("transform must be a finite 4x4 matrix")
        if not np.allclose(matrix[3], (0, 0, 0, 1), atol=1e-7):
            raise ValueError("invalid homogeneous transform")
        rotation = matrix[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
            raise ValueError("rotation must be orthonormal")
        if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6):
            raise ValueError("rotation determinant must be +1")
        object.__setattr__(self, "matrix", matrix)

    @classmethod
    def identity(cls) -> "RigidTransform":
        return cls(np.eye(4))

    @classmethod
    def from_translation_yaw(
        cls, x: float, y: float, z: float = 0.0, yaw_radians: float = 0.0
    ) -> "RigidTransform":
        c, s = math.cos(yaw_radians), math.sin(yaw_radians)
        return cls(np.array([
            [c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1]
        ], dtype=float))

    def apply(self, point_xyz: Sequence[float]) -> np.ndarray:
        point = np.asarray(point_xyz, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError("point must contain three finite values")
        return (self.matrix @ np.append(point, 1.0))[:3]


def _sample_depth(depth_m, bbox_xyxy, config):
    depth = np.asarray(depth_m, dtype=float)
    if depth.ndim != 2 or depth.size == 0:
        raise ValueError("depth_m must be a non-empty 2-D array")
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("invalid bbox")
    height, width = depth.shape
    left, right = max(0, int(math.floor(x1))), min(width, int(math.ceil(x2)))
    top, bottom = max(0, int(math.floor(y1))), min(height, int(math.ceil(y2)))
    if right <= left or bottom <= top:
        raise ValueError("bbox does not overlap depth image")
    u, v = (left + right - 1) / 2, (top + bottom - 1) / 2
    sw = max(1, int(math.ceil((right - left) * config.center_fraction)))
    sh = max(1, int(math.ceil((bottom - top) * config.center_fraction)))
    sl, st = max(left, int(u - sw / 2)), max(top, int(v - sh / 2))
    region = depth[st:min(bottom, st + sh), sl:min(right, sl + sw)]
    valid = region[np.isfinite(region) & (region >= config.min_depth_m) & (region <= config.max_depth_m)]
    if valid.size < config.minimum_valid_pixels:
        raise ValueError("not enough valid depth pixels")
    return u, v, float(np.median(valid))


def enrich_target_observation(
    observation: TargetObservation,
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    camera_to_robot: RigidTransform,
    robot_to_map: RigidTransform,
    config: LocalizationConfig | None = None,
) -> TargetObservation:
    """Return a new observation with depth and camera/robot/map xyz populated."""
    if observation.bbox_xyxy is None or not observation.tracking_success:
        raise ValueError("a successful TargetObservation with a bbox is required")
    if depth_m.shape != (observation.frame_height, observation.frame_width):
        raise ValueError("depth image must be aligned to the tracked RGB frame")
    u, v, z = _sample_depth(depth_m, observation.bbox_xyxy, config or LocalizationConfig())
    camera = np.array([(u - intrinsics.cx) * z / intrinsics.fx,
                       (v - intrinsics.cy) * z / intrinsics.fy, z])
    robot = camera_to_robot.apply(camera)
    map_point = robot_to_map.apply(robot)
    return replace(
        observation,
        depth_m=z,
        position_camera_xyz=tuple(float(x) for x in camera),
        position_robot_xyz=tuple(float(x) for x in robot),
        position_map_xyz=tuple(float(x) for x in map_point),
    )
