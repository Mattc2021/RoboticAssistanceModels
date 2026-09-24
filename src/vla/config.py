"""Loader for configs/vla.yaml. Keeps model/device/dataset/inputs/outputs/
training/schema/hardware-feature settings in one place instead of scattered
constants, so robot-specific values (action bounds especially) can change
without touching code.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "vla.yaml"


@dataclass(frozen=True)
class ActionLimits:
    linear_velocity_min: float
    linear_velocity_max: float
    angular_velocity_min: float
    angular_velocity_max: float


@dataclass(frozen=True)
class HardwareFeatures:
    front_right_available: bool
    lidar_available: bool
    lidar_used_by_vla: bool


@dataclass(frozen=True)
class VLAConfig:
    model_type: str
    pretrained: str
    device_preferred: str
    reference_dataset_repo_id: str
    cameras: tuple[str, ...]
    state_fields: tuple[str, ...]
    language: bool
    action_fields: tuple[str, ...]
    action_limits: ActionLimits
    seed: int
    smoke_steps: int
    batch_size: int
    backward_smoke_steps: int
    schema_version: str
    hardware_features: HardwareFeatures

    def __post_init__(self) -> None:
        if self.hardware_features.lidar_used_by_vla:
            raise ValueError(
                "configs/vla.yaml sets hardware_features.lidar_used_by_vla=true -- "
                "LiDAR must never be a Day 6 VLA input (see configs/hardware.yaml)."
            )


def load_vla_config(path: Path | None = None) -> VLAConfig:
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))

    bounds = raw["safety"]["action_bounds"]
    hardware = raw["hardware_features"]
    return VLAConfig(
        model_type=raw["model"]["type"],
        pretrained=raw["model"]["pretrained"],
        device_preferred=raw["device"]["preferred"],
        reference_dataset_repo_id=raw["reference_dataset"]["repo_id"],
        cameras=tuple(raw["inputs"]["cameras"]),
        state_fields=tuple(raw["inputs"]["state"]),
        language=bool(raw["inputs"]["language"]),
        action_fields=tuple(raw["outputs"]["action"]),
        action_limits=ActionLimits(
            linear_velocity_min=float(bounds["linear_velocity"]["min"]),
            linear_velocity_max=float(bounds["linear_velocity"]["max"]),
            angular_velocity_min=float(bounds["angular_velocity"]["min"]),
            angular_velocity_max=float(bounds["angular_velocity"]["max"]),
        ),
        seed=int(raw["training"]["seed"]),
        smoke_steps=int(raw["training"]["smoke_steps"]),
        batch_size=int(raw["training"]["batch_size"]),
        backward_smoke_steps=int(raw["training"]["backward_smoke_steps"]),
        schema_version=str(raw["schema"]["version"]),
        hardware_features=HardwareFeatures(
            front_right_available=bool(hardware["front_right_available"]),
            lidar_available=bool(hardware["lidar_available"]),
            lidar_used_by_vla=bool(hardware["lidar_used_by_vla"]),
        ),
    )


def select_device(config: VLAConfig):
    """Resolve the configured device, falling back to CPU with a clear
    reason if CUDA was requested but isn't available -- never silently
    training on the wrong device without saying so."""
    import torch

    if config.device_preferred == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu"), "cuda requested but torch.cuda.is_available() is False"
    return torch.device(config.device_preferred), None
