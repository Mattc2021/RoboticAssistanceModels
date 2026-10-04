"""A deterministic, privileged toy simulator for exactly one task scope:
TARGET IS VISIBLE AT EPISODE START -> APPROACH TARGET -> STOP NEAR TARGET.

This is explicitly NOT a navigation stack: no SLAM, no occupancy grid, no
obstacle avoidance, no path planning. It's pure 2D unicycle kinematics plus
a proportional "expert" controller that uses privileged knowledge of the
exact target position (bearing + distance) to produce a [v, omega]
trajectory, and a small synthetic-image renderer (a colored patch on a
gray background, positioned/sized by that same bearing/distance) so
different episodes produce visibly different observations. It exists only
to produce demonstration data for src/vla/converters/simulation.py to turn
into canonical RoverEpisodes -- nothing here is presented as, or intended
to become, the rover's real navigation implementation.

Determinism: `sample_episode_configs(n, seed)` uses a seeded
`random.Random`, never the global random module -- the same (n, seed)
always produces the same episode configs, and `simulate_episode` itself
has no randomness at all (pure function of its config).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

from vla.converters.simulation import SimulationEpisodeSource, SimulationStep

DT_S = 0.1
IMAGE_SIZE = (64, 48)  # width, height
FOV_RAD = math.radians(80)
BACKGROUND_COLOR = (90, 90, 90)

MAX_LINEAR_VELOCITY_MPS = 0.4
MAX_ANGULAR_VELOCITY_RADPS = 0.6
BEARING_THRESHOLD_RAD = math.radians(8)
STOP_DISTANCE_M = 0.3
TURN_GAIN = 1.2
MAX_STEPS = 80

OBJECT_CATALOG = [
    {"category": "bottle", "color": (200, 30, 30), "color_name": "red"},
    {"category": "cup", "color": (30, 90, 200), "color_name": "blue"},
    {"category": "box", "color": (40, 150, 60), "color_name": "green"},
    {"category": "ball", "color": (210, 190, 30), "color_name": "yellow"},
]

INSTRUCTION_TEMPLATES = [
    "find the {color} {category}",
    "go to the {color} {category}",
    "approach the {color} {category}",
    "locate the {color} {category} and stop nearby",
    "move toward the {category} that is {color}",
]


@dataclass(frozen=True)
class EpisodeConfig:
    episode_id: str
    target_distance_m: float
    target_bearing_rad: float  # initial bearing of the target relative to the rover's starting heading
    object_category: str
    color_name: str
    color_rgb: tuple[int, int, int]
    instruction: str


def sample_episode_configs(n: int, seed: int) -> list[EpisodeConfig]:
    """Deterministic variation across target distance, target horizontal
    position (bearing), object category/appearance, and language phrasing.
    """
    rng = random.Random(seed)
    configs = []
    for i in range(n):
        obj = rng.choice(OBJECT_CATALOG)
        template = rng.choice(INSTRUCTION_TEMPLATES)
        distance = rng.uniform(0.8, 1.6)
        # Bearing sampled away from zero on purpose (uniform over a signed
        # range spanning both left- and right-of-center starts), so the
        # dataset isn't dominated by trivial near-zero-turn episodes.
        bearing = rng.uniform(-1.0, 1.0) * math.radians(rng.uniform(15, 55))
        configs.append(EpisodeConfig(
            episode_id=f"sim_{i:04d}",
            target_distance_m=distance,
            target_bearing_rad=bearing,
            object_category=obj["category"],
            color_name=obj["color_name"],
            color_rgb=obj["color"],
            instruction=template.format(color=obj["color_name"], category=obj["category"]),
        ))
    return configs


def _wrap_angle(angle_rad: float) -> float:
    return (angle_rad + math.pi) % (2 * math.pi) - math.pi


def _expert_action(bearing_rad: float, distance_m: float) -> tuple[float, float, bool]:
    """A proportional controller using privileged (exact) bearing/distance.
    Turn-then-drive: rotate to face the target, then drive forward with a
    small corrective turn, then stop once within STOP_DISTANCE_M."""
    if distance_m <= STOP_DISTANCE_M:
        return 0.0, 0.0, True

    if abs(bearing_rad) > BEARING_THRESHOLD_RAD:
        omega = max(-MAX_ANGULAR_VELOCITY_RADPS, min(MAX_ANGULAR_VELOCITY_RADPS, TURN_GAIN * bearing_rad))
        return 0.0, omega, False

    v = max(0.05, min(MAX_LINEAR_VELOCITY_MPS, MAX_LINEAR_VELOCITY_MPS * distance_m))
    omega = max(-MAX_ANGULAR_VELOCITY_RADPS, min(MAX_ANGULAR_VELOCITY_RADPS, TURN_GAIN * 0.5 * bearing_rad))
    return v, omega, False


def render_frame(bearing_rad: float, distance_m: float, color_rgb: tuple[int, int, int]) -> np.ndarray:
    width, height = IMAGE_SIZE
    frame = np.full((height, width, 3), BACKGROUND_COLOR, dtype=np.uint8)

    half_fov = FOV_RAD / 2
    x_fraction = 0.5 + max(-0.5, min(0.5, bearing_rad / half_fov * 0.5))
    cx = int(x_fraction * width)
    cy = height // 2

    # Closer targets render larger, farther targets smaller -- bounded so
    # they're always visible even at the sampled distance extremes.
    size = int(max(6, min(24, 10.0 / max(distance_m, 0.3))))
    half = size // 2
    x0, x1 = max(0, cx - half), min(width, cx + half)
    y0, y1 = max(0, cy - half), min(height, cy + half)
    frame[y0:y1, x0:x1] = color_rgb
    return frame


def simulate_episode(config: EpisodeConfig) -> SimulationEpisodeSource:
    """Run the deterministic expert controller for one episode config,
    producing raw SimulationStep records ready for SimulationConverter."""
    x_m, y_m, yaw_rad = 0.0, 0.0, 0.0
    linear_velocity_mps, angular_velocity_radps = 0.0, 0.0

    target_x_m = config.target_distance_m * math.cos(config.target_bearing_rad)
    target_y_m = config.target_distance_m * math.sin(config.target_bearing_rad)

    steps: list[SimulationStep] = []
    success = False
    for step_index in range(MAX_STEPS):
        dx, dy = target_x_m - x_m, target_y_m - y_m
        distance_m = math.hypot(dx, dy)
        bearing_rad = _wrap_angle(math.atan2(dy, dx) - yaw_rad)

        image = render_frame(bearing_rad, distance_m, config.color_rgb)
        state = {
            "x_m": x_m, "y_m": y_m, "yaw_rad": yaw_rad,
            "linear_velocity_mps": linear_velocity_mps, "angular_velocity_radps": angular_velocity_radps,
        }
        action_v, action_omega, done = _expert_action(bearing_rad, distance_m)
        action = {"linear_velocity_mps": action_v, "angular_velocity_radps": action_omega}
        privileged = {
            "target_x_m": target_x_m, "target_y_m": target_y_m,
            "bearing_rad": bearing_rad, "distance_m": distance_m,
        }
        steps.append(SimulationStep(
            timestamp_s=step_index * DT_S, task=config.instruction,
            front_left_image=image, state=state, action=action, privileged=privileged,
        ))

        if done:
            success = True
            break

        x_m += action_v * math.cos(yaw_rad) * DT_S
        y_m += action_v * math.sin(yaw_rad) * DT_S
        yaw_rad = _wrap_angle(yaw_rad + action_omega * DT_S)
        linear_velocity_mps, angular_velocity_radps = action_v, action_omega

    return SimulationEpisodeSource(
        episode_id=config.episode_id, steps=steps,
        environment_id="toy_approach_v1", object_category=config.object_category,
        object_instance_id=f"{config.object_category}_{config.color_name}",
        success=success, failure_reason=None if success else "TIMEOUT_MAX_STEPS",
        source_run="toy_rover_sim",
    )
