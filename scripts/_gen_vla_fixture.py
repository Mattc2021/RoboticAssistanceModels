"""One-off generator for tests/vla/fixtures/simple_rover_episode/.

Not part of the CLI deliverables -- run once to (re)build the fixture, then
the fixture files themselves are what tests read. Kept in scripts/ rather
than tests/ so pytest never collects it as a test module.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image

from vla.episode import save_episode
from vla.schemas import (
    CameraObservation,
    LEGACY_VELOCITY_SCHEMA_VERSION,
    LegacyVelocityAction,
    RoverEpisode,
    RoverEpisodeMetadata,
    RoverObservation,
    RoverState,
    RoverStep,
    RoverTask,
)

FIXTURE_DIR = ROOT / "tests" / "vla" / "fixtures" / "simple_rover_episode"

# (timestamp_s, target_center_x_fraction, description, action) -- the
# target position is purely for the rendered image (not part of the
# canonical schema: src/vla/schemas.py deliberately excludes any DINO/bbox
# output from the core VLA observation).
FRAMES = [
    (0.00, 0.2, "target_left", LegacyVelocityAction(linear_velocity_mps=0.0, angular_velocity_radps=0.4)),
    (0.10, 0.35, "target_less_left", LegacyVelocityAction(linear_velocity_mps=0.0, angular_velocity_radps=0.25)),
    (0.20, 0.5, "target_centered", LegacyVelocityAction(linear_velocity_mps=0.3, angular_velocity_radps=0.0)),
    (0.30, 0.5, "target_close", LegacyVelocityAction(linear_velocity_mps=0.0, angular_velocity_radps=0.0)),
]


def render_frame(path: Path, target_x_fraction: float, near: bool) -> None:
    width, height = 64, 48
    img = Image.new("RGB", (width, height), (90, 90, 90))
    pixels = img.load()
    box_w = 14 if near else 8
    box_h = 14 if near else 8
    cx = int(target_x_fraction * width)
    cy = height // 2
    for y in range(max(0, cy - box_h // 2), min(height, cy + box_h // 2)):
        for x in range(max(0, cx - box_w // 2), min(width, cx + box_w // 2)):
            pixels[x, y] = (200, 30, 30)  # a red "bottle"
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def build() -> RoverEpisode:
    steps = []
    x_m = 0.0
    yaw_rad = 0.0
    linear_velocity_mps = 0.0
    angular_velocity_radps = 0.0

    for i, (t, target_x_fraction, description, action) in enumerate(FRAMES):
        front_left_path = f"front_left/frame_{i}.png"
        front_right_path = f"front_right/frame_{i}.png"
        render_frame(FIXTURE_DIR / front_left_path, target_x_fraction, near=(i == 3))
        # front_right is an independent observation with its own timestamp
        # -- not assumed synchronized with front_left. Offset slightly here
        # to make that explicit rather than accidentally always matching.
        render_frame(FIXTURE_DIR / front_right_path, target_x_fraction, near=(i == 3))

        state = RoverState(
            x_m=x_m, y_m=0.0, yaw_rad=yaw_rad,
            linear_velocity_mps=linear_velocity_mps, angular_velocity_radps=angular_velocity_radps,
        )
        observation = RoverObservation(
            timestamp_s=t,
            front_left=CameraObservation(image_path=front_left_path, timestamp_s=t),
            front_right=CameraObservation(image_path=front_right_path, timestamp_s=t + 0.004),
            state=state,
        )
        steps.append(RoverStep(observation=observation, action=action))

        # Advance state for the *next* frame using the action just taken --
        # this is fixture bookkeeping, not a physics simulator.
        x_m += action.linear_velocity_mps * 0.1
        yaw_rad += action.angular_velocity_radps * 0.1
        linear_velocity_mps = action.linear_velocity_mps
        angular_velocity_radps = action.angular_velocity_radps

    metadata = RoverEpisodeMetadata(
        episode_id="simple_rover_episode",
        source="synthetic_fixture",
        source_run="day6_5_fixture_generation",
        environment_id="synthetic",
        object_category="bottle",
        success=True,
        schema_version=LEGACY_VELOCITY_SCHEMA_VERSION,
    )
    return RoverEpisode(
        episode_id="simple_rover_episode",
        task=RoverTask(instruction="find the red bottle"),
        steps=steps,
        metadata=metadata,
    )


if __name__ == "__main__":
    episode = build()
    save_episode(episode, FIXTURE_DIR)
    print(f"Wrote fixture to {FIXTURE_DIR}")
