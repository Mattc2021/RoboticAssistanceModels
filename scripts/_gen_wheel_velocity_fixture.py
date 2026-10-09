"""One-off generator for tests/vla/fixtures/wheel_velocity_fixtures/.

Not part of the CLI deliverables -- run once to (re)build the fixtures, then
the fixture files themselves are what tests read. Kept in scripts/ rather
than tests/ so pytest never collects it as a test module (same convention
as _gen_vla_fixture.py, schema 1.0's generator).

These are schema 2.0 (left/right wheel velocity) SYNTHETIC_FIXTURE episodes
-- software pipeline validation only, never physical rover evidence. Each
episode's RoverState is produced by simple fixture bookkeeping (mean/
difference of the two wheel velocities against an arbitrary constant), NOT
a production kinematic model -- no wheel-velocity -> v/omega converter
exists anywhere under src/vla/, and this script is not under src/vla/ either.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image

from vla.episode import save_episode
from vla.schemas import (
    ROVER_EPISODE_SCHEMA_VERSION,
    CameraObservation,
    RoverAction,
    RoverEpisode,
    RoverEpisodeMetadata,
    RoverObservation,
    RoverState,
    RoverStep,
    RoverTask,
)

FIXTURES_ROOT = ROOT / "tests" / "vla" / "fixtures" / "wheel_velocity_fixtures"

# Fixture-only constant for turning the two wheel velocities into a state
# trajectory for rendering/bookkeeping purposes. Not a real wheelbase, and
# never used outside this generator.
_FIXTURE_WHEELBASE_M = 0.3

# (episode_dir_name, instruction, object_category, [(left_mps, right_mps, target_x_fraction), ...])
EPISODES = [
    (
        "ep_01_target_centered", "approach the centered red target", "target",
        [(0.25, 0.25, 0.5), (0.25, 0.25, 0.5), (0.25, 0.25, 0.5), (0.25, 0.25, 0.5)],
    ),
    (
        "ep_02_target_left", "approach the target on the left", "target",
        [(0.10, 0.30, 0.25), (0.10, 0.30, 0.3), (0.10, 0.30, 0.35), (0.10, 0.30, 0.4)],
    ),
    (
        "ep_03_target_right", "approach the target on the right", "target",
        [(0.30, 0.10, 0.75), (0.30, 0.10, 0.7), (0.30, 0.10, 0.65), (0.30, 0.10, 0.6)],
    ),
    (
        "ep_04_target_reached_stop", "approach and stop at the target", "target",
        [(0.25, 0.25, 0.5), (0.25, 0.25, 0.5), (0.0, 0.0, 0.5), (0.0, 0.0, 0.5)],
    ),
    (
        "ep_05_corrective_then_reverse", "back away from the target after overshooting", "target",
        [(0.30, 0.10, 0.6), (0.15, 0.25, 0.5), (-0.15, -0.15, 0.5), (-0.15, -0.15, 0.5)],
    ),
]


def render_frame(path: Path, target_x_fraction: float) -> None:
    width, height = 64, 48
    img = Image.new("RGB", (width, height), (90, 90, 90))
    pixels = img.load()
    cx = int(target_x_fraction * width)
    cy = height // 2
    for y in range(max(0, cy - 7), min(height, cy + 7)):
        for x in range(max(0, cx - 7), min(width, cx + 7)):
            pixels[x, y] = (30, 150, 30)  # a green "target"
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def build_episode(episode_id: str, instruction: str, object_category: str, frames: list[tuple[float, float, float]]) -> RoverEpisode:
    episode_dir = FIXTURES_ROOT / episode_id
    steps = []
    x_m = 0.0
    yaw_rad = 0.0
    linear_velocity_mps = 0.0
    angular_velocity_radps = 0.0

    for i, (left, right, target_x_fraction) in enumerate(frames):
        t = i * 0.1
        front_left_path = f"front_left/frame_{i}.png"
        render_frame(episode_dir / front_left_path, target_x_fraction)

        state = RoverState(
            x_m=x_m, y_m=0.0, yaw_rad=yaw_rad,
            linear_velocity_mps=linear_velocity_mps, angular_velocity_radps=angular_velocity_radps,
        )
        action = RoverAction(left_wheel_velocity_mps=left, right_wheel_velocity_mps=right)
        observation = RoverObservation(
            timestamp_s=t, front_left=CameraObservation(image_path=front_left_path, timestamp_s=t), state=state,
        )
        steps.append(RoverStep(observation=observation, action=action))

        # Fixture bookkeeping only (see module docstring) -- never a
        # production kinematic model.
        linear_velocity_mps = (left + right) / 2
        angular_velocity_radps = (right - left) / _FIXTURE_WHEELBASE_M
        x_m += linear_velocity_mps * 0.1
        yaw_rad += angular_velocity_radps * 0.1

    metadata = RoverEpisodeMetadata(
        episode_id=episode_id,
        source="synthetic_fixture",
        source_run="schema2_wheel_velocity_fixture_generation",
        environment_id="synthetic",
        object_category=object_category,
        success=True,
        schema_version=ROVER_EPISODE_SCHEMA_VERSION,
        # action_source is a teleop provenance field (controller_accepted vs.
        # operator_requested); it doesn't apply to a synthetic fixture, so it
        # stays None rather than implying a real command stream.
    )
    return RoverEpisode(episode_id=episode_id, task=RoverTask(instruction=instruction), steps=steps, metadata=metadata)


if __name__ == "__main__":
    for episode_id, instruction, object_category, frames in EPISODES:
        episode = build_episode(episode_id, instruction, object_category, frames)
        save_episode(episode, FIXTURES_ROOT / episode_id)
        print(f"Wrote fixture: {FIXTURES_ROOT / episode_id}")
