"""The first real RoverEpisodeConverter: raw simulator output -> canonical
RoverEpisode.

This is the boundary between "what the simulator knows" and "what the VLA
is allowed to see." A simulator can cheat -- it knows the target's exact
position, the rover's exact pose, whatever privileged state makes writing
an expert controller easy -- and `SimulationConverter` is what enforces
that none of that privileged information leaks into the canonical
RoverObservation. Only `SimulationStep.state` (the full, honest rover
state: x, y, yaw, v, omega) and the two camera images cross into the
canonical schema; `SimulationStep.privileged` never does. It is kept
separately as provenance/evaluation metadata (via
`extract_privileged_metadata`), written to a sidecar file the canonical
schema itself has no knowledge of -- not a new schema field, since
`RoverEpisodeMetadata` isn't the place for a free-form blob.

Output is a RoverEpisode only. Turning that into a real LeRobot dataset is
a separate, later stage (src/vla/lerobot_writer.py) -- this module never
imports lerobot.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from vla.converters.base import RoverEpisodeConverter
from vla.schemas import (
    CameraObservation,
    RoverAction,
    RoverEpisode,
    RoverEpisodeMetadata,
    RoverObservation,
    RoverState,
    RoverStep,
    RoverTask,
)

PRIVILEGED_METADATA_FILENAME = "privileged_metadata.json"


@dataclass
class SimulationStep:
    """One raw frame of simulator output, before conversion. `state` and
    `action` are plain dicts keyed by the canonical field names
    (vla.schemas.STATE_FIELDS / ACTION_FIELDS) -- required, honest rover
    state, never privileged. `privileged` is whatever else the simulator
    happens to know (e.g. exact target position) -- explicitly excluded
    from the canonical RoverObservation."""

    timestamp_s: float
    task: str
    front_left_image: np.ndarray
    state: dict
    action: dict
    front_right_image: Optional[np.ndarray] = None
    privileged: dict = field(default_factory=dict)


@dataclass
class SimulationEpisodeSource:
    episode_id: str
    steps: list[SimulationStep]
    environment_id: Optional[str] = None
    object_category: Optional[str] = None
    object_instance_id: Optional[str] = None
    success: Optional[bool] = None
    failure_reason: Optional[str] = None
    source_run: Optional[str] = None


REQUIRED_STATE_FIELDS = ("x_m", "y_m", "yaw_rad", "linear_velocity_mps", "angular_velocity_radps")
REQUIRED_ACTION_FIELDS = ("linear_velocity_mps", "angular_velocity_radps")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


class SimulationConverter(RoverEpisodeConverter):
    """Converts one `SimulationEpisodeSource` into a canonical RoverEpisode,
    writing its images under `output_dir` (front_left/, front_right/) --
    the same directory `vla.episode.save_episode` will then write
    metadata.yaml/steps.csv into.
    """

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)

    def convert(self, source: SimulationEpisodeSource) -> RoverEpisode:
        _require(bool(source.episode_id), "SimulationEpisodeSource.episode_id must be non-empty")
        _require(len(source.steps) > 0, f"episode {source.episode_id!r} has zero steps")

        tasks = {s.task for s in source.steps}
        _require(
            len(tasks) == 1,
            f"episode {source.episode_id!r}: task must be consistent across every step, got {tasks!r}",
        )
        instruction = next(iter(tasks))

        timestamps = [s.timestamp_s for s in source.steps]
        for i in range(1, len(timestamps)):
            _require(
                timestamps[i] > timestamps[i - 1],
                f"episode {source.episode_id!r}: non-monotonic timestamps at step {i} "
                f"({timestamps[i]} does not follow {timestamps[i - 1]})",
            )

        steps: list[RoverStep] = []
        for i, sim_step in enumerate(source.steps):
            missing_state = [f for f in REQUIRED_STATE_FIELDS if f not in sim_step.state]
            _require(not missing_state, f"episode {source.episode_id!r} step {i}: missing state field(s) {missing_state}")
            missing_action = [f for f in REQUIRED_ACTION_FIELDS if f not in sim_step.action]
            _require(not missing_action, f"episode {source.episode_id!r} step {i}: missing action field(s) {missing_action}")
            _require(sim_step.front_left_image is not None, f"episode {source.episode_id!r} step {i}: front_left_image is required")

            front_left_path = f"front_left/frame_{i}.png"
            self._write_image(sim_step.front_left_image, front_left_path)
            front_right = None
            if sim_step.front_right_image is not None:
                front_right_path = f"front_right/frame_{i}.png"
                self._write_image(sim_step.front_right_image, front_right_path)
                front_right = CameraObservation(image_path=front_right_path, timestamp_s=sim_step.timestamp_s)

            # Only sim_step.state (the full, honest rover state) and the
            # two camera images reach the canonical observation --
            # sim_step.privileged never does.
            state = RoverState(**{f: float(sim_step.state[f]) for f in REQUIRED_STATE_FIELDS})
            observation = RoverObservation(
                timestamp_s=sim_step.timestamp_s,
                front_left=CameraObservation(image_path=front_left_path, timestamp_s=sim_step.timestamp_s),
                state=state,
                front_right=front_right,
            )
            action = RoverAction(**{f: float(sim_step.action[f]) for f in REQUIRED_ACTION_FIELDS})
            steps.append(RoverStep(observation=observation, action=action))

        metadata = RoverEpisodeMetadata(
            episode_id=source.episode_id,
            source="simulation",
            source_run=source.source_run,
            environment_id=source.environment_id,
            object_category=source.object_category,
            object_instance_id=source.object_instance_id,
            success=source.success,
            failure_reason=source.failure_reason,
        )
        return RoverEpisode(episode_id=source.episode_id, task=RoverTask(instruction=instruction), steps=steps, metadata=metadata)

    def _write_image(self, array: np.ndarray, relative_path: str) -> None:
        path = self.output_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array.astype(np.uint8)).save(path)


def extract_privileged_metadata(source: SimulationEpisodeSource) -> dict[str, Any]:
    """Whatever the simulator knew that the model never sees, kept for
    provenance/evaluation only (e.g. "was the target actually reachable in
    a straight line", exact target position for computing rollout success
    later). Never merged into the canonical schema."""
    return {
        "episode_id": source.episode_id,
        "per_step_privileged": [
            {"timestamp_s": s.timestamp_s, **s.privileged} for s in source.steps if s.privileged
        ],
    }


def save_privileged_metadata(source: SimulationEpisodeSource, episode_dir: Path) -> None:
    data = extract_privileged_metadata(source)
    (Path(episode_dir) / PRIVILEGED_METADATA_FILENAME).write_text(json.dumps(data, indent=2), encoding="utf-8")
