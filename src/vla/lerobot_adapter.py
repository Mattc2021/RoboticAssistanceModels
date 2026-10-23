"""RoverEpisode <-> LeRobot-shaped frame dicts.

Per the project's critical architecture rule: our canonical schema
(src/vla/schemas.py) must not depend on LeRobot, and this module is the
*only* place that knows LeRobot's data conventions. Everything here works
with plain dicts/lists/tuples -- it does not import the `lerobot` package
or construct a `lerobot.LeRobotDataset`. That keeps the round-trip test
(schema -> LeRobot-shaped frame -> schema) a fast unit test that doesn't
need the (heavy, optional) lerobot install; actually training SmolVLA on a
real LeRobot dataset is a separate, later step in src/vla/policy.py.

Mapping (Adapter V1, single camera):
    RoverTask.instruction                  -> "task"
    RoverObservation.front_left.image_path -> "observation.images.front"
    RoverObservation.state (as_vector)     -> "observation.state"  schema-specific, see
                                               STATE_FIELDS_BY_SCHEMA (schema 1.0/2.0: [x, y, yaw, v,
                                               omega]; schema 3.0: the six raw ODrive telemetry fields)
    RoverAction (as_vector)                -> "action"             [left_wheel_velocity_mps, right_wheel_velocity_mps] (schema 2.0)
    LegacyVelocityAction (schema 1.0/3.0)  -> "action"             [v_cmd, omega_cmd] -- reused verbatim for 3.0

front_right is preserved on the canonical RoverEpisode but ignored by
Adapter V1 -- it is NOT mapped to a LeRobot observation key by default
(SmolVLA would treat an extra image key as a second real model input,
which is a deliberate later ablation, not today's baseline). Pass
`cameras=("front_left", "front_right")` to opt a second camera in as a
config switch, per the spec: "two-camera support is a configuration
switch rather than another schema." Either way, front_right's path/
timestamp are preserved under an `unmapped.*` key so a round trip never
silently loses it even when V1 doesn't use it as a model input.
"""
from __future__ import annotations

from vla.schemas import (
    ACTION_CLASS_BY_SCHEMA,
    ACTION_FIELDS_BY_SCHEMA,
    PRIMARY_CAMERA,
    ROVER_EPISODE_SCHEMA_VERSION,
    SECONDARY_CAMERA,
    STATE_CLASS_BY_SCHEMA,
    STATE_FIELDS_BY_SCHEMA,
    ActionType,
    CameraObservation,
    RoverEpisode,
    RoverEpisodeMetadata,
    RoverObservation,
    RoverStep,
    RoverTask,
    StateType,
)

STATE_KEY = "observation.state"
ACTION_KEY = "action"

_CAMERA_TO_LEROBOT_KEY = {
    PRIMARY_CAMERA: "observation.images.front",
    SECONDARY_CAMERA: "observation.images.wrist",
}
IMAGE_KEY = _CAMERA_TO_LEROBOT_KEY[PRIMARY_CAMERA]


def rover_state_to_vector(state: StateType) -> list[float]:
    return list(state.as_vector())


def rover_action_to_vector(action: ActionType) -> list[float]:
    return list(action.as_vector())


def vector_to_rover_state(vector: list[float], schema_version: str = ROVER_EPISODE_SCHEMA_VERSION) -> StateType:
    fields = STATE_FIELDS_BY_SCHEMA[schema_version]
    if len(vector) != len(fields):
        raise ValueError(f"expected a {len(fields)}-d state vector {fields}, got {vector!r}")
    return STATE_CLASS_BY_SCHEMA[schema_version](**dict(zip(fields, vector)))


def vector_to_rover_action(vector: list[float], schema_version: str = ROVER_EPISODE_SCHEMA_VERSION) -> ActionType:
    fields = ACTION_FIELDS_BY_SCHEMA[schema_version]
    if len(vector) != len(fields):
        raise ValueError(f"expected a {len(fields)}-d action vector {fields}, got {vector!r}")
    return ACTION_CLASS_BY_SCHEMA[schema_version](**dict(zip(fields, vector)))


def step_to_lerobot_frame(
    step: RoverStep, *, task: str, episode_index: int, frame_index: int,
    cameras: tuple[str, ...] = (PRIMARY_CAMERA,),
) -> dict:
    frame = {
        "episode_index": episode_index,
        "frame_index": frame_index,
        "timestamp": step.observation.timestamp_s,
        "task": task,
        STATE_KEY: rover_state_to_vector(step.observation.state),
        ACTION_KEY: rover_action_to_vector(step.action),
    }
    frame[_CAMERA_TO_LEROBOT_KEY[PRIMARY_CAMERA]] = step.observation.front_left.image_path

    if SECONDARY_CAMERA in cameras and step.observation.front_right is not None:
        frame[_CAMERA_TO_LEROBOT_KEY[SECONDARY_CAMERA]] = step.observation.front_right.image_path

    front_right = step.observation.front_right
    frame["unmapped.front_right_path"] = front_right.image_path if front_right else None
    frame["unmapped.front_right_timestamp_s"] = front_right.timestamp_s if front_right else None
    return frame


def episode_to_lerobot_frames(
    episode: RoverEpisode, *, episode_index: int = 0, cameras: tuple[str, ...] = (PRIMARY_CAMERA,),
) -> list[dict]:
    return [
        step_to_lerobot_frame(
            step, task=episode.task.instruction, episode_index=episode_index, frame_index=i, cameras=cameras,
        )
        for i, step in enumerate(episode.steps)
    ]


def lerobot_frames_to_episode(frames: list[dict], *, episode_id: str, metadata: RoverEpisodeMetadata) -> RoverEpisode:
    """Inverse of `episode_to_lerobot_frames` -- reconstructs a RoverEpisode
    from LeRobot-shaped frames, so a LeRobot sample never needs to be
    reverse-engineered by hand later."""
    if not frames:
        raise ValueError("cannot reconstruct an episode from zero frames")

    tasks = {f["task"] for f in frames}
    if len(tasks) != 1:
        raise ValueError(f"all frames of one episode must share one task, got {tasks!r}")
    task = RoverTask(instruction=next(iter(tasks)))

    steps = []
    for f in sorted(frames, key=lambda row: row["frame_index"]):
        state = vector_to_rover_state(f[STATE_KEY], metadata.schema_version)
        action = vector_to_rover_action(f[ACTION_KEY], metadata.schema_version)
        front_left = CameraObservation(
            image_path=f[_CAMERA_TO_LEROBOT_KEY[PRIMARY_CAMERA]], timestamp_s=f["timestamp"],
        )
        front_right = None
        right_path = f.get("unmapped.front_right_path")
        right_ts = f.get("unmapped.front_right_timestamp_s")
        if right_path is not None:
            front_right = CameraObservation(image_path=right_path, timestamp_s=right_ts)
        observation = RoverObservation(
            timestamp_s=f["timestamp"], front_left=front_left, state=state, front_right=front_right,
        )
        steps.append(RoverStep(observation=observation, action=action))

    return RoverEpisode(episode_id=episode_id, task=task, steps=steps, metadata=metadata)
