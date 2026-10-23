"""RoverEpisode directories -> a real, reloadable LeRobotDataset on disk.

`src/vla/lerobot_adapter.py` only builds LeRobot-*shaped* frame dicts in
memory (for fast, dependency-free unit testing of the field mapping). This
module is the actual writing layer: it uses LeRobot's own recording API
(`LeRobotDataset.create` / `add_frame` / `save_episode`) to produce a
dataset LeRobot itself can reload and SmolVLA can train on -- nothing here
reimplements LeRobot's storage format or its delta_timestamps/action-chunk
mechanism (that stays in `src/vla/policy.py`'s `build_dataset()`, reused
unchanged at training time).

Input is always one or more *validated* canonical RoverEpisode directories
-- never arbitrary raw source data (a `RoverEpisodeConverter`, under
`src/vla/converters/`, is what turns raw data into a RoverEpisode first).
An episode that fails validation is rejected and reported, never silently
repaired or dropped without a trace.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import yaml
from PIL import Image

from vla.episode import load_episode
from vla.environment import _current_git_commit
from vla.schemas import (
    ACTION_FIELDS_BY_SCHEMA,
    DEFAULT_MODEL_STATE_FIELDS_BY_SCHEMA,
    PRIMARY_CAMERA,
    SECONDARY_CAMERA,
    STATE_FIELDS_BY_SCHEMA,
    RoverEpisode,
)
from vla.validation import ActionBounds, validate_episode_directory

IMAGE_KEY = "observation.images.front"
SECOND_IMAGE_KEY = "observation.images.front_right"
STATE_KEY = "observation.state"
ACTION_KEY = "action"

DATASET_METADATA_FILENAME = "rover_dataset_metadata.yaml"
PROVENANCE_FILENAME = "rover_provenance.json"

_STATE_VALUE_GETTERS = {
    "x_m": lambda s: s.x_m,
    "y_m": lambda s: s.y_m,
    "yaw_rad": lambda s: s.yaw_rad,
    "linear_velocity_mps": lambda s: s.linear_velocity_mps,
    "angular_velocity_radps": lambda s: s.angular_velocity_radps,
    # Schema 3.0 (PhysicalRoverState) fields -- raw turns/second, never converted to m/s.
    "left_encoder_count": lambda s: s.left_encoder_count,
    "right_encoder_count": lambda s: s.right_encoder_count,
    "left_position_turns": lambda s: s.left_position_turns,
    "right_position_turns": lambda s: s.right_position_turns,
    "left_velocity_turns_s": lambda s: s.left_velocity_turns_s,
    "right_velocity_turns_s": lambda s: s.right_velocity_turns_s,
}
_ALL_ACTION_FIELDS = tuple(dict.fromkeys(f for fields in ACTION_FIELDS_BY_SCHEMA.values() for f in fields))
_ACTION_VALUE_GETTERS = {f: (lambda a, f=f: getattr(a, f)) for f in _ALL_ACTION_FIELDS}


@dataclass(frozen=True)
class WriterConfig:
    """What the *written LeRobot dataset* exposes as model-facing fields --
    independent of what the canonical RoverEpisode records (which always
    keeps the full state, per schema). `cameras` may include
    "front_right" to opt a second camera in; default is front_left only,
    per the V1 baseline. `state_fields`/`action_fields` default to the
    source episodes' schema (DEFAULT_MODEL_STATE_FIELDS_BY_SCHEMA /
    ACTION_FIELDS_BY_SCHEMA) -- resolved once build_lerobot_dataset knows
    that schema; an explicit value must still be valid for that schema."""

    cameras: tuple[str, ...] = (PRIMARY_CAMERA,)
    state_fields: Optional[tuple[str, ...]] = None
    action_fields: Optional[tuple[str, ...]] = None
    fps: int = 10
    use_videos: bool = False

    def __post_init__(self) -> None:
        if PRIMARY_CAMERA not in self.cameras:
            raise ValueError(f"WriterConfig.cameras must include {PRIMARY_CAMERA!r} (the primary VLA camera)")
        for extra in self.cameras:
            if extra not in (PRIMARY_CAMERA, SECONDARY_CAMERA):
                raise ValueError(f"unsupported camera {extra!r}; only {PRIMARY_CAMERA!r}/{SECONDARY_CAMERA!r} exist")
        for f in self.state_fields or ():
            if f not in _STATE_VALUE_GETTERS:
                raise ValueError(f"unknown state field {f!r}; must be one of {list(_STATE_VALUE_GETTERS)}")
        for f in self.action_fields or ():
            if f not in _ACTION_VALUE_GETTERS:
                raise ValueError(f"unknown action field {f!r}; must be one of {list(_ACTION_VALUE_GETTERS)}")


@dataclass
class WriteReport:
    repo_id: str
    root: str
    num_source_episodes: int = 0
    num_written_episodes: int = 0
    num_frames: int = 0
    rejected_episodes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


LEGACY_VELOCITY_ACTION_SCHEMA = "LEGACY_VELOCITY_ACTION_SCHEMA_1_0"
WHEEL_VELOCITY_ACTION_SCHEMA = "WHEEL_VELOCITY_ACTION_SCHEMA_2_0"
# Reuses LegacyVelocityAction's fields verbatim (see src/vla/schemas.py), but is its own
# label -- this is the current physical rover contract, not schema 1.0's simulation data.
PHYSICAL_TWIST_ACTION_SCHEMA = "PHYSICAL_TWIST_ACTION_SCHEMA_3_0"


def action_schema_label(schema_version: str) -> str:
    """Makes each action schema identifiable in every metadata file. Nothing
    is converted between schemas silently."""
    if schema_version == "1.0":
        return LEGACY_VELOCITY_ACTION_SCHEMA
    if schema_version == "2.0":
        return WHEEL_VELOCITY_ACTION_SCHEMA
    if schema_version == "3.0":
        return PHYSICAL_TWIST_ACTION_SCHEMA
    return f"UNRECOGNIZED_SCHEMA_{schema_version}"


def _load_image_array(episode_dir: Path, relative_path: str) -> np.ndarray:
    with Image.open(episode_dir / relative_path) as img:
        return np.array(img.convert("RGB"))


def _dataset_features(
    config: WriterConfig, state_fields: tuple[str, ...], action_fields: tuple[str, ...],
    image_shape: tuple[int, int, int],
) -> dict:
    image_dtype = "video" if config.use_videos else "image"
    features = {
        STATE_KEY: {"dtype": "float32", "shape": (len(state_fields),), "names": list(state_fields)},
        ACTION_KEY: {"dtype": "float32", "shape": (len(action_fields),), "names": list(action_fields)},
        IMAGE_KEY: {"dtype": image_dtype, "shape": image_shape, "names": ["height", "width", "channels"]},
    }
    if SECONDARY_CAMERA in config.cameras:
        features[SECOND_IMAGE_KEY] = {"dtype": image_dtype, "shape": image_shape, "names": ["height", "width", "channels"]}
    return features


def _state_vector(state, fields: tuple[str, ...]) -> list[float]:
    return [_STATE_VALUE_GETTERS[f](state) for f in fields]


def _action_vector(action, fields: tuple[str, ...]) -> list[float]:
    return [_ACTION_VALUE_GETTERS[f](action) for f in fields]


def _validate_and_load(
    episode_dir: Path, action_bounds: Optional[ActionBounds],
) -> tuple[Optional[RoverEpisode], list[str]]:
    report = validate_episode_directory(episode_dir, action_bounds=action_bounds)
    errors = [f"{i.code}: {i.detail}" for i in report["issues"] if i.severity == "ERROR"]
    if errors:
        return None, errors
    return load_episode(episode_dir), []


def build_lerobot_dataset(
    episode_dirs: list[Path],
    *,
    repo_id: str,
    output_root: Path,
    config: Optional[WriterConfig] = None,
    action_bounds: Optional[ActionBounds] = None,
    overwrite: bool = False,
) -> WriteReport:
    """Convert one or more validated RoverEpisode directories into a single
    real LeRobotDataset written to `output_root`.

    Deterministic for unchanged inputs/config: episode directories are
    processed in sorted order, nothing here draws randomness, and no
    source episode directory is ever written to.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    config = config or WriterConfig()
    episode_dirs = sorted(Path(p) for p in episode_dirs)
    report = WriteReport(repo_id=repo_id, root=str(output_root), num_source_episodes=len(episode_dirs))

    loaded: list[tuple[Path, RoverEpisode]] = []
    for episode_dir in episode_dirs:
        episode, errors = _validate_and_load(episode_dir, action_bounds)
        if errors:
            report.rejected_episodes.append(str(episode_dir))
            report.errors.append(f"{episode_dir}: rejected -- {'; '.join(errors)}")
            continue
        loaded.append((episode_dir, episode))

    if not loaded:
        report.errors.append("no valid source episodes to write")
        return report

    source_versions = sorted({ep.metadata.schema_version for _, ep in loaded})
    if len(source_versions) > 1:
        report.errors.append(
            f"refusing to mix RoverEpisode schema versions in one training dataset: {source_versions}. "
            "Build a separate dataset per schema version."
        )
        return report
    source_schema_version = source_versions[0]
    schema_action_fields = ACTION_FIELDS_BY_SCHEMA[source_schema_version]
    if config.action_fields is not None and tuple(config.action_fields) != schema_action_fields:
        report.errors.append(
            f"WriterConfig.action_fields={config.action_fields} does not match schema {source_schema_version} "
            f"action fields {schema_action_fields}"
        )
        return report
    action_fields = schema_action_fields

    # state_fields is a model-facing SUBSET (unlike action_fields, which must match exactly):
    # any field valid for this schema's canonical state, defaulting to
    # DEFAULT_MODEL_STATE_FIELDS_BY_SCHEMA when not explicitly configured.
    schema_state_fields = STATE_FIELDS_BY_SCHEMA[source_schema_version]
    if config.state_fields is not None:
        invalid_state_fields = [f for f in config.state_fields if f not in schema_state_fields]
        if invalid_state_fields:
            report.errors.append(
                f"WriterConfig.state_fields includes {invalid_state_fields}, not valid for schema "
                f"{source_schema_version} (canonical state fields: {schema_state_fields})"
            )
            return report
        state_fields = tuple(config.state_fields)
    else:
        state_fields = DEFAULT_MODEL_STATE_FIELDS_BY_SCHEMA[source_schema_version]

    first_dir, first_episode = loaded[0]
    if not first_episode.steps:
        report.errors.append(f"{first_dir}: first valid episode has zero steps; cannot infer image shape")
        return report
    image_shape = _load_image_array(first_dir, first_episode.steps[0].observation.front_left.image_path).shape
    features = _dataset_features(config, state_fields, action_fields, image_shape)

    output_root = Path(output_root)
    if output_root.exists():
        if not overwrite:
            report.errors.append(f"{output_root} already exists (pass overwrite=True to regenerate)")
            return report
        shutil.rmtree(output_root)

    ds = LeRobotDataset.create(
        repo_id=repo_id, fps=config.fps, features=features, root=output_root, use_videos=config.use_videos,
    )

    provenance: dict[str, dict] = {}
    for episode_dir, episode in loaded:
        if SECONDARY_CAMERA in config.cameras:
            missing_at = [
                step.observation.timestamp_s for step in episode.steps if step.observation.front_right is None
            ]
            if missing_at:
                # Reject the WHOLE episode up front, never partially write
                # it -- adding some frames and silently skipping others
                # would itself be a form of silent data corruption (a
                # truncated episode with gaps nothing downstream would know
                # about).
                report.rejected_episodes.append(str(episode_dir))
                report.errors.append(
                    f"{episode_dir}: front_right requested in WriterConfig.cameras but "
                    f"{len(missing_at)} step(s) have no front_right observation (e.g. t={missing_at[0]})"
                )
                continue

        # LeRobotDataset.add_frame() does not accept an explicit
        # "timestamp" key -- it always recomputes it as frame_index / fps
        # and validate_frame() rejects "timestamp" as an unrecognized extra
        # feature if passed. This means the RoverEpisode's own recorded
        # timestamps are NOT literally preserved in the written LeRobot
        # dataset; only the nominal `config.fps` spacing is. Not a
        # workaround -- this is how LeRobotDataset expects a constant-rate
        # recording to work.
        for step in episode.steps:
            frame: dict = {
                "task": episode.task.instruction,
                STATE_KEY: np.array(_state_vector(step.observation.state, state_fields), dtype=np.float32),
                ACTION_KEY: np.array(_action_vector(step.action, action_fields), dtype=np.float32),
                IMAGE_KEY: _load_image_array(episode_dir, step.observation.front_left.image_path),
            }
            if SECONDARY_CAMERA in config.cameras:
                frame[SECOND_IMAGE_KEY] = _load_image_array(episode_dir, step.observation.front_right.image_path)
            ds.add_frame(frame)
        ds.save_episode()
        written_index = report.num_written_episodes
        report.num_written_episodes += 1
        report.num_frames += len(episode.steps)
        provenance[str(written_index)] = {
            "episode_id": episode.metadata.episode_id,
            "source": episode.metadata.source,
            "source_run": episode.metadata.source_run,
            "source_version": episode.metadata.source_version,
            "source_commit": episode.metadata.source_commit,
            "environment_id": episode.metadata.environment_id,
            "object_category": episode.metadata.object_category,
            "success": episode.metadata.success,
            "source_episode_dir": str(episode_dir),
        }

    (output_root / PROVENANCE_FILENAME).write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    dataset_metadata = {
        "schema_version": source_schema_version,
        "action_schema": action_schema_label(source_schema_version),
        "source_episode_count": len(loaded),
        "rejected_episode_count": len(report.rejected_episodes),
        "camera_configuration": list(config.cameras),
        "state_fields": list(state_fields),
        "action_fields": list(action_fields),
        "fps": config.fps,
        "use_videos": config.use_videos,
        "source_commit": _current_git_commit(),
    }
    (output_root / DATASET_METADATA_FILENAME).write_text(
        yaml.safe_dump(dataset_metadata, sort_keys=False), encoding="utf-8",
    )

    return report


def read_dataset_metadata(root: Path) -> dict:
    return yaml.safe_load((Path(root) / DATASET_METADATA_FILENAME).read_text(encoding="utf-8"))


def read_provenance(root: Path) -> dict:
    return json.loads((Path(root) / PROVENANCE_FILENAME).read_text(encoding="utf-8"))
