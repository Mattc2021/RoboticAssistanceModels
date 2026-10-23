"""Persistence for RoverEpisode, and the interface future data sources
convert through.

An episode is written as one directory:

    <episode_dir>/
    ├── metadata.yaml   # task, metadata
    ├── steps.csv       # one row per RoverStep: timestamp, state, action,
    │                   # task (redundant per-row, for consistency checking),
    │                   # front_left/front_right path + timestamp
    ├── front_left/     # per-camera image files (converters write these)
    └── front_right/    # optional -- absent if the episode has no right-camera frames

Media is never embedded -- only path references, per the schema's own
convention.

`load_episode` is the *strict* reader: it reconstructs real RoverStep/
RoverState/RoverAction/CameraObservation objects, so a malformed row raises
immediately. The dataset validator (`src/vla/validation.py`) deliberately
does NOT go through this loader -- it reads the raw CSV rows itself so it
can accumulate a report instead of stopping at the first bad row (the same
split between "strict construction" and "lenient reporting" Day 5 used for
promoted tracking/grounding datasets).
"""
from __future__ import annotations

import csv
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import yaml

from vla.schemas import (
    ACTION_CLASS_BY_SCHEMA,
    ACTION_FIELDS_BY_SCHEMA,
    LEGACY_VELOCITY_SCHEMA_VERSION,
    STATE_CLASS_BY_SCHEMA,
    STATE_FIELDS_BY_SCHEMA,
    CameraObservation,
    RoverEpisode,
    RoverEpisodeMetadata,
    RoverObservation,
    RoverStep,
    RoverTask,
)

_STEP_PREFIX = ("timestamp_s", "task")
_STEP_CAMERA_TAIL = ("front_left_path", "front_left_timestamp_s", "front_right_path", "front_right_timestamp_s")

# Column names are exactly the schema's own field names, unprefixed -- the existing
# schema 1.0/2.0 convention (e.g. "x_m", not "state_x_m"), kept byte-identical so
# old promoted CSVs still load; schema 3.0 follows the same convention with its
# own (disjoint) field names.
STATE_COLUMNS_BY_SCHEMA = {schema: fields for schema, fields in STATE_FIELDS_BY_SCHEMA.items()}
ACTION_COLUMNS_BY_SCHEMA = {
    schema: tuple(f"action_{f}" for f in fields) for schema, fields in ACTION_FIELDS_BY_SCHEMA.items()
}

STEP_FIELDS = (
    _STEP_PREFIX + STATE_COLUMNS_BY_SCHEMA[LEGACY_VELOCITY_SCHEMA_VERSION]
    + ACTION_COLUMNS_BY_SCHEMA[LEGACY_VELOCITY_SCHEMA_VERSION] + _STEP_CAMERA_TAIL
)


def step_fields_for_schema(schema_version: str) -> tuple[str, ...]:
    return (
        _STEP_PREFIX + STATE_COLUMNS_BY_SCHEMA[schema_version]
        + ACTION_COLUMNS_BY_SCHEMA[schema_version] + _STEP_CAMERA_TAIL
    )


class RoverEpisodeConverter(ABC):
    """Interface every future data-source converter implements.

    Concrete implementations (HabitatConverter, TeleopConverter,
    ClassicalNavigationConverter) are NOT built here -- Day 6.5 only
    establishes the interface (plus a dummy converter under tests/, for
    testing).
    """

    @abstractmethod
    def convert(self, source: Any) -> RoverEpisode:
        """Convert a source-specific record into a canonical RoverEpisode."""
        raise NotImplementedError


def _metadata_dict(metadata: RoverEpisodeMetadata) -> dict:
    return {
        "episode_id": metadata.episode_id,
        "source": metadata.source,
        "source_run": metadata.source_run,
        "source_version": metadata.source_version,
        "source_commit": metadata.source_commit,
        "environment_id": metadata.environment_id,
        "object_category": metadata.object_category,
        "object_instance_id": metadata.object_instance_id,
        "start_configuration_id": metadata.start_configuration_id,
        "target_configuration_id": metadata.target_configuration_id,
        "success": metadata.success,
        "failure_reason": metadata.failure_reason,
        "lighting_condition": metadata.lighting_condition,
        "occlusion_condition": metadata.occlusion_condition,
        "operator": metadata.operator,
        "schema_version": metadata.schema_version,
        "action_source": metadata.action_source,
    }


def save_episode(episode: RoverEpisode, directory: Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    metadata_yaml = {
        "episode_id": episode.episode_id,
        "instruction": episode.task.instruction,
        "metadata": _metadata_dict(episode.metadata),
    }
    (directory / "metadata.yaml").write_text(
        yaml.safe_dump(metadata_yaml, sort_keys=False), encoding="utf-8",
    )

    schema = episode.metadata.schema_version
    state_columns = STATE_COLUMNS_BY_SCHEMA[schema]
    action_columns = ACTION_COLUMNS_BY_SCHEMA[schema]
    with (directory / "steps.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=step_fields_for_schema(schema))
        writer.writeheader()
        for step in episode.steps:
            front_right = step.observation.front_right
            row = {
                "timestamp_s": step.observation.timestamp_s,
                "task": episode.task.instruction,
                "front_left_path": step.observation.front_left.image_path,
                "front_left_timestamp_s": step.observation.front_left.timestamp_s,
                "front_right_path": front_right.image_path if front_right else "",
                "front_right_timestamp_s": front_right.timestamp_s if front_right else "",
            }
            row.update(zip(state_columns, step.observation.state.as_vector()))
            row.update(zip(action_columns, step.action.as_vector()))
            writer.writerow(row)


def load_episode(directory: Path) -> RoverEpisode:
    directory = Path(directory)
    metadata_yaml = yaml.safe_load((directory / "metadata.yaml").read_text(encoding="utf-8"))
    meta = metadata_yaml["metadata"]
    metadata = RoverEpisodeMetadata(
        episode_id=meta["episode_id"],
        source=meta["source"],
        source_run=meta.get("source_run"),
        source_version=meta.get("source_version"),
        source_commit=meta.get("source_commit"),
        environment_id=meta.get("environment_id"),
        object_category=meta.get("object_category"),
        object_instance_id=meta.get("object_instance_id"),
        start_configuration_id=meta.get("start_configuration_id"),
        target_configuration_id=meta.get("target_configuration_id"),
        success=meta.get("success"),
        failure_reason=meta.get("failure_reason"),
        lighting_condition=meta.get("lighting_condition"),
        occlusion_condition=meta.get("occlusion_condition"),
        operator=meta.get("operator"),
        schema_version=meta.get("schema_version", LEGACY_VELOCITY_SCHEMA_VERSION),
        action_source=meta.get("action_source"),
    )

    state_cls = STATE_CLASS_BY_SCHEMA[metadata.schema_version]
    state_columns = STATE_COLUMNS_BY_SCHEMA[metadata.schema_version]
    action_cls = ACTION_CLASS_BY_SCHEMA[metadata.schema_version]
    action_columns = ACTION_COLUMNS_BY_SCHEMA[metadata.schema_version]
    steps: list[RoverStep] = []
    with (directory / "steps.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            timestamp_s = float(row["timestamp_s"])
            state = state_cls(*(float(row[c]) for c in state_columns))
            action = action_cls(*(float(row[c]) for c in action_columns))
            front_left = CameraObservation(
                image_path=row["front_left_path"], timestamp_s=float(row["front_left_timestamp_s"]),
            )
            front_right: Optional[CameraObservation] = None
            if row.get("front_right_path"):
                front_right = CameraObservation(
                    image_path=row["front_right_path"], timestamp_s=float(row["front_right_timestamp_s"]),
                )
            observation = RoverObservation(
                timestamp_s=timestamp_s, front_left=front_left, state=state, front_right=front_right,
            )
            steps.append(RoverStep(observation=observation, action=action))

    return RoverEpisode(
        episode_id=metadata_yaml["episode_id"],
        task=RoverTask(instruction=metadata_yaml["instruction"]),
        steps=steps,
        metadata=metadata,
    )
