"""Dataset-level validation for persisted RoverEpisode directories.

Deliberately reads the raw `metadata.yaml`/`steps.csv` files itself rather
than going through `episode.load_episode` -- that loader's dataclasses
raise immediately on the first bad value, which is right for trusted
in-memory construction but wrong for a validator, whose whole job is to
keep going and report *everything* wrong with a dataset in one pass (the
same "never silently repair, but do accumulate a report" split Day 5 used
for tracking/grounding validation).

Checks the mistakes most likely to poison VLA training: non-finite state/
action, backwards or duplicate timestamps, missing primary-camera
(front_left) frames, an instruction that changes mid-episode, malformed
actions, and (once configured) action values outside the rover's real
safety bounds.
"""
from __future__ import annotations

import csv
import math
import yaml
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from vla.schemas import (
    ACTION_FIELDS_BY_SCHEMA,
    LEGACY_VELOCITY_SCHEMA_VERSION,
    PHYSICAL_TELEOP_SCHEMA_VERSION,
    ROVER_EPISODE_SCHEMA_VERSION,
    STATE_FIELDS_BY_SCHEMA,
    SUPPORTED_SCHEMA_VERSIONS,
    VALID_SOURCES,
)

# Schema versions whose action is body-space [linear_velocity_mps, angular_velocity_radps] and
# therefore share one bounds check (ActionBounds) -- schema 3.0 reuses schema 1.0's action type
# verbatim (see src/vla/schemas.py), so the same bounds concept applies to both.
_BODY_VELOCITY_ACTION_SCHEMAS = (LEGACY_VELOCITY_SCHEMA_VERSION, PHYSICAL_TELEOP_SCHEMA_VERSION)

# TODO(SAFETY): No per-wheel velocity bounds exist for schema 2.0 yet. They must come from the
# hardware team (min/max m/s per wheel) and are never invented here. Unblocked by real limits
# from the rover builder; see WheelVelocityActionBounds below and docs/teleop_collection.md.


def action_bounds_from_config(config) -> ActionBounds:
    limits = config.action_limits
    return ActionBounds(
        linear_velocity_min=limits.linear_velocity_min,
        linear_velocity_max=limits.linear_velocity_max,
        angular_velocity_min=limits.angular_velocity_min,
        angular_velocity_max=limits.angular_velocity_max,
    )


def _action_columns(schema_version: str) -> tuple[str, ...]:
    return tuple(f"action_{f}" for f in ACTION_FIELDS_BY_SCHEMA[schema_version])


def _state_columns(schema_version: str) -> tuple[str, ...]:
    # Column names are exactly the schema's own state field names, unprefixed --
    # see episode.py's STATE_COLUMNS_BY_SCHEMA for the same convention.
    return tuple(STATE_FIELDS_BY_SCHEMA[schema_version])


@dataclass(frozen=True)
class ValidationIssue:
    severity: str  # "ERROR" | "WARNING"
    code: str
    detail: str


@dataclass(frozen=True)
class ActionBounds:
    """Schema 1.0 (legacy velocity) bounds only. Do not reuse for schema 2.0
    per-wheel actions -- see WheelVelocityActionBounds."""

    linear_velocity_min: float
    linear_velocity_max: float
    angular_velocity_min: float
    angular_velocity_max: float

    def contains(self, linear_velocity_mps: float, angular_velocity_radps: float) -> bool:
        return (
            self.linear_velocity_min <= linear_velocity_mps <= self.linear_velocity_max
            and self.angular_velocity_min <= angular_velocity_radps <= self.angular_velocity_max
        )


@dataclass(frozen=True)
class WheelVelocityActionBounds:
    """Schema 2.0 (per-wheel velocity) bounds. None of these are invented --
    construct this only from real hardware limits supplied by the rover
    builder. Finite values are still always required (see NONFINITE_ACTION
    below); these bounds are a separate, optional safety check on top of
    that, enforced only when configured."""

    left_wheel_velocity_min_mps: float
    left_wheel_velocity_max_mps: float
    right_wheel_velocity_min_mps: float
    right_wheel_velocity_max_mps: float

    def contains(self, left_wheel_velocity_mps: float, right_wheel_velocity_mps: float) -> bool:
        return (
            self.left_wheel_velocity_min_mps <= left_wheel_velocity_mps <= self.left_wheel_velocity_max_mps
            and self.right_wheel_velocity_min_mps <= right_wheel_velocity_mps <= self.right_wheel_velocity_max_mps
        )


def _to_float(value: str) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def compute_temporal_stats(timestamps: list[float]) -> dict:
    """Mean/median Hz, P95 dt, largest gap -- informational, not pass/fail.
    Does not require constant frequency, just records what the real
    sampling looked like."""
    if len(timestamps) < 2:
        return {
            "mean_hz": None, "median_hz": None, "p95_dt_s": None,
            "largest_gap_s": None, "num_steps": len(timestamps),
        }
    deltas = [b - a for a, b in zip(timestamps, timestamps[1:])]
    positive_deltas = [d for d in deltas if d > 0]
    sorted_deltas = sorted(deltas)
    p95_index = min(len(sorted_deltas) - 1, int(math.ceil(0.95 * len(sorted_deltas))) - 1)
    mean_dt = sum(positive_deltas) / len(positive_deltas) if positive_deltas else None
    median_dt = sorted(positive_deltas)[len(positive_deltas) // 2] if positive_deltas else None
    return {
        "mean_hz": (1.0 / mean_dt) if mean_dt else None,
        "median_hz": (1.0 / median_dt) if median_dt else None,
        "p95_dt_s": sorted_deltas[p95_index],
        "largest_gap_s": max(deltas),
        "num_steps": len(timestamps),
    }


def validate_episode_directory(
    episode_dir: Path,
    *,
    action_bounds: Optional[ActionBounds] = None,
    wheel_velocity_bounds: Optional[WheelVelocityActionBounds] = None,
    require_front_right: bool = False,
) -> dict:
    """Validate one persisted episode directory. Returns a report dict with
    `issues` (list[ValidationIssue]) and `temporal_stats`."""
    episode_dir = Path(episode_dir)
    issues: list[ValidationIssue] = []

    metadata_path = episode_dir / "metadata.yaml"
    steps_csv_path = episode_dir / "steps.csv"
    if not metadata_path.is_file():
        return {"issues": [ValidationIssue("ERROR", "MISSING_FILE", "metadata.yaml not found")],
                "temporal_stats": {}, "episode_id": None, "num_steps": 0}
    if not steps_csv_path.is_file():
        return {"issues": [ValidationIssue("ERROR", "MISSING_FILE", "steps.csv not found")],
                "temporal_stats": {}, "episode_id": None, "num_steps": 0}

    metadata_yaml = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    episode_id = metadata_yaml.get("episode_id")
    instruction = metadata_yaml.get("instruction")
    metadata = metadata_yaml.get("metadata", {})

    if not instruction or not str(instruction).strip():
        issues.append(ValidationIssue("ERROR", "MISSING_INSTRUCTION", "instruction is empty or missing"))

    schema_version = metadata.get("schema_version")
    if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        issues.append(ValidationIssue(
            "ERROR", "UNKNOWN_SCHEMA_VERSION",
            f"schema_version={schema_version!r}, supported: {SUPPORTED_SCHEMA_VERSIONS}",
        ))
    action_cols = _action_columns(schema_version) if schema_version in SUPPORTED_SCHEMA_VERSIONS else ()
    state_cols = _state_columns(schema_version) if schema_version in SUPPORTED_SCHEMA_VERSIONS else ()
    if metadata.get("source") not in VALID_SOURCES:
        issues.append(ValidationIssue(
            "ERROR", "UNKNOWN_SOURCE", f"source={metadata.get('source')!r} not in {VALID_SOURCES}",
        ))

    rows = list(csv.DictReader(steps_csv_path.open(encoding="utf-8")))
    if not rows:
        issues.append(ValidationIssue("ERROR", "EMPTY_EPISODE", "episode has zero steps"))

    timestamps: list[float] = []
    for i, row in enumerate(rows):
        ts = _to_float(row.get("timestamp_s"))
        if ts is None:
            issues.append(ValidationIssue("ERROR", "INVALID_TIMESTAMP", f"step {i}: unparseable timestamp_s"))
        else:
            timestamps.append(ts)

        row_task = row.get("task")
        if row_task is not None and instruction is not None and row_task != instruction:
            issues.append(ValidationIssue(
                "ERROR", "INCONSISTENT_INSTRUCTION",
                f"step {i}: task={row_task!r} differs from episode instruction {instruction!r}",
            ))

        state_values = {f: _to_float(row.get(f)) for f in state_cols}
        if not state_cols:
            issues.append(ValidationIssue("ERROR", "INVALID_STATE", f"step {i}: unknown schema_version, cannot check state"))
        for field_name, value in state_values.items():
            if value is None:
                issues.append(ValidationIssue("ERROR", "INVALID_STATE", f"step {i}: unparseable {field_name}"))
            elif not math.isfinite(value):
                issues.append(ValidationIssue("ERROR", "NONFINITE_STATE", f"step {i}: {field_name}={value}"))

        action_values = [_to_float(row.get(c)) for c in action_cols]
        if not action_cols or any(v is None for v in action_values):
            issues.append(ValidationIssue("ERROR", "INVALID_ACTION", f"step {i}: unparseable action"))
        elif not all(math.isfinite(v) for v in action_values):
            issues.append(ValidationIssue(
                "ERROR", "NONFINITE_ACTION", f"step {i}: action={tuple(action_values)}",
            ))
        elif (schema_version in _BODY_VELOCITY_ACTION_SCHEMAS and action_bounds is not None
              and not action_bounds.contains(*action_values)):
            issues.append(ValidationIssue(
                "ERROR", "ACTION_OUT_OF_BOUNDS",
                f"step {i}: action={tuple(action_values)} outside configured velocity bounds",
            ))
        elif (schema_version == ROVER_EPISODE_SCHEMA_VERSION and wheel_velocity_bounds is not None
              and not wheel_velocity_bounds.contains(*action_values)):
            issues.append(ValidationIssue(
                "ERROR", "ACTION_OUT_OF_BOUNDS",
                f"step {i}: action={tuple(action_values)} outside configured per-wheel velocity bounds",
            ))

        front_left_path = row.get("front_left_path") or ""
        if not front_left_path:
            issues.append(ValidationIssue("ERROR", "MISSING_PRIMARY_CAMERA", f"step {i}: front_left_path is empty"))
        elif not (episode_dir / front_left_path).is_file():
            issues.append(ValidationIssue(
                "ERROR", "MISSING_PRIMARY_CAMERA", f"step {i}: front_left_path {front_left_path!r} does not exist on disk",
            ))

        front_right_path = row.get("front_right_path") or ""
        if not front_right_path:
            if require_front_right:
                issues.append(ValidationIssue("ERROR", "MISSING_SECONDARY_CAMERA", f"step {i}: front_right_path is empty"))
        elif not (episode_dir / front_right_path).is_file():
            issues.append(ValidationIssue(
                "ERROR", "MISSING_SECONDARY_CAMERA", f"step {i}: front_right_path {front_right_path!r} does not exist on disk",
            ))

    for i in range(1, len(timestamps)):
        if timestamps[i] == timestamps[i - 1]:
            issues.append(ValidationIssue("ERROR", "DUPLICATE_TIMESTAMP", f"step {i}: timestamp repeats {timestamps[i]}"))
        elif timestamps[i] < timestamps[i - 1]:
            issues.append(ValidationIssue(
                "ERROR", "NONMONOTONIC_TIMESTAMPS",
                f"step {i}: timestamp {timestamps[i]} precedes step {i - 1}'s {timestamps[i - 1]}",
            ))

    return {
        "episode_id": episode_id,
        "num_steps": len(rows),
        "issues": issues,
        "temporal_stats": compute_temporal_stats(timestamps),
    }


def validate_dataset(
    root_dir: Path, *, action_bounds: Optional[ActionBounds] = None,
    wheel_velocity_bounds: Optional[WheelVelocityActionBounds] = None,
) -> dict:
    """Validate every episode directory under `root_dir` (one level deep,
    each containing metadata.yaml + steps.csv) and check episode_id
    uniqueness across the whole dataset."""
    root_dir = Path(root_dir)
    episode_dirs = sorted(
        p.parent for p in root_dir.glob("*/metadata.yaml")
    ) if root_dir.is_dir() else []

    reports = {}
    seen_ids: dict[str, Path] = {}
    cross_episode_issues: list[ValidationIssue] = []
    for episode_dir in episode_dirs:
        report = validate_episode_directory(episode_dir, action_bounds=action_bounds, wheel_velocity_bounds=wheel_velocity_bounds)
        reports[episode_dir.name] = report
        episode_id = report["episode_id"]
        if episode_id is not None:
            if episode_id in seen_ids:
                cross_episode_issues.append(ValidationIssue(
                    "ERROR", "DUPLICATE_EPISODE_ID",
                    f"{episode_id!r} used by both {seen_ids[episode_id].name!r} and {episode_dir.name!r}",
                ))
            else:
                seen_ids[episode_id] = episode_dir

    total_errors = sum(1 for r in reports.values() for i in r["issues"] if i.severity == "ERROR")
    total_errors += sum(1 for i in cross_episode_issues if i.severity == "ERROR")
    total_warnings = sum(1 for r in reports.values() for i in r["issues"] if i.severity == "WARNING")
    total_warnings += sum(1 for i in cross_episode_issues if i.severity == "WARNING")

    return {
        "root_dir": str(root_dir),
        "num_episodes": len(episode_dirs),
        "episodes": reports,
        "cross_episode_issues": cross_episode_issues,
        "errors": total_errors,
        "warnings": total_warnings,
        "valid": total_errors == 0,
    }


def validate_teleop_promoted_episode(
    episode_dir: Path,
    *,
    expected_schema_version: str = PHYSICAL_TELEOP_SCHEMA_VERSION,
    min_usable_frames: int = 10,
    action_bounds: Optional[ActionBounds] = None,
    wheel_velocity_bounds: Optional[WheelVelocityActionBounds] = None,
) -> list[ValidationIssue]:
    """Physical-teleop checks layered on top of validate_episode_directory.

    Schema 3.0 (the current physical rover contract) is the default target.
    Action bounds are enforced only when real hardware bounds are passed in
    (ActionBounds for schema 1.0/3.0's body-space action, WheelVelocityActionBounds
    for the historical schema 2.0 wheel-velocity path). None means no bounds are
    configured, and that is reported as absent, not replaced by an invented default.
    """
    episode_dir = Path(episode_dir)
    issues: list[ValidationIssue] = []
    base = validate_episode_directory(episode_dir, action_bounds=action_bounds, wheel_velocity_bounds=wheel_velocity_bounds)
    issues.extend(base["issues"])

    metadata_path = episode_dir / "metadata.yaml"
    if not metadata_path.is_file():
        return issues
    raw = yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}
    meta = raw.get("metadata", {})

    if meta.get("source") != "teleop":
        issues.append(ValidationIssue("ERROR", "SOURCE_MISMATCH",
                                      f"source={meta.get('source')!r}; a physical teleop dataset must contain only source='teleop'"))
    if meta.get("schema_version") != expected_schema_version:
        issues.append(ValidationIssue("ERROR", "SCHEMA_VERSION_MISMATCH",
                                      f"schema_version={meta.get('schema_version')!r}, expected {expected_schema_version!r}"))
    if not meta.get("source_run"):
        issues.append(ValidationIssue("ERROR", "MISSING_PROVENANCE",
                                      "metadata.source_run (raw session id) is empty; provenance is required"))
    if not meta.get("source_version"):
        issues.append(ValidationIssue("ERROR", "MISSING_PROVENANCE",
                                      "metadata.source_version (raw format version) is empty"))
    if meta.get("action_source") not in ("controller_accepted", "operator_requested"):
        issues.append(ValidationIssue("ERROR", "MISSING_PROVENANCE",
                                      f"metadata.action_source={meta.get('action_source')!r}; must be "
                                      "controller_accepted or operator_requested"))

    rows_path = episode_dir / "steps.csv"
    if rows_path.is_file():
        import csv as _csv

        with rows_path.open(encoding="utf-8") as f:
            header = next(_csv.reader(f), [])
        for col in _action_columns(expected_schema_version) if expected_schema_version in SUPPORTED_SCHEMA_VERSIONS else ():
            if col not in header:
                issues.append(ValidationIssue("ERROR", "ACTION_DIMENSION",
                                              f"steps.csv is missing action column {col!r}"))
        usable = base.get("num_steps", 0)
        if usable < min_usable_frames:
            issues.append(ValidationIssue("ERROR", "TOO_FEW_FRAMES",
                                          f"{usable} usable frames; minimum is {min_usable_frames}"))

    bounds_missing = (
        (expected_schema_version in _BODY_VELOCITY_ACTION_SCHEMAS and action_bounds is None)
        or (expected_schema_version == ROVER_EPISODE_SCHEMA_VERSION and wheel_velocity_bounds is None)
    )
    if bounds_missing:
        issues.append(ValidationIssue("WARNING", "ACTION_BOUNDS_NOT_CONFIGURED",
                                      "no real hardware action bounds configured; bounds were not checked"))
    return issues
