"""Raw teleop episode -> canonical RoverEpisode. Defaults to schema 3.0 (the
current physical rover contract); schema 2.0 is kept only for historical
fixtures/tests -- see src/vla/schemas.py's module docstring for why.

This converter is the only place raw teleop data becomes a RoverEpisode, and
it is deliberately strict:

* The default action mapping is schema-specific and always a direct,
  no-conversion pass-through (DEFAULT_ACTION_MAPPING_BY_SCHEMA):
  - schema 3.0 (`twist_passthrough_action_mapping`): the raw command's
    `linear_velocity_mps`/`angular_velocity_radps` fields (the same
    body-space Twist already consumed by the motor-driver node) become the
    action verbatim.
  - schema 2.0 (`wheel_velocity_action_mapping`, historical): the raw
    command's `left_wheel_velocity_mps`/`right_wheel_velocity_mps` fields
    become the action verbatim. Valid only when the raw recording already
    produced canonical per-wheel m/s, which no real ROS2 session ever has --
    kept for historical fixtures/tests only, never for current promotion.
  If the raw episode's declared command_fields don't include the mapping's
  required fields, promotion rejects the episode with a clear reason
  instead of guessing or crashing on a KeyError. A caller may still pass a
  different `action_mapping` explicitly (e.g. for tests).
* Required state fields are schema-specific too (STATE_FIELDS_BY_SCHEMA):
  schema 3.0 requires the six raw ODrive telemetry fields; it does NOT
  require x_m/y_m/yaw_rad or wheel velocity in m/s, which the rover does
  not expose (see src/vla/schemas.py). Nothing is fabricated to satisfy an
  older schema's state shape.
* It never fabricates state or commands. A state record with any missing
  declared-required field is excluded and counted, not filled in.
* It never interpolates. A frame is kept only if a state record AND a command
  record each fall within the configured tolerance, and each keeps its own
  original raw timestamp.
* Action source is chosen explicitly and never mixed: the controller-accepted
  command stream if the episode has one, otherwise the operator-requested
  stream, and the choice is recorded in the report and in
  RoverEpisodeMetadata.action_source.
* Raw files are only read and copied. Nothing under the raw directory is
  modified.
"""
from __future__ import annotations

import csv
import math
import shutil
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Optional

import yaml

from vla.converters.base import RoverEpisodeConverter
from vla.schemas import (
    ACTION_CLASS_BY_SCHEMA,
    PHYSICAL_TELEOP_SCHEMA_VERSION,
    ROVER_EPISODE_SCHEMA_VERSION,
    STATE_CLASS_BY_SCHEMA,
    STATE_FIELDS_BY_SCHEMA,
    ActionType,
    CameraObservation,
    LegacyVelocityAction,
    RoverAction,
    RoverEpisode,
    RoverEpisodeMetadata,
    RoverObservation,
    RoverStep,
    RoverTask,
)
from vla.teleop.recorder import CAMERA_INDEX_FILENAME
from vla.teleop.schemas import (
    COMMANDS_FILENAME,
    EPISODE_METADATA_FILENAME,
    EVENTS_FILENAME,
    RAW_FORMAT_VERSION,
    TELEMETRY_FILENAME,
    EventType,
)
from vla.teleop.synchronization import match_latest_before, match_nearest

ActionMapping = Callable[[Mapping[str, float]], ActionType]

WHEEL_VELOCITY_COMMAND_FIELDS = ("left_wheel_velocity_mps", "right_wheel_velocity_mps")
TWIST_COMMAND_FIELDS = ("linear_velocity_mps", "angular_velocity_radps")

# Teleop promotion only ever targets these two schemas (3.0 default, 2.0 historical) --
# schema 1.0 episodes come from the simulator/fixtures, never from raw teleop sessions.
SUPPORTED_TELEOP_SCHEMA_VERSIONS = (ROVER_EPISODE_SCHEMA_VERSION, PHYSICAL_TELEOP_SCHEMA_VERSION)


def wheel_velocity_action_mapping(command: Mapping[str, float]) -> RoverAction:
    """Schema 2.0 (historical) direct pass-through for raw sessions that
    already contain canonical per-wheel velocity in m/s. No real ROS2
    session has ever produced these fields -- kept for historical
    fixtures/tests only; see twist_passthrough_action_mapping for the
    current (schema 3.0) physical mapping.
    """
    return RoverAction(
        left_wheel_velocity_mps=command["left_wheel_velocity_mps"],
        right_wheel_velocity_mps=command["right_wheel_velocity_mps"],
    )


def twist_passthrough_action_mapping(command: Mapping[str, float]) -> LegacyVelocityAction:
    """Schema 3.0 (current) direct pass-through: the raw command's
    linear_velocity_mps/angular_velocity_radps fields become the action
    verbatim. This is the same body-space Twist command already consumed by
    the rover's motor-driver node (/cmd_vel_joy) -- no wheel-m/s conversion,
    no geometry, no torque/PWM/turns-per-second conversion belongs here.
    """
    return LegacyVelocityAction(
        linear_velocity_mps=command["linear_velocity_mps"],
        angular_velocity_radps=command["angular_velocity_radps"],
    )


DEFAULT_ACTION_MAPPING_BY_SCHEMA: dict[str, ActionMapping] = {
    ROVER_EPISODE_SCHEMA_VERSION: wheel_velocity_action_mapping,
    PHYSICAL_TELEOP_SCHEMA_VERSION: twist_passthrough_action_mapping,
}


@dataclass(frozen=True)
class TeleopAlignmentConfig:
    state_tolerance_s: float = 0.05
    # No longer used for command matching (see command_max_age_s below) -- kept so existing
    # configs/teleop_collection*.yaml files and callers that still set it don't break.
    command_tolerance_s: float = 0.05
    # Bounded sample-and-hold window for commands: a camera frame may use the most recent
    # command at or before its own timestamp, but only while
    # frame_timestamp - command_timestamp <= command_max_age_s. Chosen from real operator
    # command timing on session_20261021_173121 (median inter-command dt ~0.009s, p99 ~0.079s,
    # dense "actively driving" cluster tops out at ~0.103s, then a clear gap to the next
    # observed value at 0.223s) -- comfortably above normal jitter, comfortably below the
    # smallest observed genuine pause. See docs/teleop_collection.md's "Command alignment"
    # section for the full analysis; never raise this past a genuine pause just to improve
    # retention.
    command_max_age_s: float = 0.15
    camera_tolerance_s: float = 0.02  # front_right <-> front_left pairing only; cameras are not assumed synchronized
    min_usable_frames: int = 10

    def __post_init__(self) -> None:
        if min(self.state_tolerance_s, self.command_tolerance_s, self.command_max_age_s, self.camera_tolerance_s) < 0:
            raise ValueError("alignment tolerances must be >= 0")
        if self.min_usable_frames < 1:
            raise ValueError("min_usable_frames must be >= 1")


@dataclass
class TeleopConversionReport:
    episode_id: str
    status: str  # PROMOTED | REJECTED
    frames_saved: int = 0
    frames_usable: int = 0
    unmatched_camera_frames: int = 0
    # Breaks unmatched_camera_frames down by WHY a frame was rejected -- state unavailable,
    # command unavailable/stale, or both -- rather than one combined count.
    frames_missing_state: int = 0
    frames_missing_command: int = 0
    frames_missing_both: int = 0
    unmatched_state_records: int = 0
    unmatched_command_records: int = 0
    invalid_state_records: int = 0
    invalid_command_records: int = 0
    # Command-hold diagnostics (match_latest_before): how many usable frames used a command
    # from strictly before their own timestamp (held, not a byte-exact-same-instant match),
    # and the age (frame_timestamp - command_timestamp) distribution across all usable frames.
    commands_matched_by_hold: int = 0
    mean_command_age_s: Optional[float] = None
    median_command_age_s: Optional[float] = None
    p95_command_age_s: Optional[float] = None
    max_command_age_s: Optional[float] = None
    action_stream: Optional[str] = None
    outcome: Optional[str] = None
    reasons: list[str] = field(default_factory=list)


def _to_float_or_none(value: Optional[str]) -> Optional[float]:
    if value is None or value == "":
        return None
    return float(value)


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _current_commit() -> Optional[str]:
    from vla.environment import _current_git_commit

    return _current_git_commit()


class TeleopConverter(RoverEpisodeConverter):
    def __init__(self, *, schema_version: str = PHYSICAL_TELEOP_SCHEMA_VERSION,
                 action_mapping: Optional[ActionMapping] = None,
                 alignment: TeleopAlignmentConfig = TeleopAlignmentConfig(),
                 output_dir: Optional[Path] = None):
        if schema_version not in SUPPORTED_TELEOP_SCHEMA_VERSIONS:
            raise ValueError(
                f"TeleopConverter only promotes to {SUPPORTED_TELEOP_SCHEMA_VERSIONS}, got {schema_version!r} "
                "(schema 1.0 episodes come from the simulator/fixtures, never from raw teleop sessions)"
            )
        self.schema_version = schema_version
        self.state_fields = STATE_FIELDS_BY_SCHEMA[schema_version]
        self.state_class = STATE_CLASS_BY_SCHEMA[schema_version]
        self.action_class = ACTION_CLASS_BY_SCHEMA[schema_version]
        # Defaults to the schema's own confirmed direct-pass-through mapping;
        # pass an explicit action_mapping only to override it (e.g. in tests).
        self.action_mapping = action_mapping or DEFAULT_ACTION_MAPPING_BY_SCHEMA[schema_version]
        self.alignment = alignment
        self.output_dir = Path(output_dir) if output_dir is not None else None

    def convert(self, source: Path) -> RoverEpisode:
        """Interface entry point: `source` is a raw episode directory."""
        episode, _ = self.convert_with_report(source, self.output_dir)
        if episode is None:
            raise ValueError("raw episode was rejected; see convert_with_report() for reasons")
        return episode

    def convert_with_report(self, raw_episode_dir: Path, output_dir: Optional[Path], *,
                            alignment_only: bool = False) -> tuple[Optional[RoverEpisode], TeleopConversionReport]:
        """alignment_only=True runs every timestamp check and returns the
        counts without invoking the action mapping and without writing an
        episode. It is how unmatched data is reported even before promotion
        is attempted."""
        raw_episode_dir = Path(raw_episode_dir)
        if output_dir is None and not alignment_only:
            raise ValueError("an output directory is required to write the promoted episode")
        output_dir = Path(output_dir) if output_dir is not None else None

        meta_path = raw_episode_dir / EPISODE_METADATA_FILENAME
        if not meta_path.is_file():
            return None, TeleopConversionReport(episode_id=raw_episode_dir.name, status="REJECTED",
                                                reasons=["raw metadata.yaml missing"])
        raw_meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
        episode_id = raw_meta["episode_id"]
        report = TeleopConversionReport(episode_id=episode_id, status="REJECTED")
        if raw_meta.get("raw_format_version") != RAW_FORMAT_VERSION:
            report.reasons.append(f"raw_format_version {raw_meta.get('raw_format_version')!r} != {RAW_FORMAT_VERSION!r}")
            return None, report

        outcome = self._outcome(raw_episode_dir)
        report.outcome = outcome.value if outcome else None

        telemetry_fields = tuple(raw_meta.get("telemetry_fields", []))
        missing_state = [f for f in self.state_fields if f not in telemetry_fields]
        if missing_state:
            report.reasons.append(
                f"rover telemetry does not provide required schema {self.schema_version} state field(s) "
                f"{missing_state}; they are not fabricated. Confirm what the rover actually reports "
                "(docs/teleop_collection.md hardware questions)."
            )
            return None, report

        # --- camera frames (primary = front_left, raw timestamps preserved)
        index_rows = _read_csv(raw_episode_dir / CAMERA_INDEX_FILENAME)
        left = sorted(
            [r for r in index_rows if r["camera_name"] == "front_left" and r["status"] == "SAVED"],
            key=lambda r: float(r["timestamp_s"]),
        )
        right = sorted(
            [r for r in index_rows if r["camera_name"] == "front_right" and r["status"] == "SAVED"],
            key=lambda r: float(r["timestamp_s"]),
        )
        report.frames_saved = len(left)
        if not left:
            report.reasons.append("no saved front_left frames")
            return None, report

        left_ts = [float(r["timestamp_s"]) for r in left]
        try:
            # --- telemetry (state)
            telemetry_rows = _read_csv(raw_episode_dir / TELEMETRY_FILENAME)
            state_ts, state_vals, state_invalid = self._valid_rows(telemetry_rows, self.state_fields)
            report.invalid_state_records = state_invalid

            # --- commands (choose one stream explicitly)
            command_rows = _read_csv(raw_episode_dir / COMMANDS_FILENAME)
            accepted = [r for r in command_rows if r["kind"] == "controller_accepted"]
            requested = [r for r in command_rows if r["kind"] == "operator_requested"]
            chosen_rows, report.action_stream = (accepted, "controller_accepted") if accepted else (requested, "operator_requested")
            if not chosen_rows:
                report.reasons.append("no command records (neither controller_accepted nor operator_requested)")
                return None, report
            cmd_fields = tuple(raw_meta.get("command_fields", []))
            cmd_ts, cmd_vals, cmd_invalid = self._valid_rows(chosen_rows, cmd_fields)
            report.invalid_command_records = cmd_invalid

            state_match = match_nearest(left_ts, state_ts, self.alignment.state_tolerance_s)
            # Bounded sample-and-hold, not nearest-neighbor: a command stays the "active"
            # expert action for every frame until a newer command supersedes it, up to
            # command_max_age_s old. See TeleopAlignmentConfig.command_max_age_s and
            # docs/teleop_collection.md's "Command alignment" section for why.
            cmd_match = match_latest_before(left_ts, cmd_ts, self.alignment.command_max_age_s)
        except ValueError as exc:
            report.reasons.append(str(exc))
            return None, report

        right_match = match_nearest(left_ts, [float(r["timestamp_s"]) for r in right], self.alignment.camera_tolerance_s)
        right_by_frame = {m.primary_index: m.secondary_index for m in right_match.matches}
        state_by_frame = {m.primary_index: m.secondary_index for m in state_match.matches}
        cmd_by_frame = {m.primary_index: m.secondary_index for m in cmd_match.matches}
        # age_s = frame_timestamp - command_timestamp = -delta_s (match_latest_before's delta_s
        # is source_ts - target_ts, i.e. <= 0 by construction).
        cmd_age_by_frame = {m.primary_index: -m.delta_s for m in cmd_match.matches}
        usable_frames = sorted(set(state_by_frame) & set(cmd_by_frame))
        report.frames_usable = len(usable_frames)
        report.unmatched_camera_frames = len(left_ts) - len(usable_frames)
        report.unmatched_state_records = len(state_match.unmatched_secondary)
        report.unmatched_command_records = len(cmd_match.unmatched_secondary)

        has_state = set(state_by_frame)
        has_command = set(cmd_by_frame)
        all_frame_indices = set(range(len(left_ts)))
        missing_state = all_frame_indices - has_state
        missing_command = all_frame_indices - has_command
        report.frames_missing_state = len(missing_state & has_command)
        report.frames_missing_command = len(missing_command & has_state)
        report.frames_missing_both = len(missing_state & missing_command)

        usable_ages = [cmd_age_by_frame[i] for i in usable_frames]
        report.commands_matched_by_hold = sum(1 for age in usable_ages if age > 0.0)
        if usable_ages:
            sorted_ages = sorted(usable_ages)
            p95_index = min(len(sorted_ages) - 1, int(math.ceil(0.95 * len(sorted_ages))) - 1)
            report.mean_command_age_s = statistics.mean(usable_ages)
            report.median_command_age_s = statistics.median(usable_ages)
            report.p95_command_age_s = sorted_ages[p95_index]
            report.max_command_age_s = max(usable_ages)

        if len(usable_frames) < self.alignment.min_usable_frames:
            report.reasons.append(
                f"only {len(usable_frames)} usable frames; minimum is {self.alignment.min_usable_frames}"
            )
            return None, report

        if alignment_only:
            report.status = "ALIGNMENT_ONLY"
            return None, report

        # Fail cleanly (one reason, not a mid-loop KeyError) if the raw
        # session's declared command_fields don't support the action mapping --
        # e.g. an older session recorded before left/right_wheel_velocity_mps
        # were the declared command fields.
        try:
            self.action_mapping(cmd_vals[0])
        except KeyError as exc:
            report.reasons.append(
                f"raw command_fields {cmd_fields} do not include field {exc} required by the action "
                "mapping; see docs/teleop_collection.md (hardware questions)."
            )
            return None, report

        # --- copy (never move) the referenced images into the promoted episode
        output_dir.mkdir(parents=True, exist_ok=True)
        steps: list[RoverStep] = []
        for p_idx in usable_frames:
            frame_row = left[p_idx]
            state_values = state_vals[state_by_frame[p_idx]]
            command_values = cmd_vals[cmd_by_frame[p_idx]]
            state = self.state_class(**{f: state_values[f] for f in self.state_fields})
            action = self.action_mapping(command_values)
            if not isinstance(action, self.action_class):
                raise TypeError(f"action_mapping must return a {self.action_class.__name__} for schema {self.schema_version}")

            left_rel = frame_row["image_path"]
            self._copy_image(raw_episode_dir, output_dir, left_rel)

            right_obs = right[right_by_frame[p_idx]] if p_idx in right_by_frame else None
            if right_obs is not None:
                self._copy_image(raw_episode_dir, output_dir, right_obs["image_path"])
                right_camera = CameraObservation(image_path=right_obs["image_path"], timestamp_s=float(right_obs["timestamp_s"]))
            else:
                right_camera = None

            obs = RoverObservation(
                timestamp_s=left_ts[p_idx],
                front_left=CameraObservation(image_path=left_rel, timestamp_s=left_ts[p_idx]),
                state=state,
                front_right=right_camera,
            )
            steps.append(RoverStep(observation=obs, action=action))

        metadata = RoverEpisodeMetadata(
            episode_id=episode_id,
            source="teleop",
            source_run=raw_meta["session_id"],
            source_version=RAW_FORMAT_VERSION,
            source_commit=_current_commit(),
            environment_id=raw_meta.get("environment_id"),
            object_category=raw_meta.get("object_category"),
            object_instance_id=raw_meta.get("object_instance_id"),
            success=(True if outcome is EventType.EPISODE_SUCCESS else False if outcome in (EventType.EPISODE_FAILURE, EventType.EPISODE_ABORT) else None),
            failure_reason=(report.outcome if outcome in (EventType.EPISODE_FAILURE, EventType.EPISODE_ABORT) else None),
            operator=raw_meta.get("operator"),
            action_source=report.action_stream,
            schema_version=self.schema_version,
        )
        episode = RoverEpisode(episode_id=episode_id, task=RoverTask(instruction=raw_meta["instruction"]),
                               steps=steps, metadata=metadata)
        from vla.episode import save_episode

        save_episode(episode, output_dir)
        report.status = "PROMOTED"
        return episode, report

    # --- helpers -----------------------------------------------------------

    def _outcome(self, raw_episode_dir: Path) -> Optional[EventType]:
        outcome = None
        for row in _read_csv(raw_episode_dir / EVENTS_FILENAME):
            if row["event_type"] in {EventType.EPISODE_SUCCESS.value, EventType.EPISODE_FAILURE.value, EventType.EPISODE_ABORT.value}:
                outcome = EventType(row["event_type"])
        return outcome

    def _valid_rows(self, rows: list[dict], fields: tuple[str, ...]) -> tuple[list[float], list[dict], int]:
        """Keeps rows whose every required field is present. Invalid rows are
        counted, never repaired. Also enforces raw timestamp monotonicity."""
        ts_list: list[float] = []
        values: list[dict] = []
        invalid = 0
        for row in rows:
            ts = float(row["timestamp_s"])
            vals = {f: _to_float_or_none(row.get(f)) for f in fields}
            if any(v is None for v in vals.values()):
                invalid += 1
                continue
            ts_list.append(ts)
            values.append(vals)
        order = sorted(range(len(ts_list)), key=lambda i: ts_list[i])
        if order != list(range(len(ts_list))):
            raise ValueError("raw telemetry/command timestamps are not monotonic; refusing to re-sort raw data")
        return ts_list, values, invalid

    def _copy_image(self, raw_episode_dir: Path, output_dir: Path, rel_path: str) -> None:
        src = raw_episode_dir / rel_path
        dst = output_dir / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            return
        shutil.copy2(src, dst)