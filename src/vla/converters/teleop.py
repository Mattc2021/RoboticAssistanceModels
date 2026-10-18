"""Raw teleop episode -> canonical RoverEpisode (schema 2.0: left/right wheel
velocity in m/s).

This converter is the only place raw teleop data becomes a RoverEpisode, and
it is deliberately strict:

* The default action mapping (`wheel_velocity_action_mapping`) is a direct,
  no-conversion pass-through: the raw command's `left_wheel_velocity_mps`/
  `right_wheel_velocity_mps` fields become the RoverAction verbatim. This is
  valid only when the raw recording has already produced canonical wheel
  velocity in m/s. The currently observed rover command topic is body-space
  Twist, so present ROS2 sessions are NOT eligible for this direct mapping
  until a verified differential-drive adapter supplies these canonical fields. If the raw
  episode's declared command_fields do not include both required fields,
  promotion rejects the episode with a clear reason instead of guessing or
  crashing on a KeyError. A caller may still pass a different
  `action_mapping` explicitly (e.g. for tests).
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
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Optional

import yaml

from vla.converters.base import RoverEpisodeConverter
from vla.schemas import (
    STATE_FIELDS,
    CameraObservation,
    RoverAction,
    RoverEpisode,
    RoverEpisodeMetadata,
    RoverObservation,
    RoverState,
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
from vla.teleop.synchronization import match_nearest

ActionMapping = Callable[[Mapping[str, float]], RoverAction]

WHEEL_VELOCITY_COMMAND_FIELDS = ("left_wheel_velocity_mps", "right_wheel_velocity_mps")


def wheel_velocity_action_mapping(command: Mapping[str, float]) -> RoverAction:
    """Schema 2.0 direct pass-through for raw sessions that already contain
    canonical per-wheel velocity in m/s.

    The current physical ROS2 hook records body-space Twist instead, so it
    cannot use this mapping until a verified adapter produces these fields.
    No torque/PWM/current/ODrive-turns conversion belongs here.
    """
    return RoverAction(
        left_wheel_velocity_mps=command["left_wheel_velocity_mps"],
        right_wheel_velocity_mps=command["right_wheel_velocity_mps"],
    )


@dataclass(frozen=True)
class TeleopAlignmentConfig:
    state_tolerance_s: float = 0.05
    command_tolerance_s: float = 0.05
    camera_tolerance_s: float = 0.02  # front_right <-> front_left pairing only; cameras are not assumed synchronized
    min_usable_frames: int = 10

    def __post_init__(self) -> None:
        if min(self.state_tolerance_s, self.command_tolerance_s, self.camera_tolerance_s) < 0:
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
    unmatched_state_records: int = 0
    unmatched_command_records: int = 0
    invalid_state_records: int = 0
    invalid_command_records: int = 0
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
    def __init__(self, *, action_mapping: Optional[ActionMapping] = None, alignment: TeleopAlignmentConfig = TeleopAlignmentConfig(),
                 output_dir: Optional[Path] = None):
        # Defaults to the confirmed wheel-velocity mapping; pass an explicit
        # action_mapping only to override it (e.g. in tests).
        self.action_mapping = action_mapping or wheel_velocity_action_mapping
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
        missing_state = [f for f in STATE_FIELDS if f not in telemetry_fields]
        if missing_state:
            report.reasons.append(
                f"rover telemetry does not provide required RoverState field(s) {missing_state}; "
                "they are not fabricated. Confirm what the rover actually reports (Question 2)."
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
            state_ts, state_vals, state_invalid = self._valid_rows(telemetry_rows, STATE_FIELDS)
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
            cmd_match = match_nearest(left_ts, cmd_ts, self.alignment.command_tolerance_s)
        except ValueError as exc:
            report.reasons.append(str(exc))
            return None, report

        right_match = match_nearest(left_ts, [float(r["timestamp_s"]) for r in right], self.alignment.camera_tolerance_s)
        right_by_frame = {m.primary_index: m.secondary_index for m in right_match.matches}
        state_by_frame = {m.primary_index: m.secondary_index for m in state_match.matches}
        cmd_by_frame = {m.primary_index: m.secondary_index for m in cmd_match.matches}
        usable_frames = sorted(set(state_by_frame) & set(cmd_by_frame))
        report.frames_usable = len(usable_frames)
        report.unmatched_camera_frames = len(left_ts) - len(usable_frames)
        report.unmatched_state_records = len(state_match.unmatched_secondary)
        report.unmatched_command_records = len(cmd_match.unmatched_secondary)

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
            state = RoverState(**{f: state_values[f] for f in STATE_FIELDS})
            action = self.action_mapping(command_values)
            if not isinstance(action, RoverAction):
                raise TypeError("action_mapping must return a RoverAction")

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