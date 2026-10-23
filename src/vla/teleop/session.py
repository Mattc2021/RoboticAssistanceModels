"""Collection session: preflight, episode lifecycle, polling, and summary.

The session never sends motor commands. It observes the teleop input, the
rover's telemetry, and whatever the motor controller reports back as
accepted. Safety authority stays with the rover's existing mechanisms.
"""
from __future__ import annotations

import csv
import json
import shutil
import statistics
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml

from vla.teleop.recorder import CAMERA_INDEX_FILENAME, EpisodeRecorder, scan_episode_recovery
from vla.teleop.schemas import (
    COLLECTION_LOG_FILENAME,
    EVENTS_FILENAME,
    OUTCOME_EVENTS,
    RAW_FORMAT_VERSION,
    SESSION_FILENAME,
    EpisodeMetadata,
    EventType,
    SourceDeclaration,
)
from vla.teleop.sources import (
    CameraSource,
    MotorCommandSink,
    RobotStateSource,
    SourceStatus,
    TeleopCommandSource,
)

PREFLIGHT_PASS = "PASS"
PREFLIGHT_FAIL = "FAIL"
PREFLIGHT_OPTIONAL = "OPTIONAL"


@dataclass(frozen=True)
class SourceSet:
    front_left: CameraSource
    state: RobotStateSource
    command: TeleopCommandSource
    motor: MotorCommandSink
    front_right: Optional[CameraSource] = None


@dataclass(frozen=True)
class CollectionConfig:
    raw_root: Path
    operator: str
    telemetry_fields: tuple[str, ...]
    command_fields: tuple[str, ...]
    camera_queue_size: int = 8
    min_free_disk_gb: float = 5.0
    estop_available: bool = False

    def __post_init__(self) -> None:
        if not self.operator.strip():
            raise ValueError("collection config: operator must be set")
        if self.camera_queue_size < 1:
            raise ValueError("collection config: camera_queue_size must be >= 1")
        if self.min_free_disk_gb < 0:
            raise ValueError("collection config: min_free_disk_gb must be >= 0")
        if not self.telemetry_fields:
            raise ValueError("collection config: telemetry_fields must list the state fields the rover actually provides")


@dataclass(frozen=True)
class PreflightRow:
    label: str
    status: str  # PASS | FAIL | OPTIONAL
    detail: str


@dataclass
class PreflightReport:
    rows: list[PreflightRow] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return all(r.status != PREFLIGHT_FAIL for r in self.rows)

    def render(self) -> str:
        width = max(len(r.label) for r in self.rows) + 2 if self.rows else 30
        lines = [
            "===============================================",
            "   SEEING-EYE ROVER DATA COLLECTION",
            "===============================================",
            "",
        ]
        for r in self.rows:
            lines.append(f"{r.label:<{width}}{r.status:<10}{r.detail}")
        lines.append("")
        lines.append("READY" if self.ready else "NOT READY -- collection is blocked until every required row is PASS")
        return "\n".join(lines)


def _source_status(label: str, status: SourceStatus) -> PreflightRow:
    if status.ok:
        return PreflightRow(label, PREFLIGHT_PASS, status.detail)
    if status.optional:
        return PreflightRow(label, PREFLIGHT_OPTIONAL, status.detail)
    return PreflightRow(label, PREFLIGHT_FAIL, status.detail)


def run_preflight(config: CollectionConfig, sources: SourceSet, config_errors: tuple[str, ...] = ()) -> PreflightReport:
    report = PreflightReport()

    if config_errors:
        report.rows.append(PreflightRow("Configuration", PREFLIGHT_FAIL, "; ".join(config_errors)))
    else:
        report.rows.append(PreflightRow("Configuration", PREFLIGHT_PASS, "valid"))

    try:
        config.raw_root.mkdir(parents=True, exist_ok=True)
        probe = config.raw_root / ".preflight_write_probe"
        with probe.open("x", encoding="utf-8") as f:
            f.write("probe")
        probe.unlink()
        report.rows.append(PreflightRow("Output directory", PREFLIGHT_PASS, str(config.raw_root)))
    except OSError as exc:
        report.rows.append(PreflightRow("Output directory", PREFLIGHT_FAIL, f"not writable: {exc}"))

    report.rows.append(_source_status("Front-left camera", sources.front_left.preflight()))
    if sources.front_right is None:
        report.rows.append(PreflightRow("Front-right camera", PREFLIGHT_OPTIONAL, "not configured (optional)"))
    else:
        right_status = sources.front_right.preflight()
        if not right_status.ok and sources.front_right.optional:
            report.rows.append(PreflightRow("Front-right camera", PREFLIGHT_OPTIONAL, right_status.detail))
        else:
            report.rows.append(_source_status("Front-right camera", right_status))
    report.rows.append(_source_status("Robot telemetry", sources.state.preflight()))
    report.rows.append(_source_status("Teleop input", sources.command.preflight()))
    report.rows.append(_source_status("Motor connection", sources.motor.preflight()))

    try:
        free_gb = shutil.disk_usage(config.raw_root).free / (1024 ** 3)
        if free_gb >= config.min_free_disk_gb:
            report.rows.append(PreflightRow("Disk space", PREFLIGHT_PASS, f"{free_gb:.1f} GB free"))
        else:
            report.rows.append(PreflightRow("Disk space", PREFLIGHT_FAIL,
                                            f"{free_gb:.1f} GB free, need >= {config.min_free_disk_gb} GB"))
    except OSError as exc:
        report.rows.append(PreflightRow("Disk space", PREFLIGHT_FAIL, f"could not measure: {exc}"))

    return report


class CollectionSession:
    """One physical session containing many episodes. Thread-safe enough for
    a terminal loop plus a polling thread: state transitions hold a lock."""

    def __init__(self, config: CollectionConfig, sources: SourceSet, *, session_id: Optional[str] = None,
                 clock=time.monotonic):
        self.config = config
        self.sources = sources
        self.session_id = session_id or datetime.now().strftime("session_%Y%m%d_%H%M%S")
        self.session_dir = config.raw_root / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=False)
        self._clock = clock
        self._lock = threading.Lock()
        self._episode_index = 0
        self.recorder: Optional[EpisodeRecorder] = None
        self.episode_state = "NONE"  # NONE | DEFINED | RECORDING | STOPPED_PENDING_OUTCOME
        self._pending_metadata: Optional[EpisodeMetadata] = None
        self.completed_episode_ids: list[str] = []
        self._log(f"session {self.session_id} created (raw format {RAW_FORMAT_VERSION})")
        self._write_session_yaml()

    # --- logging / session file --------------------------------------------

    def _log(self, message: str) -> None:
        stamp = datetime.now().isoformat(timespec="seconds")
        with (self.session_dir / COLLECTION_LOG_FILENAME).open("a", encoding="utf-8") as f:
            f.write(f"{stamp} {message}\n")

    def _declarations(self) -> list[SourceDeclaration]:
        # topic/message_type are duck-typed via getattr: only ROS2 sources set them
        # (src/vla/teleop/ros2_sources.py); every other source leaves them None,
        # which is the honest answer for "what ROS topic backed this" when none did.
        s = self.sources
        decls = [SourceDeclaration("front_left", type(s.front_left).__name__, s.front_left.clock_source,
                                    topic=getattr(s.front_left, "topic", None),
                                    message_type=getattr(s.front_left, "message_type_name", None))]
        if s.front_right is not None:
            decls.append(SourceDeclaration("front_right", type(s.front_right).__name__, s.front_right.clock_source,
                                           topic=getattr(s.front_right, "topic", None),
                                           message_type=getattr(s.front_right, "message_type_name", None)))
        decls.append(SourceDeclaration("robot_telemetry", type(s.state).__name__, s.state.clock_source,
                                        self.config.telemetry_fields,
                                        topic=getattr(s.state, "topic", None),
                                        message_type=getattr(s.state, "message_type_name", None)))
        decls.append(SourceDeclaration("teleop_input", type(s.command).__name__, s.command.clock_source,
                                        self.config.command_fields,
                                        topic=getattr(s.command, "topic", None),
                                        message_type=getattr(s.command, "message_type_name", None)))
        decls.append(SourceDeclaration("motor_controller", type(s.motor).__name__, "unconfirmed", self.config.command_fields))
        decls.append(SourceDeclaration("event_clock", "host", "host_monotonic"))
        return decls

    def _write_session_yaml(self) -> None:
        payload = {
            "session_id": self.session_id,
            "operator": self.config.operator,
            "raw_format_version": RAW_FORMAT_VERSION,
            "sources": [d.__dict__ for d in self._declarations()],
            "estop_available": self.config.estop_available,
            "note": "Timestamps are stored exactly as each source reported them. See each declaration's clock_source.",
        }
        (self.session_dir / SESSION_FILENAME).write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    # --- episode lifecycle -------------------------------------------------

    def define_episode(self, *, instruction: str, object_category: str, environment_id: str,
                       object_instance_id: Optional[str] = None, notes: str = "") -> str:
        with self._lock:
            if self.episode_state in ("RECORDING", "STOPPED_PENDING_OUTCOME"):
                raise RuntimeError("finish the current episode before defining a new one")
            self._episode_index += 1
            episode_id = f"{self.session_id}_ep{self._episode_index:03d}"
            self._pending_metadata = EpisodeMetadata(
                episode_id=episode_id, session_id=self.session_id, instruction=instruction,
                object_category=object_category, environment_id=environment_id, operator=self.config.operator,
                object_instance_id=object_instance_id, notes=notes,
            )
            self.episode_state = "DEFINED"
            self._log(f"episode {episode_id} defined: '{instruction}' ({object_category})")
            return episode_id

    def start_recording(self) -> None:
        with self._lock:
            if self.episode_state != "DEFINED" or self._pending_metadata is None:
                raise RuntimeError("define an episode (N) before starting recording (S)")
            meta = self._pending_metadata
            # Discard whatever each source already has cached (e.g. a ROS2 topic sample
            # received before this moment) so it can never become this episode's first
            # recorded frame merely because it was sitting in a long-lived subscription's
            # cache -- see CameraSource.reset_for_new_episode and ros2_sources.py.
            self.sources.front_left.reset_for_new_episode()
            if self.sources.front_right is not None:
                self.sources.front_right.reset_for_new_episode()
            self.sources.state.reset_for_new_episode()
            self.sources.command.reset_for_new_episode()
            self.sources.motor.reset_for_new_episode()
            cameras = ("front_left",) + (("front_right",) if self.sources.front_right is not None else ())
            self.recorder = EpisodeRecorder(
                self.session_dir / "episodes" / meta.episode_id, meta,
                cameras=cameras,
                telemetry_fields=self.config.telemetry_fields,
                command_fields=self.config.command_fields,
                camera_queue_size=self.config.camera_queue_size,
                event_clock=self._clock,
            )
            self.episode_state = "RECORDING"
            self._log(f"episode {meta.episode_id} recording started")

    def pump(self) -> dict:
        """Polls every source once. Call repeatedly from the acquisition loop.
        Returns counts for the status display."""
        with self._lock:
            if self.episode_state != "RECORDING" or self.recorder is None:
                return {}
            rec = self.recorder
            state = self.sources.state.read()
            if state is not None:
                rec.write_telemetry(state)
            cmd = self.sources.command.read()
            if cmd is not None:
                rec.write_command(cmd)
            accepted = self.sources.motor.read_accepted()
            if accepted is not None:
                rec.write_command(accepted)
            frame = self.sources.front_left.read()
            if frame is not None:
                rec.offer_frame(frame)
            if self.sources.front_right is not None:
                right = self.sources.front_right.read()
                if right is not None:
                    rec.offer_frame(right)
            # "offered" = captured and queued; actual on-disk counts are only
            # final in camera_index.csv (status SAVED), since the writer is async.
            return {
                "episode_id": rec.metadata.episode_id,
                "offered_frames_front_left": rec.saved_frame_counts().get("front_left", 0),
                "offered_frames_front_right": rec.saved_frame_counts().get("front_right", 0),
                "dropped": rec.dropped_frame_counts(),
                "latest_state_ts": state.timestamp_s if state else None,
                "latest_command": dict(cmd.fields) if cmd else None,
            }

    def end_episode(self) -> None:
        with self._lock:
            if self.episode_state != "RECORDING" or self.recorder is None:
                raise RuntimeError("no recording in progress")
            self.recorder.mark_stopped()
            self.episode_state = "STOPPED_PENDING_OUTCOME"
            self._log(f"episode {self.recorder.metadata.episode_id} stopped; awaiting outcome")

    def annotate_outcome(self, outcome: EventType, detail: str = "") -> None:
        if outcome not in OUTCOME_EVENTS:
            raise ValueError(f"{outcome} is not an outcome")
        with self._lock:
            if self.episode_state == "RECORDING":
                self.recorder.mark_stopped()
            elif self.episode_state != "STOPPED_PENDING_OUTCOME":
                raise RuntimeError("no episode to annotate")
            episode_id = self.recorder.metadata.episode_id
            self.recorder.close(outcome=outcome, detail=detail)
            self.completed_episode_ids.append(episode_id)
            self.recorder = None
            self._pending_metadata = None
            self.episode_state = "NONE"
            self._log(f"episode {episode_id} closed with {outcome.value} {detail}".rstrip())

    def abort_episode(self, reason: str = "") -> None:
        """Keeps the partial raw data and labels it aborted. Nothing is deleted."""
        self.annotate_outcome(EventType.EPISODE_ABORT, reason or "operator abort")

    def quit(self) -> dict:
        with self._lock:
            if self.episode_state == "RECORDING" and self.recorder is not None:
                self.recorder.mark_stopped()
                self.recorder.close(outcome=None, detail="session quit while recording; outcome unlabeled")
                self._log(f"episode {self.recorder.metadata.episode_id} closed UNLABELED (quit while recording)")
                self.recorder = None
            elif self.episode_state == "STOPPED_PENDING_OUTCOME" and self.recorder is not None:
                self.recorder.close(outcome=None, detail="session quit before outcome; unlabeled")
                self.recorder = None
            self.episode_state = "NONE"
            self._log("session quit")
            self._write_session_yaml()
        summary = build_session_summary(self.session_dir)
        return summary


# --- summary and recovery (reads raw files only) ----------------------------


def build_session_summary(session_dir: Path) -> dict:
    session_dir = Path(session_dir)
    episodes_dir = session_dir / "episodes"
    episode_dirs = sorted(p for p in episodes_dir.iterdir() if p.is_dir()) if episodes_dir.is_dir() else []

    counts = {"SUCCESS": 0, "FAILURE": 0, "ABORT": 0, "UNLABELED": 0, "INCOMPLETE": 0}
    total_frames = 0
    dropped_frames = 0
    camera_ts: list[float] = []
    total_bytes = 0
    per_episode = []

    for ep in episode_dirs:
        recovery = scan_episode_recovery(ep)
        outcome = recovery.get("outcome")
        if recovery["status"] == "INCOMPLETE":
            counts["INCOMPLETE"] += 1
        elif outcome == EventType.EPISODE_SUCCESS.value:
            counts["SUCCESS"] += 1
        elif outcome == EventType.EPISODE_FAILURE.value:
            counts["FAILURE"] += 1
        elif outcome == EventType.EPISODE_ABORT.value:
            counts["ABORT"] += 1
        else:
            counts["UNLABELED"] += 1

        index_path = ep / CAMERA_INDEX_FILENAME
        saved_here = 0
        if index_path.is_file():
            with index_path.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row["status"] == "SAVED":
                        saved_here += 1
                        if row["camera_name"] == "front_left":
                            camera_ts.append(float(row["timestamp_s"]))
        events_path = ep / EVENTS_FILENAME
        if events_path.is_file():
            with events_path.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row["event_type"] == EventType.DROPPED_FRAME.value:
                        dropped_frames += 1
        total_frames += saved_here
        total_bytes += sum(p.stat().st_size for p in ep.rglob("*") if p.is_file())
        per_episode.append({"episode_dir": ep.name, "status": recovery["status"], "outcome": outcome, "saved_frames": saved_here})

    camera_ts.sort()
    gaps = [b - a for a, b in zip(camera_ts, camera_ts[1:])]
    mean_hz = (1.0 / statistics.mean(gaps)) if gaps and statistics.mean(gaps) > 0 else None
    median_hz = (1.0 / statistics.median(gaps)) if gaps and statistics.median(gaps) > 0 else None

    summary = {
        "session_id": session_dir.name,
        "raw_format_version": RAW_FORMAT_VERSION,
        "total_episodes": len(episode_dirs),
        "successful_episodes": counts["SUCCESS"],
        "failed_episodes": counts["FAILURE"],
        "aborted_episodes": counts["ABORT"],
        "unlabeled_episodes": counts["UNLABELED"],
        "incomplete_episodes": counts["INCOMPLETE"],
        "total_camera_frames_saved": total_frames,
        "dropped_frame_events": dropped_frames,
        "promoted_usable_frames": None,
        "unmatched_state_records": None,
        "unmatched_command_records": None,
        "mean_camera_hz": mean_hz,
        "median_camera_hz": median_hz,
        "largest_timing_gap_s": max(gaps) if gaps else None,
        "total_disk_usage_bytes": total_bytes,
        "episodes": per_episode,
        "notes": ("promoted_usable_frames and unmatched_* are filled in by scripts/promote_teleop_dataset.py "
                  "after alignment; they are null here because raw collection does not align data."),
    }
    return summary


def write_session_summary(session_dir: Path) -> dict:
    summary = build_session_summary(session_dir)
    (Path(session_dir) / "session_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [f"# Session summary: {summary['session_id']}", ""]
    for key in ("total_episodes", "successful_episodes", "failed_episodes", "aborted_episodes", "unlabeled_episodes",
                "incomplete_episodes", "total_camera_frames_saved", "dropped_frame_events", "mean_camera_hz",
                "median_camera_hz", "largest_timing_gap_s", "total_disk_usage_bytes"):
        lines.append(f"- {key}: {summary[key]}")
    lines.append("- promoted_usable_frames / unmatched_*: null until promotion (alignment not run during collection)")
    (Path(session_dir) / "session_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def recover_session(session_dir: Path) -> list[dict]:
    """Read-only: classifies every episode in a session after a crash."""
    episodes_dir = Path(session_dir) / "episodes"
    if not episodes_dir.is_dir():
        return []
    return [scan_episode_recovery(p) for p in sorted(episodes_dir.iterdir()) if p.is_dir()]
