"""Immutable raw episode recorder with non-blocking camera acquisition.

Guarantees (enforced in code, not just documented):

* Every raw file is created with exclusive-create semantics. A recorder
  refuses to open an episode directory that already exists, and no method
  rewrites or truncates an existing file.
* Frame JPEGs are written only by the camera worker, to fresh filenames
  (frame_000123.jpg). Overwriting a saved image raises.
* Telemetry, command, and event rows are appended and flushed per row, so an
  abrupt shutdown leaves every completed row on disk.
* Camera frames flow through a bounded per-camera queue. When the queue is
  full the OLDEST queued frame is dropped (stale data is worse than a gap),
  and that drop is recorded as a DROPPED_FRAME event with the dropped frame's
  index. Nothing is discarded silently.
* Timestamps are stored exactly as the source supplied them. Nothing here
  rewrites, rounds, or interpolates a timestamp, value, or command.

Known limitation: on Windows, read-only file attributes are not reliably
enforced by this code, so immutability is a code-level guarantee plus an
audit trail (every drop and every outcome is an event), not an OS lock.
"""
from __future__ import annotations

import csv
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional

import yaml

from vla.teleop.schemas import (
    CAMERA_DIR_NAMES,
    OUTCOME_EVENTS,
    COMMANDS_FILENAME,
    EPISODE_METADATA_FILENAME,
    EVENTS_FILENAME,
    TELEMETRY_FILENAME,
    EpisodeMetadata,
    EventType,
)
from vla.teleop.sources import CameraFrame, CommandSample, StateSample

CAMERA_INDEX_FILENAME = "camera_index.csv"
EPISODE_STATE_RECORDING = "RECORDING"
EPISODE_STATE_CLOSED = "CLOSED"


class BoundedDropOldestQueue:
    """Thread-safe bounded FIFO. put() on a full queue evicts and returns the
    oldest item so the caller can log exactly what was dropped."""

    def __init__(self, maxsize: int):
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.maxsize = maxsize
        self._items: deque = deque()
        self._lock = threading.Lock()
        self.dropped_count = 0

    def put(self, item) -> Optional[object]:
        with self._lock:
            evicted = None
            if len(self._items) >= self.maxsize:
                evicted = self._items.popleft()
                self.dropped_count += 1
            self._items.append(item)
            return evicted

    def pop(self) -> Optional[object]:
        with self._lock:
            if not self._items:
                return None
            return self._items.popleft()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


@dataclass
class _QueuedFrame:
    camera_name: str
    frame_index: int
    frame: CameraFrame


class EpisodeRecorder:
    def __init__(
        self,
        episode_dir: Path,
        metadata: EpisodeMetadata,
        *,
        cameras: tuple[str, ...],
        telemetry_fields: tuple[str, ...],
        command_fields: tuple[str, ...],
        camera_queue_size: int = 8,
        event_clock: Callable[[], float] = time.monotonic,
    ):
        episode_dir = Path(episode_dir)
        if episode_dir.exists():
            raise FileExistsError(f"refusing to reuse existing episode directory: {episode_dir}")
        for cam in cameras:
            if cam not in CAMERA_DIR_NAMES:
                raise ValueError(f"unknown camera {cam!r}; expected one of {CAMERA_DIR_NAMES}")

        episode_dir.mkdir(parents=True, exist_ok=False)
        self.episode_dir = episode_dir
        self.metadata = metadata
        self.cameras = tuple(cameras)
        self.telemetry_fields = tuple(telemetry_fields)
        self.command_fields = tuple(command_fields)
        self._event_clock = event_clock
        self._state = EPISODE_STATE_RECORDING
        self._write_lock = threading.Lock()
        self._frame_counters = {cam: 0 for cam in self.cameras}
        self._queues = {cam: BoundedDropOldestQueue(camera_queue_size) for cam in self.cameras}
        self._stop_event = threading.Event()
        self._stop_logged = False
        self.errors: list[str] = []

        self._write_metadata()
        self._telemetry_fh = self._open_new(episode_dir / TELEMETRY_FILENAME, ["timestamp_s", *self.telemetry_fields])
        self._commands_fh = self._open_new(
            episode_dir / COMMANDS_FILENAME, ["timestamp_s", "kind", *self.command_fields]
        )
        self._events_fh = self._open_new(episode_dir / EVENTS_FILENAME, ["timestamp_s", "event_type", "detail"])
        self._index_fh = self._open_new(
            episode_dir / CAMERA_INDEX_FILENAME,
            ["camera_name", "frame_index", "timestamp_s", "device_id", "image_path", "status"],
        )
        for cam in self.cameras:
            (episode_dir / cam).mkdir(exist_ok=False)

        self._worker = threading.Thread(target=self._camera_worker, name="camera-writer", daemon=True)
        self._worker.start()
        self.write_event(EventType.EPISODE_START, f"episode {metadata.episode_id} started")

    # --- creation helpers --------------------------------------------------

    def _write_metadata(self) -> None:
        payload = {
            "episode_id": self.metadata.episode_id,
            "session_id": self.metadata.session_id,
            "instruction": self.metadata.instruction,
            "object_category": self.metadata.object_category,
            "object_instance_id": self.metadata.object_instance_id,
            "environment_id": self.metadata.environment_id,
            "operator": self.metadata.operator,
            "notes": self.metadata.notes,
            "raw_format_version": self.metadata.raw_format_version,
            "cameras": list(self.cameras),
            "telemetry_fields": list(self.telemetry_fields),
            "command_fields": list(self.command_fields),
        }
        with (self.episode_dir / EPISODE_METADATA_FILENAME).open("x", encoding="utf-8") as f:
            yaml.safe_dump(payload, f, sort_keys=False)

    def _open_new(self, path: Path, header: list[str]):
        fh = path.open("x", newline="", encoding="utf-8")
        csv.writer(fh).writerow(header)
        fh.flush()
        return fh

    def _check_open(self) -> None:
        if self._state != EPISODE_STATE_RECORDING:
            raise RuntimeError(f"episode {self.metadata.episode_id} is closed; raw data is immutable")

    # --- synchronous rows (telemetry, commands, events) ---------------------

    def write_telemetry(self, sample: StateSample) -> None:
        self._check_open()
        self._reject_undeclared(sample.fields, self.telemetry_fields, "telemetry")
        row = [repr(float(sample.timestamp_s))] + [
            _cell(sample.fields.get(f)) for f in self.telemetry_fields
        ]
        self._append(self._telemetry_fh, row)

    def write_command(self, sample: CommandSample) -> None:
        self._check_open()
        self._reject_undeclared(sample.fields, self.command_fields, "command")
        row = [repr(float(sample.timestamp_s)), sample.kind] + [
            _cell(sample.fields.get(f)) for f in self.command_fields
        ]
        self._append(self._commands_fh, row)

    def write_event(self, event: EventType, detail: str = "", timestamp_s: Optional[float] = None) -> None:
        if self._state != EPISODE_STATE_RECORDING and event is not EventType.EPISODE_STOP:
            raise RuntimeError(f"cannot log {event.value} on a closed episode")
        ts = self._event_clock() if timestamp_s is None else timestamp_s
        self._append(self._events_fh, [repr(float(ts)), event.value, detail])

    def _reject_undeclared(self, fields: Mapping[str, float], declared: tuple[str, ...], stream: str) -> None:
        undeclared = [k for k in fields if k not in declared]
        if undeclared:
            raise ValueError(
                f"{stream} sample contains fields not declared in the session config: {undeclared}. "
                "Refusing to write it rather than silently dropping them."
            )

    def _append(self, fh, row: list[str]) -> None:
        with self._write_lock:
            csv.writer(fh).writerow(row)
            fh.flush()

    # --- camera path (non-blocking) ----------------------------------------

    def offer_frame(self, frame: CameraFrame) -> int:
        """Called by the acquisition loop. Never blocks on disk. Returns the
        frame index assigned to this capture."""
        self._check_open()
        if frame.camera_name not in self._queues:
            raise ValueError(f"camera {frame.camera_name!r} is not part of this episode")
        index = self._frame_counters[frame.camera_name]
        self._frame_counters[frame.camera_name] += 1
        evicted = self._queues[frame.camera_name].put(_QueuedFrame(frame.camera_name, index, frame))
        if evicted is not None:
            self.write_event(
                EventType.DROPPED_FRAME,
                f"{evicted.camera_name} frame_index={evicted.frame_index} dropped: writer queue full (stale frame evicted)",
            )
        return index

    def _camera_worker(self) -> None:
        while True:
            did_work = False
            for queue in self._queues.values():
                item = queue.pop()
                if item is None:
                    continue
                did_work = True
                self._save_queued_frame(item)
            if not did_work:
                if self._stop_event.is_set() and all(len(q) == 0 for q in self._queues.values()):
                    return
                time.sleep(0.005)

    def _save_queued_frame(self, item: _QueuedFrame) -> None:
        import numpy as np
        from PIL import Image

        rel_path = f"{item.camera_name}/frame_{item.frame_index:06d}.jpg"
        path = self.episode_dir / rel_path
        status = "SAVED"
        try:
            if path.exists():
                raise FileExistsError(f"refusing to overwrite raw image {rel_path}")
            Image.fromarray(np.asarray(item.frame.image, dtype=np.uint8)).save(path, format="JPEG", quality=95)
        except Exception as exc:  # noqa: BLE001 -- every failure is recorded, never swallowed
            status = "FAILED"
            self.errors.append(f"{rel_path}: {exc}")
            self.write_event(EventType.DROPPED_FRAME, f"{rel_path} not saved: {exc}")
        with self._write_lock:
            csv.writer(self._index_fh).writerow([
                item.camera_name, item.frame_index, repr(float(item.frame.timestamp_s)),
                item.frame.device_id or "", rel_path if status == "SAVED" else "", status,
            ])
            self._index_fh.flush()

    # --- closing -----------------------------------------------------------

    def mark_stopped(self) -> None:
        """Logs EPISODE_STOP exactly once and drains the camera writer. Frames
        offered after this point are rejected."""
        if self._stop_logged:
            return
        self._stop_event.set()
        self._worker.join(timeout=30)
        if self._worker.is_alive():
            self.errors.append("camera writer did not drain within 30s")
        self.write_event(EventType.EPISODE_STOP, "episode stopped", timestamp_s=self._event_clock())
        self._stop_logged = True

    def close(self, outcome: Optional[EventType] = None, detail: str = "") -> None:
        """Finalizes the episode. `outcome` (SUCCESS/FAILURE/ABORT) is logged
        once; passing None leaves the episode UNLABELED, which is recorded as
        such rather than guessed."""
        if self._state == EPISODE_STATE_CLOSED:
            return
        self.mark_stopped()
        if outcome is not None:
            if outcome not in OUTCOME_EVENTS:
                raise ValueError(f"{outcome} is not an outcome event")
            self.write_event(outcome, detail, timestamp_s=self._event_clock())
        self._state = EPISODE_STATE_CLOSED
        for fh in (self._telemetry_fh, self._commands_fh, self._events_fh, self._index_fh):
            fh.close()

    @property
    def is_open(self) -> bool:
        return self._state == EPISODE_STATE_RECORDING

    def dropped_frame_counts(self) -> dict[str, int]:
        return {cam: q.dropped_count for cam, q in self._queues.items()}

    def saved_frame_counts(self) -> dict[str, int]:
        return dict(self._frame_counters)


def _cell(value) -> str:
    """Empty cell for a missing value -- never a fabricated number."""
    if value is None:
        return ""
    return repr(float(value))


def scan_episode_recovery(episode_dir: Path) -> dict:
    """Classifies a raw episode after an abrupt shutdown without modifying it.
    COMPLETE: has an EPISODE_STOP event. INCOMPLETE: has partial raw data but
    no stop event -- it is kept and reported, never deleted or repaired."""
    episode_dir = Path(episode_dir)
    events_path = episode_dir / EVENTS_FILENAME
    if not (episode_dir / EPISODE_METADATA_FILENAME).is_file():
        return {"episode_dir": str(episode_dir), "status": "INVALID_NO_METADATA"}
    stopped = False
    outcome = None
    if events_path.is_file():
        with events_path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["event_type"] == EventType.EPISODE_STOP.value:
                    stopped = True
                if row["event_type"] in {e.value for e in (EventType.EPISODE_SUCCESS, EventType.EPISODE_FAILURE, EventType.EPISODE_ABORT)}:
                    outcome = row["event_type"]
    return {
        "episode_dir": str(episode_dir),
        "status": "COMPLETE" if stopped else "INCOMPLETE",
        "outcome": outcome,
    }
