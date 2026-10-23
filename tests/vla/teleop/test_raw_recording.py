"""Raw recording layer: session/episode lifecycle, immutability, bounded
queues, dropped-frame logging, and abrupt-shutdown recovery. No hardware."""
import csv
import time
from pathlib import Path

import numpy as np
import pytest

from vla.teleop.recorder import (
    BoundedDropOldestQueue,
    EpisodeRecorder,
    scan_episode_recovery,
)
from vla.teleop.schemas import CAMERA_DIR_NAMES, EpisodeMetadata, EventType, RAW_FORMAT_VERSION
from vla.teleop.session import CollectionConfig, CollectionSession, SourceSet, build_session_summary, recover_session
from vla.teleop.sources import (
    CameraFrame,
    CommandSample,
    MockMotorSink,
    ReplayCameraSource,
    ReplayCommandSource,
    ReplayStateSource,
    StateSample,
    UnconfiguredCameraSource,
    UnconfiguredMotorSink,
    UnconfiguredRobotStateSource,
    UnconfiguredTeleopCommandSource,
)

TELEMETRY = ("linear_velocity_mps", "angular_velocity_radps")
COMMANDS = ("linear_velocity_mps", "angular_velocity_radps")


def _meta(episode_id="ep1", session_id="s1"):
    return EpisodeMetadata(episode_id=episode_id, session_id=session_id, instruction="find the red backpack",
                           object_category="backpack", environment_id="lab_a", operator="tester")


def _frame(i, camera="front_left", t=None):
    return CameraFrame(camera_name=camera, timestamp_s=(t if t is not None else i * 0.1), device_id="cam0",
                       image=np.full((12, 16, 3), i % 255, dtype=np.uint8))


def _sources(frames=(), states=(), commands=()):
    return SourceSet(
        front_left=ReplayCameraSource("front_left", list(frames)),
        state=ReplayStateSource("robot_telemetry", list(states)),
        command=ReplayCommandSource("teleop_input", list(commands)),
        motor=MockMotorSink(),
    )


def _config(root: Path, **overrides) -> CollectionConfig:
    values = dict(raw_root=root, operator="tester", telemetry_fields=TELEMETRY, command_fields=COMMANDS,
                  camera_queue_size=8, min_free_disk_gb=0.0)
    values.update(overrides)
    return CollectionConfig(**values)


def _read_rows(path: Path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --- bounded queue -----------------------------------------------------------


def test_bounded_queue_evicts_oldest_and_counts_drops():
    q = BoundedDropOldestQueue(maxsize=2)
    assert q.put("a") is None
    assert q.put("b") is None
    evicted = q.put("c")
    assert evicted == "a"  # stale data goes first
    assert q.dropped_count == 1
    assert q.pop() == "b"
    assert q.pop() == "c"


def test_bounded_queue_rejects_nonpositive_size():
    with pytest.raises(ValueError):
        BoundedDropOldestQueue(maxsize=0)


# --- session + episode lifecycle --------------------------------------------


def test_session_creates_session_yaml_and_collection_log(tmp_path):
    session = CollectionSession(_config(tmp_path), _sources(), session_id="s_test")
    assert (session.session_dir / "session.yaml").is_file()
    log = (session.session_dir / "collection_log.txt").read_text(encoding="utf-8")
    assert RAW_FORMAT_VERSION in log


def test_episode_define_start_end_success(tmp_path):
    frames = [_frame(i) for i in range(5)]
    states = [StateSample(i * 0.05, {"linear_velocity_mps": 0.1, "angular_velocity_radps": 0.0}) for i in range(5)]
    commands = [CommandSample(i * 0.05, {"linear_velocity_mps": 0.2, "angular_velocity_radps": 0.0}, "operator_requested") for i in range(5)]
    session = CollectionSession(_config(tmp_path), _sources(frames, states, commands), session_id="s1")
    eid = session.define_episode(instruction="find the red backpack", object_category="backpack", environment_id="lab_a")
    session.start_recording()
    for _ in range(40):
        session.pump()
        time.sleep(0.001)
    session.end_episode()
    session.annotate_outcome(EventType.EPISODE_SUCCESS, "reached")

    ep_dir = session.session_dir / "episodes" / eid
    assert (ep_dir / "metadata.yaml").is_file()
    events = [r["event_type"] for r in _read_rows(ep_dir / "events.csv")]
    assert events[0] == "EPISODE_START"
    assert "EPISODE_STOP" in events
    assert events.count("EPISODE_STOP") == 1  # stop logged exactly once
    assert events[-1] == "EPISODE_SUCCESS"


def test_start_recording_resets_every_source_against_stale_pre_episode_samples(tmp_path):
    """Phase 3 (stale preflight sample protection): starting a new episode
    must call reset_for_new_episode() on every source slot before any
    read() of that episode happens, so a sample a long-lived subscription
    received before this moment (e.g. a cached ROS2 topic value) can never
    become the new episode's first recorded frame."""
    reset_calls: list[str] = []

    class _SpyCamera(ReplayCameraSource):
        def reset_for_new_episode(self) -> None:
            reset_calls.append(self.name)
            super().reset_for_new_episode()

    class _SpyState(ReplayStateSource):
        def reset_for_new_episode(self) -> None:
            reset_calls.append(self.name)
            super().reset_for_new_episode()

    class _SpyCommand(ReplayCommandSource):
        def reset_for_new_episode(self) -> None:
            reset_calls.append(self.name)
            super().reset_for_new_episode()

    class _SpyMotor(MockMotorSink):
        def reset_for_new_episode(self) -> None:
            reset_calls.append(self.name)
            super().reset_for_new_episode()

    sources = SourceSet(
        front_left=_SpyCamera("front_left", []),
        state=_SpyState("robot_telemetry", []),
        command=_SpyCommand("teleop_input", []),
        motor=_SpyMotor(),
        front_right=_SpyCamera("front_right", [], optional=True),
    )
    session = CollectionSession(_config(tmp_path), sources, session_id="s_reset")
    session.define_episode(instruction="go", object_category="cup", environment_id="lab")
    session.start_recording()

    assert set(reset_calls) == {"front_left", "front_right", "robot_telemetry", "teleop_input", sources.motor.name}


@pytest.mark.parametrize("outcome,expected", [
    (EventType.EPISODE_SUCCESS, "EPISODE_SUCCESS"),
    (EventType.EPISODE_FAILURE, "EPISODE_FAILURE"),
    (EventType.EPISODE_ABORT, "EPISODE_ABORT"),
])
def test_outcome_annotations_recorded(tmp_path, outcome, expected):
    session = CollectionSession(_config(tmp_path), _sources(), session_id="s1")
    eid = session.define_episode(instruction="go", object_category="cup", environment_id="lab")
    session.start_recording()
    session.end_episode()
    session.annotate_outcome(outcome, "reason")
    events = [r["event_type"] for r in _read_rows(session.session_dir / "episodes" / eid / "events.csv")]
    assert expected in events


def test_cannot_start_recording_without_defining_episode(tmp_path):
    session = CollectionSession(_config(tmp_path), _sources(), session_id="s1")
    with pytest.raises(RuntimeError):
        session.start_recording()


def test_cannot_define_second_episode_while_recording(tmp_path):
    session = CollectionSession(_config(tmp_path), _sources(), session_id="s1")
    session.define_episode(instruction="a", object_category="cup", environment_id="lab")
    session.start_recording()
    with pytest.raises(RuntimeError):
        session.define_episode(instruction="b", object_category="cup", environment_id="lab")


def test_duplicate_episode_directory_is_refused(tmp_path):
    meta = _meta("dup")
    EpisodeRecorder(tmp_path / "ep", meta, cameras=("front_left",), telemetry_fields=TELEMETRY, command_fields=COMMANDS).close()
    with pytest.raises(FileExistsError):
        EpisodeRecorder(tmp_path / "ep", meta, cameras=("front_left",), telemetry_fields=TELEMETRY, command_fields=COMMANDS)


def test_episode_ids_are_unique_within_a_session(tmp_path):
    session = CollectionSession(_config(tmp_path), _sources(), session_id="s1")
    ids = []
    for _ in range(3):
        ids.append(session.define_episode(instruction="x", object_category="cup", environment_id="lab"))
        session.start_recording()
        session.end_episode()
        session.annotate_outcome(EventType.EPISODE_SUCCESS)
    assert len(set(ids)) == 3


# --- immutability -----------------------------------------------------------


def test_closed_episode_rejects_further_writes(tmp_path):
    rec = EpisodeRecorder(tmp_path / "ep", _meta(), cameras=("front_left",), telemetry_fields=TELEMETRY, command_fields=COMMANDS)
    rec.close()
    with pytest.raises(RuntimeError):
        rec.write_telemetry(StateSample(1.0, {"linear_velocity_mps": 0.0, "angular_velocity_radps": 0.0}))
    with pytest.raises(RuntimeError):
        rec.offer_frame(_frame(0))


def test_saved_frame_is_never_overwritten(tmp_path):
    rec = EpisodeRecorder(tmp_path / "ep", _meta(), cameras=("front_left",), telemetry_fields=TELEMETRY, command_fields=COMMANDS)
    rec.offer_frame(_frame(0))
    rec.mark_stopped()  # drains the writer
    original = (tmp_path / "ep" / "front_left" / "frame_000000.jpg").read_bytes()
    # A second writer for the same episode is refused outright, so the saved image is untouched.
    with pytest.raises(FileExistsError):
        EpisodeRecorder(tmp_path / "ep", _meta(), cameras=("front_left",), telemetry_fields=TELEMETRY, command_fields=COMMANDS)
    assert (tmp_path / "ep" / "front_left" / "frame_000000.jpg").read_bytes() == original
    rec.close()


def test_undeclared_telemetry_field_is_rejected_not_dropped(tmp_path):
    rec = EpisodeRecorder(tmp_path / "ep", _meta(), cameras=("front_left",), telemetry_fields=TELEMETRY, command_fields=COMMANDS)
    with pytest.raises(ValueError, match="not declared"):
        rec.write_telemetry(StateSample(1.0, {"linear_velocity_mps": 0.0, "wheel_rpm": 9.0}))
    rec.close()


def test_missing_declared_field_is_recorded_as_empty_cell_not_fabricated(tmp_path):
    rec = EpisodeRecorder(tmp_path / "ep", _meta(), cameras=("front_left",), telemetry_fields=TELEMETRY, command_fields=COMMANDS)
    rec.write_telemetry(StateSample(1.0, {"linear_velocity_mps": 0.25}))
    rec.close()
    row = _read_rows(tmp_path / "ep" / "telemetry.csv")[0]
    assert row["linear_velocity_mps"] == "0.25"
    assert row["angular_velocity_radps"] == ""


def test_raw_timestamps_preserved_exactly(tmp_path):
    rec = EpisodeRecorder(tmp_path / "ep", _meta(), cameras=("front_left",), telemetry_fields=TELEMETRY, command_fields=COMMANDS)
    rec.offer_frame(_frame(0, t=123.456789))
    rec.close()
    row = _read_rows(tmp_path / "ep" / "camera_index.csv")[0]
    assert float(row["timestamp_s"]) == 123.456789


# --- camera frames, dropped-frame logging, accounting ------------------------


def test_camera_frames_saved_with_index_and_device_id(tmp_path):
    rec = EpisodeRecorder(tmp_path / "ep", _meta(), cameras=("front_left",), telemetry_fields=TELEMETRY, command_fields=COMMANDS,
                          camera_queue_size=50)
    for i in range(5):
        rec.offer_frame(_frame(i))
    rec.close()
    rows = _read_rows(tmp_path / "ep" / "camera_index.csv")
    saved = [r for r in rows if r["status"] == "SAVED"]
    assert len(saved) == 5
    assert saved[0]["device_id"] == "cam0"
    assert (tmp_path / "ep" / saved[0]["image_path"]).is_file()


def test_overflow_drops_oldest_frames_and_logs_each_drop(tmp_path):
    rec = EpisodeRecorder(tmp_path / "ep", _meta(), cameras=("front_left",), telemetry_fields=TELEMETRY, command_fields=COMMANDS,
                          camera_queue_size=2)
    offered = 30
    for i in range(offered):
        rec.offer_frame(_frame(i))
    dropped_by_queue = rec.dropped_frame_counts()["front_left"]
    rec.close()

    rows = _read_rows(tmp_path / "ep" / "camera_index.csv")
    saved = [r for r in rows if r["status"] == "SAVED"]
    events = _read_rows(tmp_path / "ep" / "events.csv")
    drop_events = [e for e in events if e["event_type"] == "DROPPED_FRAME"]

    # Nothing silently disappears: every offered frame is either saved or a logged drop.
    assert len(saved) + dropped_by_queue == offered
    assert len(drop_events) == dropped_by_queue
    assert all("stale frame evicted" in e["detail"] for e in drop_events)


def test_session_summary_accounts_for_drops(tmp_path):
    frames = [_frame(i) for i in range(30)]
    cfg = _config(tmp_path, camera_queue_size=2)
    session = CollectionSession(cfg, _sources(frames=frames), session_id="s1")
    session.define_episode(instruction="go", object_category="cup", environment_id="lab")
    session.start_recording()
    for _ in range(40):
        session.pump()
    session.end_episode()
    session.annotate_outcome(EventType.EPISODE_SUCCESS)
    summary = build_session_summary(session.session_dir)
    assert summary["total_camera_frames_saved"] + summary["dropped_frame_events"] == 30
    assert summary["dropped_frame_events"] > 0


# --- abrupt shutdown recovery -------------------------------------------------


def test_abrupt_shutdown_leaves_recoverable_raw_data(tmp_path):
    rec = EpisodeRecorder(tmp_path / "ep", _meta(), cameras=("front_left",), telemetry_fields=TELEMETRY, command_fields=COMMANDS)
    rec.write_telemetry(StateSample(1.0, {"linear_velocity_mps": 0.1, "angular_velocity_radps": 0.0}))
    rec.write_command(CommandSample(1.0, {"linear_velocity_mps": 0.1, "angular_velocity_radps": 0.0}, "operator_requested"))
    rec.offer_frame(_frame(0))
    time.sleep(0.2)
    # Simulate a crash: never call close(), so no EPISODE_STOP is written.
    status = scan_episode_recovery(tmp_path / "ep")
    assert status["status"] == "INCOMPLETE"
    assert len(_read_rows(tmp_path / "ep" / "telemetry.csv")) == 1  # completed rows still readable
    assert (tmp_path / "ep" / "metadata.yaml").is_file()


def test_recover_session_classifies_complete_and_incomplete(tmp_path):
    session = CollectionSession(_config(tmp_path), _sources(), session_id="s1")
    session.define_episode(instruction="done", object_category="cup", environment_id="lab")
    session.start_recording()
    session.end_episode()
    session.annotate_outcome(EventType.EPISODE_SUCCESS)
    # a second episode left open, as if the laptop lost power
    session.define_episode(instruction="cut off", object_category="cup", environment_id="lab")
    session.start_recording()
    statuses = {s["status"] for s in recover_session(session.session_dir)}
    assert statuses == {"COMPLETE", "INCOMPLETE"}


# --- source boundaries --------------------------------------------------------


def test_unconfigured_sources_fail_preflight():
    assert UnconfiguredCameraSource("front_left").preflight().ok is False
    assert UnconfiguredRobotStateSource().preflight().ok is False
    assert UnconfiguredTeleopCommandSource().preflight().ok is False
    assert UnconfiguredMotorSink().preflight().ok is False


def test_unconfigured_optional_camera_is_optional():
    status = UnconfiguredCameraSource("front_right", optional=True).preflight()
    assert status.ok is False and status.optional is True


def test_unconfigured_motor_sink_refuses_to_send():
    with pytest.raises(RuntimeError):
        UnconfiguredMotorSink().send({"linear_velocity_mps": 0.0})


def test_mock_motor_sink_is_labelled_mock_and_echoes():
    sink = MockMotorSink()
    assert "MOCK" in sink.preflight().detail
    assert sink.read_accepted() is None
    sink.send({"linear_velocity_mps": 0.2, "angular_velocity_radps": 0.0})
    accepted = sink.read_accepted()
    assert accepted.kind == "controller_accepted"
    assert accepted.fields["linear_velocity_mps"] == 0.2


def test_replay_sources_exhaust_cleanly():
    src = ReplayCameraSource("front_left", [_frame(0)])
    assert src.read() is not None
    assert src.read() is None
    assert src.read() is None


def test_camera_dir_names_are_fixed():
    assert CAMERA_DIR_NAMES == ("front_left", "front_right")
