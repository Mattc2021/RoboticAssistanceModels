"""Terminal key handling, config validation, preflight gating, and session
summaries. Everything here runs with replay/mock sources and scripted input."""
import json
from pathlib import Path

import pytest
import yaml

from vla.teleop.config import TeleopConfigError, load_teleop_config
from vla.teleop.schemas import EventType
from vla.teleop.session import CollectionConfig, CollectionSession, SourceSet, run_preflight, write_session_summary
from vla.teleop.sources import (
    MockMotorSink,
    ReplayCameraSource,
    ReplayCommandSource,
    ReplayStateSource,
    UnconfiguredCameraSource,
    UnconfiguredMotorSink,
    UnconfiguredRobotStateSource,
    UnconfiguredTeleopCommandSource,
)
from vla.teleop.terminal import TerminalController, status_line

FIELDS = ("linear_velocity_mps", "angular_velocity_radps")


def _replay_sources():
    return SourceSet(
        front_left=ReplayCameraSource("front_left", []),
        state=ReplayStateSource("robot_telemetry", []),
        command=ReplayCommandSource("teleop_input", []),
        motor=MockMotorSink(),
    )


def _session(tmp_path):
    cfg = CollectionConfig(raw_root=tmp_path, operator="tester", telemetry_fields=FIELDS, command_fields=FIELDS,
                           min_free_disk_gb=0.0)
    return CollectionSession(cfg, _replay_sources(), session_id="s_term")


def _controller(session, answers=()):
    scripted = iter(answers)
    return TerminalController(session, ask=lambda prompt: next(scripted))


NEW_EPISODE_ANSWERS = ("find the red backpack", "backpack", "", "lab_a", "")


# --- terminal -------------------------------------------------------------------


def test_n_prompts_and_defines_episode(tmp_path):
    session = _session(tmp_path)
    result = _controller(session, NEW_EPISODE_ANSWERS).handle("N")
    assert "defined" in result.message
    assert session.episode_state == "DEFINED"


def test_full_success_flow_through_keys(tmp_path):
    session = _session(tmp_path)
    ctl = _controller(session, NEW_EPISODE_ANSWERS)
    ctl.handle("N")
    ctl.handle("S")
    ctl.handle("E")
    assert session.episode_state == "STOPPED_PENDING_OUTCOME"
    ctl.handle("K")
    assert session.episode_state == "NONE"


def test_failure_requires_reason_and_keeps_episode_open_without_it(tmp_path):
    session = _session(tmp_path)
    ctl = _controller(session, NEW_EPISODE_ANSWERS + ("",))
    ctl.handle("N")
    ctl.handle("S")
    ctl.handle("E")
    result = ctl.handle("F")
    assert "reason is required" in result.message
    assert session.episode_state == "STOPPED_PENDING_OUTCOME"


def test_failure_with_reason_closes_episode(tmp_path):
    session = _session(tmp_path)
    ctl = _controller(session, NEW_EPISODE_ANSWERS + ("hit the chair",))
    ctl.handle("N")
    ctl.handle("S")
    ctl.handle("E")
    ctl.handle("F")
    assert session.episode_state == "NONE"


def test_abort_keeps_partial_data_and_labels_it(tmp_path):
    session = _session(tmp_path)
    ctl = _controller(session, NEW_EPISODE_ANSWERS + ("",))
    ctl.handle("N")
    ctl.handle("S")
    ctl.handle("A")
    assert session.episode_state == "NONE"
    ep_dirs = list((session.session_dir / "episodes").iterdir())
    assert len(ep_dirs) == 1  # nothing deleted
    events = (ep_dirs[0] / "events.csv").read_text(encoding="utf-8")
    assert EventType.EPISODE_ABORT.value in events


def test_x_is_disabled_and_changes_nothing(tmp_path):
    session = _session(tmp_path)
    ctl = _controller(session, NEW_EPISODE_ANSWERS)
    ctl.handle("N")
    ctl.handle("S")
    result = ctl.handle("X")
    assert "not available" in result.message
    assert session.episode_state == "RECORDING"


def test_quit_closes_open_episode_as_unlabeled_and_stops_loop(tmp_path):
    session = _session(tmp_path)
    ctl = _controller(session, NEW_EPISODE_ANSWERS)
    ctl.handle("N")
    ctl.handle("S")
    result = ctl.handle("Q")
    assert result.keep_running is False
    assert session.episode_state == "NONE"
    ep_dir = next((session.session_dir / "episodes").iterdir())
    assert "EPISODE_SUCCESS" not in (ep_dir / "events.csv").read_text(encoding="utf-8")


def test_start_without_episode_is_refused_not_crashed(tmp_path):
    session = _session(tmp_path)
    result = _controller(session).handle("S")
    assert "not allowed" in result.message


def test_new_episode_refused_while_recording(tmp_path):
    session = _session(tmp_path)
    ctl = _controller(session, NEW_EPISODE_ANSWERS)
    ctl.handle("N")
    ctl.handle("S")
    assert "finish the current episode" in ctl.handle("N").message


def test_unknown_key_is_reported(tmp_path):
    result = _controller(_session(tmp_path)).handle("z")
    assert "unknown key" in result.message


def test_status_line_reports_offered_and_dropped(tmp_path):
    session = _session(tmp_path)
    line = status_line(session, {"episode_id": "e1", "offered_frames_front_left": 7,
                                 "offered_frames_front_right": 0, "dropped": {"front_left": 2},
                                 "latest_command": None, "latest_state_ts": None})
    assert "L=7" in line and "dropped=2" in line and "none yet" in line


# --- config -------------------------------------------------------------------


def _write_config(tmp_path, mutate=None):
    raw = yaml.safe_load(Path("configs/teleop_collection.yaml").read_text(encoding="utf-8"))
    raw["session"]["raw_root"] = str(tmp_path / "raw")
    if mutate:
        mutate(raw)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_default_config_loads_with_explicit_open_question_errors(tmp_path):
    loaded = load_teleop_config(_write_config(tmp_path))
    joined = " ".join(loaded.config_errors)
    assert "operator" in joined
    assert "telemetry_fields" in joined
    assert "command_fields" not in joined  # wheel-velocity command fields are declared in the config
    assert loaded.wheel_velocity_bounds is None  # null in the default config -- not invented


def test_estop_available_true_is_rejected(tmp_path):
    path = _write_config(tmp_path, lambda raw: raw.update(estop={"available": True}))
    with pytest.raises(TeleopConfigError, match="ESTOP"):
        load_teleop_config(path)


def test_unknown_camera_type_is_rejected(tmp_path):
    path = _write_config(tmp_path, lambda raw: raw["sources"]["front_left"].update(type="imx219_csi"))
    with pytest.raises(TeleopConfigError, match="not one of"):
        load_teleop_config(path)


def test_telemetry_source_cannot_claim_a_real_transport(tmp_path):
    path = _write_config(tmp_path, lambda raw: raw["sources"]["robot_telemetry"].update(type="serial"))
    with pytest.raises(TeleopConfigError, match="only 'unconfigured'"):
        load_teleop_config(path)


def test_missing_source_block_is_rejected(tmp_path):
    path = _write_config(tmp_path, lambda raw: raw["sources"].pop("motor_controller"))
    with pytest.raises(TeleopConfigError, match="motor_controller"):
        load_teleop_config(path)


def test_missing_config_file_is_rejected(tmp_path):
    with pytest.raises(TeleopConfigError, match="not found"):
        load_teleop_config(tmp_path / "nope.yaml")


def test_mock_motor_declared_in_config_is_mock_sink(tmp_path):
    def mutate(raw):
        raw["sources"]["motor_controller"]["type"] = "mock"
        raw["session"]["operator"] = "tester"
        raw["telemetry_fields"] = ["linear_velocity_mps"]
        raw["command_fields"] = ["linear_velocity_mps"]
    loaded = load_teleop_config(_write_config(tmp_path, mutate))
    assert isinstance(loaded.sources.motor, MockMotorSink)
    assert loaded.config_errors == []


# --- preflight -----------------------------------------------------------------


def _unconfigured_sources():
    return SourceSet(
        front_left=UnconfiguredCameraSource("front_left"),
        state=UnconfiguredRobotStateSource("robot_telemetry"),
        command=UnconfiguredTeleopCommandSource("teleop_input"),
        motor=UnconfiguredMotorSink("motor_controller"),
    )


def _collection(tmp_path, **kw):
    values = dict(raw_root=tmp_path, operator="tester", telemetry_fields=FIELDS, command_fields=FIELDS, min_free_disk_gb=0.0)
    values.update(kw)
    return CollectionConfig(**values)


def test_unconfigured_sources_block_preflight(tmp_path):
    report = run_preflight(_collection(tmp_path), _unconfigured_sources())
    assert report.ready is False
    rendered = report.render()
    assert "SEEING-EYE ROVER DATA COLLECTION" in rendered
    assert "FAIL" in rendered


def test_config_errors_block_preflight_even_when_sources_pass(tmp_path):
    sources = SourceSet(front_left=ReplayCameraSource("front_left", []), state=ReplayStateSource("robot_telemetry", []),
                        command=ReplayCommandSource("teleop_input", []), motor=MockMotorSink())
    report = run_preflight(_collection(tmp_path), sources, config_errors=("session.operator is empty",))
    assert report.ready is False


def test_optional_unconfigured_front_right_does_not_block(tmp_path):
    sources = SourceSet(front_left=ReplayCameraSource("front_left", []), state=ReplayStateSource("robot_telemetry", []),
                        command=ReplayCommandSource("teleop_input", []), motor=MockMotorSink(),
                        front_right=UnconfiguredCameraSource("front_right", optional=True))
    assert run_preflight(_collection(tmp_path), sources).ready is True


def test_required_unconfigured_front_right_blocks(tmp_path):
    sources = SourceSet(front_left=ReplayCameraSource("front_left", []), state=ReplayStateSource("robot_telemetry", []),
                        command=ReplayCommandSource("teleop_input", []), motor=MockMotorSink(),
                        front_right=UnconfiguredCameraSource("front_right", optional=False))
    assert run_preflight(_collection(tmp_path), sources).ready is False


def test_session_summary_written_as_json_and_markdown(tmp_path):
    session = _session(tmp_path)
    session.define_episode(instruction="go", object_category="cup", environment_id="lab")
    session.start_recording()
    session.end_episode()
    session.annotate_outcome(EventType.EPISODE_SUCCESS)
    summary = write_session_summary(session.session_dir)
    on_disk = json.loads((session.session_dir / "session_summary.json").read_text(encoding="utf-8"))
    assert on_disk["successful_episodes"] == 1 == summary["successful_episodes"]
    assert (session.session_dir / "session_summary.md").is_file()
    assert on_disk["promoted_usable_frames"] is None  # alignment is not run during collection
