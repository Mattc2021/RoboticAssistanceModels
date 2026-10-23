"""Timestamp alignment, the raw -> RoverEpisode converter, and promoted-episode
validation -- exercised here against schema 2.0 (historical/experimental:
vla.converters.teleop.wheel_velocity_action_mapping, a direct pass-through of
the raw command's left/right_wheel_velocity_mps fields). TeleopConverter now
defaults to schema 3.0 (the current physical rover contract); every
TeleopConverter construction below pins schema_version=ROVER_EPISODE_SCHEMA_VERSION
explicitly to keep exercising this historical path on purpose. See
test_physical_schema_conversion.py for schema 3.0 coverage."""
import csv
from pathlib import Path

import numpy as np
import pytest

from vla.converters.teleop import TeleopAlignmentConfig, TeleopConverter
from vla.schemas import ACTION_FIELDS, ROVER_EPISODE_SCHEMA_VERSION, STATE_FIELDS
from vla.teleop.recorder import EpisodeRecorder
from vla.teleop.schemas import EpisodeMetadata, RAW_FORMAT_VERSION
from vla.teleop.sources import CameraFrame, CommandSample, StateSample
from vla.teleop.synchronization import match_nearest
from vla.validation import validate_teleop_promoted_episode

# --- alignment ----------------------------------------------------------------


def test_match_nearest_matches_within_tolerance_one_to_one():
    result = match_nearest([0.0, 0.1, 0.2], [0.01, 0.11, 0.21], tolerance_s=0.05)
    assert [(m.primary_index, m.secondary_index) for m in result.matches] == [(0, 0), (1, 1), (2, 2)]
    assert result.unmatched_primary == []
    assert result.unmatched_secondary == []


def test_match_nearest_rejects_outside_tolerance_and_reports_it():
    result = match_nearest([0.0, 1.0], [0.01, 5.0], tolerance_s=0.05)
    assert [m.primary_index for m in result.matches] == [0]
    assert result.unmatched_primary == [1]
    assert result.unmatched_secondary == [1]


def test_match_nearest_never_reuses_a_secondary_sample():
    result = match_nearest([0.0, 0.01], [0.005], tolerance_s=0.05)
    assert len(result.matches) == 1
    assert result.unmatched_primary == [1]


def test_match_nearest_keeps_original_signed_delta_no_interpolation():
    result = match_nearest([1.0], [1.03], tolerance_s=0.05)
    assert result.matches[0].delta_s == pytest.approx(0.03)


def test_match_nearest_rejects_non_monotonic_input_instead_of_resorting():
    with pytest.raises(ValueError, match="not monotonic"):
        match_nearest([0.0, 0.2, 0.1], [0.0], tolerance_s=0.05)


def test_match_nearest_rejects_negative_tolerance():
    with pytest.raises(ValueError):
        match_nearest([0.0], [0.0], tolerance_s=-1.0)


def test_alignment_config_rejects_negative_tolerance():
    with pytest.raises(ValueError):
        TeleopAlignmentConfig(state_tolerance_s=-0.1)


# --- converter -----------------------------------------------------------------

ALL_STATE = {"x_m": 0.0, "y_m": 0.0, "yaw_rad": 0.0, "linear_velocity_mps": 0.1, "angular_velocity_radps": 0.0}
DEFAULT_COMMAND_VALUES = {"left_wheel_velocity_mps": 0.2, "right_wheel_velocity_mps": 0.05}


def _frame(i, camera="front_left", t=None):
    return CameraFrame(camera_name=camera, timestamp_s=(t if t is not None else i * 0.1), device_id="test_cam",
                       image=np.full((12, 16, 3), 40 + i, dtype=np.uint8))


def _write_raw_episode(root: Path, *, n=12, telemetry_fields=STATE_FIELDS, with_right=False,
                       outcome=None, episode_id="ep_test", command_kind="controller_accepted",
                       command_fields=ACTION_FIELDS, command_values=None,
                       also_write_operator_requested=False):
    command_values = command_values or DEFAULT_COMMAND_VALUES
    meta = EpisodeMetadata(episode_id=episode_id, session_id="sess_test", instruction="find the red backpack",
                           object_category="backpack", environment_id="lab_a", operator="tester")
    rec = EpisodeRecorder(root / episode_id, meta, cameras=("front_left", "front_right") if with_right else ("front_left",),
                          telemetry_fields=telemetry_fields, command_fields=command_fields, camera_queue_size=64)
    for i in range(n):
        t = i * 0.1
        rec.offer_frame(_frame(i, t=t))
        if with_right:
            rec.offer_frame(_frame(i, camera="front_right", t=t + 0.005))
        rec.write_telemetry(StateSample(t + 0.01, {f: ALL_STATE[f] for f in telemetry_fields}))
        rec.write_command(CommandSample(t + 0.02, command_values, command_kind))
        if also_write_operator_requested and command_kind != "operator_requested":
            rec.write_command(CommandSample(t + 0.02, {f: 9.0 for f in command_fields}, "operator_requested"))
    rec.close(outcome=outcome)
    return root / episode_id


def test_converter_uses_default_wheel_velocity_mapping_without_an_explicit_one(tmp_path):
    """No action_mapping is passed -- the converter must still promote,
    using the confirmed default (wheel_velocity_action_mapping)."""
    raw = _write_raw_episode(tmp_path / "raw", n=12, outcome=None)
    out = tmp_path / "promoted" / "ep_test"
    converter = TeleopConverter(schema_version=ROVER_EPISODE_SCHEMA_VERSION, alignment=TeleopAlignmentConfig(min_usable_frames=5))
    episode, report = converter.convert_with_report(raw, out)
    assert report.status == "PROMOTED"
    assert episode.steps[0].action.left_wheel_velocity_mps == pytest.approx(0.2)
    assert episode.steps[0].action.right_wheel_velocity_mps == pytest.approx(0.05)


def test_converter_rejects_raw_commands_missing_wheel_velocity_fields(tmp_path):
    """An older or incompatible raw session (e.g. recorded before
    left/right_wheel_velocity_mps were the declared command fields) is
    rejected with a clear reason -- never a mid-promotion KeyError."""
    raw = _write_raw_episode(
        tmp_path / "raw", n=12,
        command_fields=("left_motor_torque_nm", "right_motor_torque_nm"),
        command_values={"left_motor_torque_nm": 0.2, "right_motor_torque_nm": 0.1},
    )
    _, report = TeleopConverter(schema_version=ROVER_EPISODE_SCHEMA_VERSION, alignment=TeleopAlignmentConfig(min_usable_frames=5)).convert_with_report(raw, tmp_path / "out")
    assert report.status == "REJECTED"
    assert any("left_wheel_velocity_mps" in r for r in report.reasons)
    assert not (tmp_path / "out").exists()


def test_alignment_only_runs_without_mapping_and_writes_nothing(tmp_path):
    raw = _write_raw_episode(tmp_path / "raw", n=12)
    out = tmp_path / "out"
    converter = TeleopConverter(schema_version=ROVER_EPISODE_SCHEMA_VERSION, alignment=TeleopAlignmentConfig(min_usable_frames=5))
    _, report = converter.convert_with_report(raw, out, alignment_only=True)
    assert report.status == "ALIGNMENT_ONLY"
    assert report.frames_usable == 12
    assert report.action_stream == "controller_accepted"
    assert not out.exists()


def test_converter_promotes_with_default_mapping(tmp_path):
    raw = _write_raw_episode(tmp_path / "raw", n=12, outcome=None)
    out = tmp_path / "promoted" / "ep_test"
    converter = TeleopConverter(schema_version=ROVER_EPISODE_SCHEMA_VERSION, alignment=TeleopAlignmentConfig(min_usable_frames=5))
    episode, report = converter.convert_with_report(raw, out)
    assert report.status == "PROMOTED"
    assert len(episode.steps) == 12
    assert episode.metadata.source == "teleop"
    assert episode.metadata.source_version == RAW_FORMAT_VERSION
    assert episode.metadata.source_run == "sess_test"
    assert (out / "front_left" / "frame_000000.jpg").is_file()


def test_converter_never_modifies_raw_directory(tmp_path):
    raw = _write_raw_episode(tmp_path / "raw", n=12)
    before = {p.name: p.read_bytes() for p in raw.rglob("*") if p.is_file()}
    TeleopConverter(schema_version=ROVER_EPISODE_SCHEMA_VERSION, alignment=TeleopAlignmentConfig(min_usable_frames=5)).convert_with_report(raw, tmp_path / "out")
    after = {p.name: p.read_bytes() for p in raw.rglob("*") if p.is_file()}
    assert before == after


def test_converter_rejects_episode_missing_required_state_field(tmp_path):
    partial = tuple(f for f in STATE_FIELDS if f != "yaw_rad")
    raw = _write_raw_episode(tmp_path / "raw", telemetry_fields=partial)
    _, report = TeleopConverter(schema_version=ROVER_EPISODE_SCHEMA_VERSION).convert_with_report(raw, tmp_path / "out")
    assert report.status == "REJECTED"
    assert any("yaw_rad" in r and "not fabricated" in r for r in report.reasons)


def test_converter_uses_operator_stream_only_when_no_accepted_stream(tmp_path):
    raw = _write_raw_episode(tmp_path / "raw", n=12, command_kind="operator_requested")
    _, report = TeleopConverter(schema_version=ROVER_EPISODE_SCHEMA_VERSION, alignment=TeleopAlignmentConfig(min_usable_frames=5)).convert_with_report(raw, tmp_path / "out")
    assert report.action_stream == "operator_requested"
    assert report.status == "PROMOTED"


def test_converter_prefers_accepted_stream_when_both_exist(tmp_path):
    raw = _write_raw_episode(tmp_path / "raw", n=12, command_kind="controller_accepted",
                             also_write_operator_requested=True)
    episode, report = TeleopConverter(schema_version=ROVER_EPISODE_SCHEMA_VERSION, alignment=TeleopAlignmentConfig(min_usable_frames=5)).convert_with_report(raw, tmp_path / "out")
    assert report.action_stream == "controller_accepted"
    assert report.status == "PROMOTED"
    # the operator_requested rows (left/right = 9.0) must never leak into the promoted action
    assert episode.steps[0].action.left_wheel_velocity_mps == pytest.approx(DEFAULT_COMMAND_VALUES["left_wheel_velocity_mps"])
    assert episode.metadata.action_source == "controller_accepted"


def test_converter_rejects_too_few_usable_frames(tmp_path):
    raw = _write_raw_episode(tmp_path / "raw", n=3)
    _, report = TeleopConverter(schema_version=ROVER_EPISODE_SCHEMA_VERSION, alignment=TeleopAlignmentConfig(min_usable_frames=10)).convert_with_report(raw, tmp_path / "out")
    assert report.status == "REJECTED"
    assert any("minimum is 10" in r for r in report.reasons)


def test_converter_pairs_right_camera_within_its_own_tolerance(tmp_path):
    raw = _write_raw_episode(tmp_path / "raw", n=12, with_right=True)
    out = tmp_path / "out"
    episode, _ = TeleopConverter(
        schema_version=ROVER_EPISODE_SCHEMA_VERSION,
        alignment=TeleopAlignmentConfig(min_usable_frames=5, camera_tolerance_s=0.02)).convert_with_report(raw, out)
    assert all(step.observation.front_right is not None for step in episode.steps)
    assert (out / "front_right" / "frame_000000.jpg").is_file()


def test_validation_passes_for_promoted_teleop_episode(tmp_path):
    raw = _write_raw_episode(tmp_path / "raw", n=12)
    out = tmp_path / "out"
    TeleopConverter(schema_version=ROVER_EPISODE_SCHEMA_VERSION, alignment=TeleopAlignmentConfig(min_usable_frames=5)).convert_with_report(raw, out)
    issues = validate_teleop_promoted_episode(out, expected_schema_version=ROVER_EPISODE_SCHEMA_VERSION, min_usable_frames=5)
    errors = [i for i in issues if i.severity == "ERROR"]
    assert errors == []
    codes = {i.code for i in issues}
    assert "ACTION_BOUNDS_NOT_CONFIGURED" in codes  # reported, not invented


def test_validation_flags_too_few_frames_for_teleop_episode(tmp_path):
    raw = _write_raw_episode(tmp_path / "raw", n=12)
    out = tmp_path / "out"
    TeleopConverter(schema_version=ROVER_EPISODE_SCHEMA_VERSION, alignment=TeleopAlignmentConfig(min_usable_frames=5)).convert_with_report(raw, out)
    codes = {i.code for i in validate_teleop_promoted_episode(out, expected_schema_version=ROVER_EPISODE_SCHEMA_VERSION, min_usable_frames=50) if i.severity == "ERROR"}
    assert "TOO_FEW_FRAMES" in codes


def test_validation_rejects_non_teleop_source(tmp_path):
    raw = _write_raw_episode(tmp_path / "raw", n=12)
    out = tmp_path / "out"
    TeleopConverter(schema_version=ROVER_EPISODE_SCHEMA_VERSION, alignment=TeleopAlignmentConfig(min_usable_frames=5)).convert_with_report(raw, out)
    meta_path = out / "metadata.yaml"
    meta_path.write_text(meta_path.read_text(encoding="utf-8").replace("source: teleop", "source: simulation"), encoding="utf-8")
    codes = {i.code for i in validate_teleop_promoted_episode(out, expected_schema_version=ROVER_EPISODE_SCHEMA_VERSION, min_usable_frames=5) if i.severity == "ERROR"}
    assert "SOURCE_MISMATCH" in codes


def test_validation_rejects_schema_version_mismatch(tmp_path):
    raw = _write_raw_episode(tmp_path / "raw", n=12)
    out = tmp_path / "out"
    TeleopConverter(schema_version=ROVER_EPISODE_SCHEMA_VERSION, alignment=TeleopAlignmentConfig(min_usable_frames=5)).convert_with_report(raw, out)
    codes = {i.code for i in validate_teleop_promoted_episode(out, expected_schema_version="1.0", min_usable_frames=5)
             if i.severity == "ERROR"}
    assert "SCHEMA_VERSION_MISMATCH" in codes


def test_validation_flags_wheel_velocity_bounds_not_configured(tmp_path):
    raw = _write_raw_episode(tmp_path / "raw", n=12)
    out = tmp_path / "out"
    TeleopConverter(schema_version=ROVER_EPISODE_SCHEMA_VERSION, alignment=TeleopAlignmentConfig(min_usable_frames=5)).convert_with_report(raw, out)
    codes = {i.code for i in validate_teleop_promoted_episode(out, expected_schema_version=ROVER_EPISODE_SCHEMA_VERSION, min_usable_frames=5, wheel_velocity_bounds=None)}
    assert "ACTION_BOUNDS_NOT_CONFIGURED" in codes


def test_alignment_report_counts_unmatched_camera_frames(tmp_path):
    raw = _write_raw_episode(tmp_path / "raw", n=12)
    # Drop every other telemetry row so half the camera frames have no state partner.
    telem = raw / "telemetry.csv"
    with telem.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        header = rows and list(rows[0].keys())
    kept = [r for i, r in enumerate(rows) if i % 2 == 0]
    with telem.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(kept)
    _, report = TeleopConverter(schema_version=ROVER_EPISODE_SCHEMA_VERSION, alignment=TeleopAlignmentConfig(state_tolerance_s=0.05, min_usable_frames=1)
                                ).convert_with_report(raw, None, alignment_only=True)
    assert report.frames_usable == len(kept)
    assert report.unmatched_camera_frames == 12 - len(kept)


def test_promoted_episode_records_schema_2_wheel_velocity_and_action_source(tmp_path):
    raw = _write_raw_episode(tmp_path / "raw", n=12)
    out = tmp_path / "out"
    episode, _ = TeleopConverter(schema_version=ROVER_EPISODE_SCHEMA_VERSION, alignment=TeleopAlignmentConfig(min_usable_frames=5)).convert_with_report(raw, out)
    assert episode.metadata.schema_version == "2.0"
    assert episode.metadata.action_source == "controller_accepted"
    header = (out / "steps.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "action_left_wheel_velocity_mps" in header and "action_right_wheel_velocity_mps" in header
    assert "action_linear_velocity_mps" not in header
