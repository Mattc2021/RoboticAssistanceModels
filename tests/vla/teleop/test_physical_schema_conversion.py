"""Schema 3.0 (current physical rover contract) raw -> RoverEpisode
conversion. TeleopConverter defaults to this schema -- twist_passthrough_action_mapping,
a direct pass-through of the raw command's linear_velocity_mps/
angular_velocity_radps fields (the same body-space Twist already consumed by
the rover), and PHYSICAL_STATE_FIELDS (the six raw ODrive telemetry fields)
required instead of x_m/y_m/yaw_rad. See test_alignment_and_conversion.py
for the historical schema 2.0 (wheel-velocity) regression coverage.
"""
from pathlib import Path

import numpy as np
import pytest

from vla.converters.teleop import TeleopAlignmentConfig, TeleopConverter
from vla.schemas import LegacyVelocityAction, PhysicalRoverState, PHYSICAL_STATE_FIELDS, PHYSICAL_TELEOP_SCHEMA_VERSION
from vla.teleop.recorder import EpisodeRecorder
from vla.teleop.schemas import EpisodeMetadata, RAW_FORMAT_VERSION
from vla.teleop.sources import CameraFrame, CommandSample, StateSample
from vla.validation import validate_teleop_promoted_episode

TWIST_COMMAND_FIELDS = ("linear_velocity_mps", "angular_velocity_radps")
ALL_ODRIVE_STATE = {
    "left_encoder_count": 1000.0, "right_encoder_count": 1002.0,
    "left_position_turns": 10.5, "right_position_turns": 10.6,
    "left_velocity_turns_s": 1.2, "right_velocity_turns_s": 1.25,
}
DEFAULT_TWIST_COMMAND = {"linear_velocity_mps": 0.3, "angular_velocity_radps": -0.1}


def _frame(i, camera="front_left", t=None):
    return CameraFrame(camera_name=camera, timestamp_s=(t if t is not None else i * 0.1), device_id="test_cam",
                       image=np.full((12, 16, 3), 40 + i, dtype=np.uint8))


def _write_physical_raw_episode(root: Path, *, n=12, telemetry_fields=PHYSICAL_STATE_FIELDS,
                                command_fields=TWIST_COMMAND_FIELDS, command_values=None,
                                command_kind="operator_requested", episode_id="ep_physical"):
    command_values = command_values or DEFAULT_TWIST_COMMAND
    meta = EpisodeMetadata(episode_id=episode_id, session_id="sess_physical", instruction="find the red backpack",
                           object_category="backpack", environment_id="lab_a", operator="tester")
    rec = EpisodeRecorder(root / episode_id, meta, cameras=("front_left",),
                          telemetry_fields=telemetry_fields, command_fields=command_fields, camera_queue_size=64)
    for i in range(n):
        t = i * 0.1
        rec.offer_frame(_frame(i, t=t))
        rec.write_telemetry(StateSample(t + 0.01, {f: ALL_ODRIVE_STATE[f] for f in telemetry_fields}))
        rec.write_command(CommandSample(t + 0.02, command_values, command_kind))
    rec.close(outcome=None)
    return root / episode_id


def test_converter_defaults_to_schema_3_0():
    converter = TeleopConverter()
    assert converter.schema_version == PHYSICAL_TELEOP_SCHEMA_VERSION
    assert converter.state_class is PhysicalRoverState
    assert converter.action_class is LegacyVelocityAction


def test_physical_promotion_uses_twist_passthrough_by_default(tmp_path):
    raw = _write_physical_raw_episode(tmp_path / "raw", n=12)
    out = tmp_path / "out"
    episode, report = TeleopConverter(alignment=TeleopAlignmentConfig(min_usable_frames=5)).convert_with_report(raw, out)
    assert report.status == "PROMOTED"
    assert episode.steps[0].action.linear_velocity_mps == pytest.approx(0.3)
    assert episode.steps[0].action.angular_velocity_radps == pytest.approx(-0.1)
    assert episode.metadata.schema_version == PHYSICAL_TELEOP_SCHEMA_VERSION


def test_physical_promotion_never_requires_xyz_yaw_or_wheel_mps(tmp_path):
    """The six raw ODrive fields are all that's declared -- no x_m/y_m/yaw_rad,
    no left/right_wheel_velocity_mps anywhere in the raw session -- and
    promotion must still succeed, because schema 3.0 does not require them."""
    raw = _write_physical_raw_episode(tmp_path / "raw", n=12)
    out = tmp_path / "out"
    episode, report = TeleopConverter(alignment=TeleopAlignmentConfig(min_usable_frames=5)).convert_with_report(raw, out)
    assert report.status == "PROMOTED"
    state = episode.steps[0].observation.state
    assert isinstance(state, PhysicalRoverState)
    assert state.left_velocity_turns_s == pytest.approx(1.2)
    assert state.right_velocity_turns_s == pytest.approx(1.25)


def test_physical_promotion_rejects_episode_missing_an_odrive_field(tmp_path):
    partial = tuple(f for f in PHYSICAL_STATE_FIELDS if f != "right_velocity_turns_s")
    raw = _write_physical_raw_episode(tmp_path / "raw", telemetry_fields=partial)
    _, report = TeleopConverter().convert_with_report(raw, tmp_path / "out")
    assert report.status == "REJECTED"
    assert any("right_velocity_turns_s" in r and "not fabricated" in r for r in report.reasons)


def test_physical_promotion_rejects_raw_commands_missing_twist_fields(tmp_path):
    """A session that only ever recorded left/right_wheel_velocity_mps (the
    historical schema 2.0 command shape) is rejected with a clear reason
    under schema 3.0's default mapping, never a mid-promotion KeyError."""
    raw = _write_physical_raw_episode(
        tmp_path / "raw", n=12,
        command_fields=("left_wheel_velocity_mps", "right_wheel_velocity_mps"),
        command_values={"left_wheel_velocity_mps": 0.2, "right_wheel_velocity_mps": 0.1},
    )
    _, report = TeleopConverter(alignment=TeleopAlignmentConfig(min_usable_frames=5)).convert_with_report(raw, tmp_path / "out")
    assert report.status == "REJECTED"
    assert any("linear_velocity_mps" in r for r in report.reasons)


def test_physical_episode_steps_csv_has_odrive_state_and_twist_action_columns(tmp_path):
    raw = _write_physical_raw_episode(tmp_path / "raw", n=12)
    out = tmp_path / "out"
    TeleopConverter(alignment=TeleopAlignmentConfig(min_usable_frames=5)).convert_with_report(raw, out)
    header = (out / "steps.csv").read_text(encoding="utf-8").splitlines()[0]
    for f in PHYSICAL_STATE_FIELDS:
        assert f in header
    assert "action_linear_velocity_mps" in header and "action_angular_velocity_radps" in header
    assert "x_m" not in header and "action_left_wheel_velocity_mps" not in header


def test_physical_promotion_validates_cleanly_as_schema_3_0(tmp_path):
    raw = _write_physical_raw_episode(tmp_path / "raw", n=12)
    out = tmp_path / "out"
    TeleopConverter(alignment=TeleopAlignmentConfig(min_usable_frames=5)).convert_with_report(raw, out)
    issues = validate_teleop_promoted_episode(out, min_usable_frames=5)  # default expected_schema_version is now 3.0
    errors = [i for i in issues if i.severity == "ERROR"]
    assert errors == []


def test_integration_bounded_hold_fixture_from_spec(tmp_path):
    """End-to-end TeleopConverter-level version of the spec's exact example:
    command @ 1.00, frames @ 1.02/1.08/1.12, next command @ 1.15 -- every
    frame within the configured hold window (0.15s) must be promoted using
    the held command from 1.00, and none of them pick up the future
    command at 1.15."""
    meta = EpisodeMetadata(episode_id="ep_hold", session_id="sess_hold", instruction="find the red backpack",
                           object_category="backpack", environment_id="lab_a", operator="tester")
    rec = EpisodeRecorder(tmp_path / "raw" / "ep_hold", meta, cameras=("front_left",),
                          telemetry_fields=PHYSICAL_STATE_FIELDS, command_fields=TWIST_COMMAND_FIELDS,
                          camera_queue_size=64)
    frame_times = [1.02, 1.08, 1.12]
    for t in frame_times:
        rec.offer_frame(_frame(0, t=t))
        rec.write_telemetry(StateSample(t, dict(ALL_ODRIVE_STATE)))  # nearest-neighbor state, trivially in tolerance
    rec.write_command(CommandSample(1.00, {"linear_velocity_mps": 0.3, "angular_velocity_radps": -0.1}, "operator_requested"))
    rec.write_command(CommandSample(1.15, {"linear_velocity_mps": 9.0, "angular_velocity_radps": 9.0}, "operator_requested"))
    rec.close(outcome=None)
    raw = tmp_path / "raw" / "ep_hold"

    out = tmp_path / "out"
    episode, report = TeleopConverter(
        alignment=TeleopAlignmentConfig(min_usable_frames=3, command_max_age_s=0.15, state_tolerance_s=0.01),
    ).convert_with_report(raw, out)

    assert report.status == "PROMOTED"
    assert report.frames_usable == 3
    assert len(episode.steps) == 3
    for step in episode.steps:
        # All three frames held the command from 1.00 -- never the future command at 1.15.
        assert step.action.linear_velocity_mps == pytest.approx(0.3)
        assert step.action.angular_velocity_radps == pytest.approx(-0.1)
    assert report.commands_matched_by_hold == 3  # none of the three sat exactly at t=1.00
    assert report.max_command_age_s == pytest.approx(1.12 - 1.00)
    assert report.mean_command_age_s == pytest.approx(((1.02 - 1.00) + (1.08 - 1.00) + (1.12 - 1.00)) / 3)


def test_historical_schema_2_episode_fails_default_schema_3_validation(tmp_path):
    """A schema 2.0 episode must not silently pass validation under the new
    default (3.0) -- the mismatch must be reported, not ignored."""
    from vla.converters.teleop import TeleopConverter as _Conv
    from vla.schemas import ROVER_EPISODE_SCHEMA_VERSION, STATE_FIELDS
    from vla.teleop.recorder import EpisodeRecorder as _Recorder

    legacy_state = {"x_m": 0.0, "y_m": 0.0, "yaw_rad": 0.0, "linear_velocity_mps": 0.1, "angular_velocity_radps": 0.0}
    meta = EpisodeMetadata(episode_id="ep_legacy", session_id="sess_legacy", instruction="go",
                           object_category="cup", environment_id="lab", operator="tester")
    command_fields = ("left_wheel_velocity_mps", "right_wheel_velocity_mps")
    rec = _Recorder(tmp_path / "raw" / "ep_legacy", meta, cameras=("front_left",),
                    telemetry_fields=STATE_FIELDS, command_fields=command_fields, camera_queue_size=64)
    for i in range(12):
        t = i * 0.1
        rec.offer_frame(_frame(i, t=t))
        rec.write_telemetry(StateSample(t + 0.01, legacy_state))
        rec.write_command(CommandSample(t + 0.02, {"left_wheel_velocity_mps": 0.2, "right_wheel_velocity_mps": 0.1},
                                        "operator_requested"))
    rec.close(outcome=None)
    raw = tmp_path / "raw" / "ep_legacy"

    out = tmp_path / "out"
    _Conv(schema_version=ROVER_EPISODE_SCHEMA_VERSION, alignment=TeleopAlignmentConfig(min_usable_frames=5)
         ).convert_with_report(raw, out)
    codes = {i.code for i in validate_teleop_promoted_episode(out, min_usable_frames=5) if i.severity == "ERROR"}
    assert "SCHEMA_VERSION_MISMATCH" in codes
