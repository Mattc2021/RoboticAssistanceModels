from pathlib import Path

import pytest
import yaml
from PIL import Image

from vla.episode import save_episode
from vla.schemas import (CameraObservation, LegacyVelocityAction, PhysicalRoverState, RoverAction, RoverEpisode, RoverEpisodeMetadata, RoverObservation, RoverState, RoverStep, RoverTask)
from vla.validation import ActionBounds, WheelVelocityActionBounds, compute_temporal_stats, validate_dataset, validate_episode_directory

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SIMPLE_FIXTURE = FIXTURES_DIR / "simple_rover_episode"


def _state(x=0.0):
    return RoverState(x_m=x, y_m=0.0, yaw_rad=0.0, linear_velocity_mps=0.0, angular_velocity_radps=0.0)


def _episode(episode_id="ep_x", timestamps=(0.0, 0.1, 0.2), rgb_dir: Path | None = None, instruction="find it", **overrides):
    if rgb_dir is not None:
        (rgb_dir / "front_left").mkdir(parents=True, exist_ok=True)
    steps = []
    for i, t in enumerate(timestamps):
        front_left_path = None
        if rgb_dir is not None:
            front_left_path = f"front_left/frame_{i}.png"
            Image.new("RGB", (4, 4)).save(rgb_dir / front_left_path)
            front_left = CameraObservation(image_path=front_left_path, timestamp_s=t)
        else:
            front_left = CameraObservation(image_path="placeholder.png", timestamp_s=t)
        obs = RoverObservation(timestamp_s=t, front_left=front_left, state=_state(x=i))
        action = LegacyVelocityAction(linear_velocity_mps=0.1, angular_velocity_radps=0.0)
        steps.append(RoverStep(observation=obs, action=action))
    metadata = RoverEpisodeMetadata(episode_id=episode_id, source="synthetic_fixture", **overrides, schema_version="1.0")
    return RoverEpisode(episode_id=episode_id, task=RoverTask(instruction=instruction), steps=steps, metadata=metadata)


def _wheel_velocity_episode(episode_id="ep_wv", timestamps=(0.0, 0.1, 0.2), left=0.2, right=0.2, **overrides):
    steps = []
    for i, t in enumerate(timestamps):
        front_left = CameraObservation(image_path="placeholder.png", timestamp_s=t)
        obs = RoverObservation(timestamp_s=t, front_left=front_left, state=_state(x=i))
        action = RoverAction(left_wheel_velocity_mps=left, right_wheel_velocity_mps=right)
        steps.append(RoverStep(observation=obs, action=action))
    metadata = RoverEpisodeMetadata(episode_id=episode_id, source="teleop", schema_version="2.0", **overrides)
    return RoverEpisode(episode_id=episode_id, task=RoverTask(instruction="find it"), steps=steps, metadata=metadata)


def _physical_episode(episode_id="ep_phys", timestamps=(0.0, 0.1, 0.2), linear=0.3, angular=-0.1,
                      rgb_dir: Path | None = None, **overrides):
    if rgb_dir is not None:
        (rgb_dir / "front_left").mkdir(parents=True, exist_ok=True)
    steps = []
    for i, t in enumerate(timestamps):
        if rgb_dir is not None:
            front_left_path = f"front_left/frame_{i}.png"
            Image.new("RGB", (4, 4)).save(rgb_dir / front_left_path)
            front_left = CameraObservation(image_path=front_left_path, timestamp_s=t)
        else:
            front_left = CameraObservation(image_path="placeholder.png", timestamp_s=t)
        state = PhysicalRoverState(left_encoder_count=1000.0 + i, right_encoder_count=1002.0 + i,
                                   left_position_turns=10.5, right_position_turns=10.6,
                                   left_velocity_turns_s=1.2, right_velocity_turns_s=1.25)
        obs = RoverObservation(timestamp_s=t, front_left=front_left, state=state)
        action = LegacyVelocityAction(linear_velocity_mps=linear, angular_velocity_radps=angular)
        steps.append(RoverStep(observation=obs, action=action))
    metadata = RoverEpisodeMetadata(episode_id=episode_id, source="teleop", schema_version="3.0", **overrides)
    return RoverEpisode(episode_id=episode_id, task=RoverTask(instruction="find it"), steps=steps, metadata=metadata)


def _save_with_empty_front_left(episode_dir: Path, episode: RoverEpisode) -> None:
    """Simulate a converter that failed to record any media -- save_episode
    itself always requires a CameraObservation with a non-empty path, so to
    exercise MISSING_PRIMARY_CAMERA we hand-edit the CSV after saving."""
    save_episode(episode, episode_dir)
    import csv
    rows = list(csv.DictReader((episode_dir / "steps.csv").open(encoding="utf-8")))
    for row in rows:
        row["front_left_path"] = ""
    with (episode_dir / "steps.csv").open("w", newline="", encoding="utf-8") as f:
        from vla.episode import STEP_FIELDS
        writer = csv.DictWriter(f, fieldnames=STEP_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


# --- temporal stats -------------------------------------------------------------


def test_temporal_stats_regular_cadence():
    stats = compute_temporal_stats([0.0, 0.1, 0.2, 0.3])
    assert stats["mean_hz"] == pytest.approx(10.0)
    assert stats["largest_gap_s"] == pytest.approx(0.1)


def test_temporal_stats_too_few_points():
    stats = compute_temporal_stats([0.0])
    assert stats["mean_hz"] is None
    assert stats["num_steps"] == 1


# --- validate_episode_directory ---------------------------------------------


def test_valid_episode_directory_has_no_errors(tmp_path):
    episode_dir = tmp_path / "ep"
    episode = _episode(rgb_dir=episode_dir)
    save_episode(episode, episode_dir)

    report = validate_episode_directory(episode_dir)
    assert report["issues"] == []
    assert report["num_steps"] == 3


def test_missing_metadata_yaml_is_an_error(tmp_path):
    report = validate_episode_directory(tmp_path / "does_not_exist")
    assert any(i.code == "MISSING_FILE" for i in report["issues"])


def test_missing_primary_camera_path_is_an_error(tmp_path):
    episode_dir = tmp_path / "ep"
    episode = _episode(rgb_dir=episode_dir)
    _save_with_empty_front_left(episode_dir, episode)
    report = validate_episode_directory(episode_dir)
    assert any(i.code == "MISSING_PRIMARY_CAMERA" for i in report["issues"])


def test_primary_camera_path_pointing_to_nonexistent_file_is_an_error(tmp_path):
    episode_dir = tmp_path / "ep"
    episode = _episode(rgb_dir=episode_dir)
    save_episode(episode, episode_dir)
    (episode_dir / "front_left" / "frame_1.png").unlink()
    report = validate_episode_directory(episode_dir)
    assert any(i.code == "MISSING_PRIMARY_CAMERA" and "frame_1.png" in i.detail for i in report["issues"])


def test_front_right_missing_is_allowed_by_default(tmp_path):
    episode_dir = tmp_path / "ep"
    episode = _episode(rgb_dir=episode_dir)
    save_episode(episode, episode_dir)
    report = validate_episode_directory(episode_dir)
    assert not any(i.code == "MISSING_SECONDARY_CAMERA" for i in report["issues"])


def test_front_right_missing_is_an_error_when_required(tmp_path):
    episode_dir = tmp_path / "ep"
    episode = _episode(rgb_dir=episode_dir)
    save_episode(episode, episode_dir)
    report = validate_episode_directory(episode_dir, require_front_right=True)
    assert any(i.code == "MISSING_SECONDARY_CAMERA" for i in report["issues"])


def test_empty_episode_is_an_error(tmp_path):
    episode_dir = tmp_path / "ep"
    episode = _episode(episode_id="ep_empty", timestamps=(), rgb_dir=None)
    save_episode(episode, episode_dir)
    report = validate_episode_directory(episode_dir)
    assert any(i.code == "EMPTY_EPISODE" for i in report["issues"])


def test_unknown_source_is_an_error(tmp_path):
    episode_dir = tmp_path / "ep"
    episode = _episode(rgb_dir=episode_dir)
    save_episode(episode, episode_dir)
    data = yaml.safe_load((episode_dir / "metadata.yaml").read_text(encoding="utf-8"))
    data["metadata"]["source"] = "not_a_real_source"
    (episode_dir / "metadata.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    report = validate_episode_directory(episode_dir)
    assert any(i.code == "UNKNOWN_SOURCE" for i in report["issues"])


def test_inconsistent_instruction_mid_episode_is_an_error(tmp_path):
    episode_dir = tmp_path / "ep"
    episode = _episode(rgb_dir=episode_dir)
    save_episode(episode, episode_dir)
    import csv
    rows = list(csv.DictReader((episode_dir / "steps.csv").open(encoding="utf-8")))
    rows[1]["task"] = "a completely different instruction"
    from vla.episode import STEP_FIELDS
    with (episode_dir / "steps.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=STEP_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    report = validate_episode_directory(episode_dir)
    assert any(i.code == "INCONSISTENT_INSTRUCTION" for i in report["issues"])


def test_nonmonotonic_timestamps_detected(tmp_path):
    episode_dir = tmp_path / "ep"
    episode = _episode(timestamps=(0.0, 0.2, 0.1), rgb_dir=episode_dir)
    save_episode(episode, episode_dir)
    report = validate_episode_directory(episode_dir)
    assert any(i.code == "NONMONOTONIC_TIMESTAMPS" for i in report["issues"])


def test_duplicate_timestamps_detected(tmp_path):
    episode_dir = tmp_path / "ep"
    episode = _episode(timestamps=(0.0, 0.1, 0.1), rgb_dir=episode_dir)
    save_episode(episode, episode_dir)
    report = validate_episode_directory(episode_dir)
    assert any(i.code == "DUPLICATE_TIMESTAMP" for i in report["issues"])


def test_action_outside_bounds_is_an_error(tmp_path):
    episode_dir = tmp_path / "ep"
    episode = _episode(rgb_dir=episode_dir)
    save_episode(episode, episode_dir)
    tight_bounds = ActionBounds(linear_velocity_min=-0.01, linear_velocity_max=0.01, angular_velocity_min=-1.0, angular_velocity_max=1.0)
    report = validate_episode_directory(episode_dir, action_bounds=tight_bounds)
    assert any(i.code == "ACTION_OUT_OF_BOUNDS" for i in report["issues"])


def test_action_within_bounds_has_no_bounds_error(tmp_path):
    episode_dir = tmp_path / "ep"
    episode = _episode(rgb_dir=episode_dir)
    save_episode(episode, episode_dir)
    loose_bounds = ActionBounds(linear_velocity_min=-5.0, linear_velocity_max=5.0, angular_velocity_min=-5.0, angular_velocity_max=5.0)
    report = validate_episode_directory(episode_dir, action_bounds=loose_bounds)
    assert not any(i.code == "ACTION_OUT_OF_BOUNDS" for i in report["issues"])


# --- schema 2.0 wheel-velocity action bounds ----------------------------------


def test_wheel_velocity_action_outside_bounds_is_an_error(tmp_path):
    episode_dir = tmp_path / "ep"
    episode = _wheel_velocity_episode(left=0.9, right=0.2)
    save_episode(episode, episode_dir)
    tight_bounds = WheelVelocityActionBounds(
        left_wheel_velocity_min_mps=-0.5, left_wheel_velocity_max_mps=0.5,
        right_wheel_velocity_min_mps=-0.5, right_wheel_velocity_max_mps=0.5,
    )
    report = validate_episode_directory(episode_dir, wheel_velocity_bounds=tight_bounds)
    assert any(i.code == "ACTION_OUT_OF_BOUNDS" for i in report["issues"])


def test_wheel_velocity_action_within_bounds_has_no_bounds_error(tmp_path):
    episode_dir = tmp_path / "ep"
    episode = _wheel_velocity_episode(left=0.2, right=0.2)
    save_episode(episode, episode_dir)
    loose_bounds = WheelVelocityActionBounds(
        left_wheel_velocity_min_mps=-2.0, left_wheel_velocity_max_mps=2.0,
        right_wheel_velocity_min_mps=-2.0, right_wheel_velocity_max_mps=2.0,
    )
    report = validate_episode_directory(episode_dir, wheel_velocity_bounds=loose_bounds)
    assert not any(i.code == "ACTION_OUT_OF_BOUNDS" for i in report["issues"])


def test_wheel_velocity_bounds_not_checked_without_configuration(tmp_path):
    """None means NOT CONFIGURED -- never silently applying legacy velocity
    bounds (which would be semantically wrong for per-wheel values) and
    never fabricating a default."""
    episode_dir = tmp_path / "ep"
    episode = _wheel_velocity_episode(left=99.0, right=99.0)
    save_episode(episode, episode_dir)
    report = validate_episode_directory(episode_dir, wheel_velocity_bounds=None)
    assert not any(i.code == "ACTION_OUT_OF_BOUNDS" for i in report["issues"])


def test_legacy_bounds_are_not_applied_to_wheel_velocity_actions(tmp_path):
    """A legacy ActionBounds (linear/angular) passed alongside a schema 2.0
    episode must never be reused for per-wheel values."""
    episode_dir = tmp_path / "ep"
    episode = _wheel_velocity_episode(left=99.0, right=99.0)
    save_episode(episode, episode_dir)
    legacy_bounds = ActionBounds(linear_velocity_min=-1.0, linear_velocity_max=1.0, angular_velocity_min=-1.0, angular_velocity_max=1.0)
    report = validate_episode_directory(episode_dir, action_bounds=legacy_bounds)
    assert not any(i.code == "ACTION_OUT_OF_BOUNDS" for i in report["issues"])


def test_wheel_velocity_action_still_requires_finite_values(tmp_path):
    with pytest.raises(ValueError):
        RoverAction(left_wheel_velocity_mps=float("nan"), right_wheel_velocity_mps=0.0)


# --- schema 3.0 (physical) -------------------------------------------------------


def test_physical_episode_validates_cleanly(tmp_path):
    episode_dir = tmp_path / "ep"
    episode = _physical_episode(rgb_dir=episode_dir)
    save_episode(episode, episode_dir)
    report = validate_episode_directory(episode_dir)
    assert report["issues"] == []


def test_physical_episode_applies_body_space_action_bounds_like_schema_1_0(tmp_path):
    """Schema 3.0's action is the same body-space quantity as schema 1.0 --
    ActionBounds applies to it too, unlike WheelVelocityActionBounds."""
    episode_dir = tmp_path / "ep"
    episode = _physical_episode(linear=0.9)
    save_episode(episode, episode_dir)
    tight_bounds = ActionBounds(linear_velocity_min=-0.01, linear_velocity_max=0.01, angular_velocity_min=-1.0, angular_velocity_max=1.0)
    report = validate_episode_directory(episode_dir, action_bounds=tight_bounds)
    assert any(i.code == "ACTION_OUT_OF_BOUNDS" for i in report["issues"])


def test_wheel_velocity_bounds_are_never_applied_to_physical_episodes(tmp_path):
    episode_dir = tmp_path / "ep"
    episode = _physical_episode(linear=99.0)
    save_episode(episode, episode_dir)
    wheel_bounds = WheelVelocityActionBounds(
        left_wheel_velocity_min_mps=-0.5, left_wheel_velocity_max_mps=0.5,
        right_wheel_velocity_min_mps=-0.5, right_wheel_velocity_max_mps=0.5,
    )
    report = validate_episode_directory(episode_dir, wheel_velocity_bounds=wheel_bounds)
    assert not any(i.code == "ACTION_OUT_OF_BOUNDS" for i in report["issues"])


def test_physical_episode_requires_all_six_odrive_state_columns(tmp_path):
    episode_dir = tmp_path / "ep"
    episode = _physical_episode()
    save_episode(episode, episode_dir)
    import csv
    from vla.episode import step_fields_for_schema
    rows = list(csv.DictReader((episode_dir / "steps.csv").open(encoding="utf-8")))
    for row in rows:
        row["right_velocity_turns_s"] = ""
    with (episode_dir / "steps.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=step_fields_for_schema("3.0"))
        writer.writeheader()
        writer.writerows(rows)

    report = validate_episode_directory(episode_dir)
    assert any(i.code == "INVALID_STATE" for i in report["issues"])


# --- validate_dataset ---------------------------------------------------------


def test_validate_dataset_detects_duplicate_episode_ids(tmp_path):
    ep1_dir = tmp_path / "run_a"
    ep2_dir = tmp_path / "run_b"
    save_episode(_episode(episode_id="dup", rgb_dir=ep1_dir), ep1_dir)
    save_episode(_episode(episode_id="dup", rgb_dir=ep2_dir), ep2_dir)

    report = validate_dataset(tmp_path)
    assert report["num_episodes"] == 2
    assert any(i.code == "DUPLICATE_EPISODE_ID" for i in report["cross_episode_issues"])
    assert report["valid"] is False


def test_validate_dataset_all_unique_is_valid(tmp_path):
    save_episode(_episode(episode_id="a", rgb_dir=tmp_path / "a"), tmp_path / "a")
    save_episode(_episode(episode_id="b", rgb_dir=tmp_path / "b"), tmp_path / "b")
    report = validate_dataset(tmp_path)
    assert report["valid"] is True
    assert report["errors"] == 0


def test_validate_dataset_empty_root_has_zero_episodes(tmp_path):
    report = validate_dataset(tmp_path / "does_not_exist")
    assert report["num_episodes"] == 0
    assert report["valid"] is True


# --- end-to-end: the real synthetic fixture ------------------------------------


def test_synthetic_fixture_validates_clean():
    report = validate_episode_directory(SIMPLE_FIXTURE)
    assert report["issues"] == []
    assert report["num_steps"] == 4
