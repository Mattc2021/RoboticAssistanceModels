"""scripts/build_teleop_manifest.py: never deletes or modifies promoted
data, auto-excludes on real validation errors, supports manual exclusion
overrides, fills in split assignment, and filters to source == "teleop"."""
import csv
import importlib.util
import sys
from pathlib import Path

import pytest
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from vla.episode import save_episode
from vla.schemas import CameraObservation, RoverAction, RoverEpisode, RoverEpisodeMetadata, RoverObservation, RoverState, RoverStep, RoverTask

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
spec = importlib.util.spec_from_file_location("build_teleop_manifest", SCRIPTS_DIR / "build_teleop_manifest.py")
build_teleop_manifest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_teleop_manifest)


def _episode(episode_id, source="teleop", success=True, action_source="controller_accepted", schema_version="2.0"):
    state = RoverState(x_m=0.0, y_m=0.0, yaw_rad=0.0, linear_velocity_mps=0.1, angular_velocity_radps=0.0)
    action = RoverAction(left_wheel_velocity_mps=0.2, right_wheel_velocity_mps=0.2)
    front_left = CameraObservation(image_path="front_left/frame_0.png", timestamp_s=0.0)
    obs = RoverObservation(timestamp_s=0.0, front_left=front_left, state=state)
    metadata = RoverEpisodeMetadata(episode_id=episode_id, source=source, schema_version=schema_version,
                                    object_category="backpack", environment_id="lab_a", success=success,
                                    action_source=action_source if source == "teleop" else None,
                                    source_run="sess_1")
    return RoverEpisode(episode_id=episode_id, task=RoverTask(instruction="find it"),
                        steps=[RoverStep(observation=obs, action=action)], metadata=metadata)


def _save_with_real_image(episode, episode_dir: Path) -> None:
    save_episode(episode, episode_dir)
    img_path = episode_dir / "front_left" / "frame_0.png"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4)).save(img_path)


def test_clean_episode_is_included_by_default(tmp_path):
    episodes_dir = tmp_path / "episodes"
    _save_with_real_image(_episode("ep1"), episodes_dir / "ep1")
    rows, skipped = build_teleop_manifest.build_manifest(episodes_dir)
    assert skipped == []
    assert len(rows) == 1
    row = rows[0]
    assert row["include_in_training"] is True
    assert row["exclusion_reason"] == ""
    assert row["source"] == "teleop"
    assert row["usable_frame_count"] == 1


def test_episode_with_validation_error_is_auto_excluded_but_kept_in_manifest(tmp_path):
    episodes_dir = tmp_path / "episodes"
    _save_with_real_image(_episode("ep_broken"), episodes_dir / "ep_broken")
    (episodes_dir / "ep_broken" / "front_left" / "frame_0.png").unlink()  # force MISSING_PRIMARY_CAMERA

    rows, _ = build_teleop_manifest.build_manifest(episodes_dir)
    assert len(rows) == 1  # still listed -- never dropped from the manifest
    assert rows[0]["include_in_training"] is False
    assert "validation_errors" in rows[0]["exclusion_reason"]
    assert "MISSING_PRIMARY_CAMERA" in rows[0]["exclusion_reason"]
    # the raw/promoted files on disk are untouched
    assert (episodes_dir / "ep_broken" / "metadata.yaml").is_file()


def test_manual_exclusion_overrides_a_clean_episode(tmp_path):
    episodes_dir = tmp_path / "episodes"
    _save_with_real_image(_episode("ep1"), episodes_dir / "ep1")
    exclusions_path = tmp_path / "exclusions.yaml"
    exclusions_path.write_text(yaml.safe_dump({"ep1": "safety intervention made the action ambiguous"}), encoding="utf-8")

    rows, _ = build_teleop_manifest.build_manifest(episodes_dir, exclusions_path=exclusions_path)
    assert rows[0]["include_in_training"] is False
    assert "safety intervention" in rows[0]["exclusion_reason"]
    # nothing on disk was touched by a manual exclusion either
    assert (episodes_dir / "ep1" / "metadata.yaml").is_file()


def test_split_assignment_is_filled_in_from_a_splits_manifest(tmp_path):
    episodes_dir = tmp_path / "episodes"
    _save_with_real_image(_episode("ep1"), episodes_dir / "ep1")
    _save_with_real_image(_episode("ep2"), episodes_dir / "ep2")
    splits_path = tmp_path / "splits.yaml"
    splits_path.write_text(yaml.safe_dump({"train": ["ep1"], "validation": [], "test": ["ep2"]}), encoding="utf-8")

    rows, _ = build_teleop_manifest.build_manifest(episodes_dir, splits_path=splits_path)
    by_id = {r["episode_id"]: r for r in rows}
    assert by_id["ep1"]["split"] == "train"
    assert by_id["ep2"]["split"] == "test"


def test_non_teleop_episodes_are_skipped_by_default(tmp_path):
    episodes_dir = tmp_path / "episodes"
    _save_with_real_image(_episode("ep_teleop"), episodes_dir / "ep_teleop")
    _save_with_real_image(_episode("ep_fixture", source="synthetic_fixture"), episodes_dir / "ep_fixture")

    rows, skipped = build_teleop_manifest.build_manifest(episodes_dir)
    assert [r["episode_id"] for r in rows] == ["ep_teleop"]
    assert skipped == ["ep_fixture"]


def test_include_all_sources_keeps_non_teleop_episodes(tmp_path):
    episodes_dir = tmp_path / "episodes"
    _save_with_real_image(_episode("ep_teleop"), episodes_dir / "ep_teleop")
    _save_with_real_image(_episode("ep_fixture", source="synthetic_fixture"), episodes_dir / "ep_fixture")

    rows, skipped = build_teleop_manifest.build_manifest(episodes_dir, include_all_sources=True)
    assert sorted(r["episode_id"] for r in rows) == ["ep_fixture", "ep_teleop"]
    assert skipped == []


def test_write_manifest_csv_round_trips_through_the_real_cli(tmp_path):
    episodes_dir = tmp_path / "episodes"
    _save_with_real_image(_episode("ep1"), episodes_dir / "ep1")
    output = tmp_path / "manifest.csv"

    old_argv = sys.argv
    try:
        sys.argv = ["build_teleop_manifest.py", "--episodes-dir", str(episodes_dir), "--output", str(output)]
        exit_code = build_teleop_manifest.main()
    finally:
        sys.argv = old_argv
    assert exit_code == 0
    assert output.is_file()
    rows = list(csv.DictReader(output.open(encoding="utf-8")))
    assert rows[0]["episode_id"] == "ep1"
    assert rows[0]["include_in_training"] == "True"


def test_missing_episodes_dir_exits_with_error(tmp_path):
    old_argv = sys.argv
    try:
        sys.argv = ["build_teleop_manifest.py", "--episodes-dir", str(tmp_path / "nope"), "--output", str(tmp_path / "m.csv")]
        assert build_teleop_manifest.main() == 2
    finally:
        sys.argv = old_argv
