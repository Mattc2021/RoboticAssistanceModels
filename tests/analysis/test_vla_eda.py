import hashlib
from pathlib import Path

import pytest
import yaml

from analysis.common import DATA_NOT_YET_AVAILABLE, LEGACY_VELOCITY_SCHEMA_LABEL, WHEEL_VELOCITY_SCHEMA_LABEL
from analysis.vla_eda import (
    ActionBalanceThresholds,
    ActionSchemaInfo,
    action_balance,
    build_episode_table,
    classify_action_legacy,
    classify_action_wheel_velocity,
    detect_action_schema,
    discover_rover_episode_dirs,
    plot_action_balance,
    split_summary,
    wheel_velocity_distribution_stats,
    wheel_velocity_outliers,
)
from vla.episode import save_episode
from vla.schemas import (CameraObservation, LegacyVelocityAction, LegacyVelocityAction, RoverEpisode, RoverEpisodeMetadata, RoverObservation, RoverState, RoverStep, RoverTask)

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "vla" / "fixtures"
SIMPLE_FIXTURE = FIXTURES_DIR / "simple_rover_episode"


def _render_image(path: Path) -> None:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), (100, 100, 100)).save(path)


def _build_episode(episode_dir: Path, episode_id: str, n_steps: int = 3, object_category="bottle", environment_id="env_a") -> Path:
    steps = []
    for i in range(n_steps):
        t = i * 0.1
        front_left_path = f"front_left/frame_{i}.png"
        _render_image(episode_dir / front_left_path)
        state = RoverState(x_m=float(i), y_m=0.0, yaw_rad=0.0, linear_velocity_mps=0.2, angular_velocity_radps=0.1)
        obs = RoverObservation(timestamp_s=t, front_left=CameraObservation(image_path=front_left_path, timestamp_s=t), state=state)
        action = LegacyVelocityAction(linear_velocity_mps=0.1, angular_velocity_radps=0.0)
        steps.append(RoverStep(observation=obs, action=action))
    metadata = RoverEpisodeMetadata(episode_id=episode_id, source="synthetic_fixture", object_category=object_category, environment_id=environment_id, success=True, schema_version="1.0")
    episode = RoverEpisode(episode_id=episode_id, task=RoverTask(instruction="find it"), steps=steps, metadata=metadata)
    save_episode(episode, episode_dir)
    return episode_dir


# --- missing files / empty dataset ----------------------------------------------


def test_discover_rover_episode_dirs_missing_directory_returns_empty(tmp_path):
    assert discover_rover_episode_dirs(tmp_path / "does_not_exist") == []


def test_discover_rover_episode_dirs_none_returns_empty():
    assert discover_rover_episode_dirs(None) == []


def test_detect_action_schema_missing_directory_is_unknown(tmp_path):
    info = detect_action_schema(tmp_path / "does_not_exist")
    assert info.schema == "UNKNOWN"


def test_build_episode_table_empty_dataset(tmp_path):
    table = build_episode_table(tmp_path / "empty")
    assert table == []


def test_action_balance_unknown_schema_reports_not_available():
    from analysis.vla_eda import ActionSchemaInfo
    result = action_balance([], ActionSchemaInfo(schema="UNKNOWN"))
    assert result["available"] is False
    assert result["reason"] == DATA_NOT_YET_AVAILABLE


# --- duplicate episode IDs ---------------------------------------------------


def test_duplicate_episode_ids_across_directories_both_present_in_table(tmp_path):
    _build_episode(tmp_path / "ep_a", "dup_id")
    _build_episode(tmp_path / "ep_b", "dup_id")
    table = build_episode_table(tmp_path)
    ids = [e["episode_id"] for e in table]
    assert ids.count("dup_id") == 2  # EDA reports the duplication, it does not deduplicate silently


# --- action-schema detection (legacy vs. wheel velocity) ------------------------


def test_detect_action_schema_legacy_velocity(tmp_path):
    _build_episode(tmp_path / "ep1", "ep1")
    info = detect_action_schema(tmp_path)
    assert info.schema == LEGACY_VELOCITY_SCHEMA_LABEL
    assert info.available_columns == ("action_linear_velocity_mps", "action_angular_velocity_radps")


def test_detect_action_schema_wheel_velocity(tmp_path):
    """Hand-writes a steps.csv with the real schema 2.0 column names (the
    canonical converter produces exactly these -- see
    src/vla/converters/teleop.py) and checks detection activates on them."""
    episode_dir = tmp_path / "ep_wv"
    episode_dir.mkdir(parents=True)
    (episode_dir / "metadata.yaml").write_text(yaml.safe_dump({
        "episode_id": "ep_wv", "instruction": "find it",
        "metadata": {"episode_id": "ep_wv", "source": "teleop", "schema_version": "2.0"},
    }), encoding="utf-8")
    (episode_dir / "steps.csv").write_text(
        "timestamp_s,task,x_m,y_m,yaw_rad,linear_velocity_mps,angular_velocity_radps,"
        "action_left_wheel_velocity_mps,action_right_wheel_velocity_mps,front_left_path,front_left_timestamp_s,front_right_path,front_right_timestamp_s\n"
        "0.0,find it,0,0,0,0,0,0.3,0.25,front_left/frame_0.png,0.0,,\n",
        encoding="utf-8",
    )
    info = detect_action_schema(tmp_path)
    assert info.schema == WHEEL_VELOCITY_SCHEMA_LABEL


# --- wheel velocity derived features (schema-gated) -----------------------------


def test_wheel_velocity_distribution_stats_not_available_for_legacy_schema(tmp_path):
    _build_episode(tmp_path / "ep1", "ep1")
    info = detect_action_schema(tmp_path)
    from analysis.vla_eda import load_all_step_rows
    rows = load_all_step_rows(tmp_path)
    stats = wheel_velocity_distribution_stats(rows, info)
    assert stats["available"] is False
    assert stats["schema"] == LEGACY_VELOCITY_SCHEMA_LABEL


def test_wheel_velocity_distribution_stats_computed_when_present():
    info = ActionSchemaInfo(schema=WHEEL_VELOCITY_SCHEMA_LABEL)
    rows = [
        {"action_left_wheel_velocity_mps": "1.0", "action_right_wheel_velocity_mps": "0.8"},
        {"action_left_wheel_velocity_mps": "2.0", "action_right_wheel_velocity_mps": "1.8"},
    ]
    stats = wheel_velocity_distribution_stats(rows, info)
    assert stats["available"] is True
    assert stats["left"]["mean"] == pytest.approx(1.5)
    assert stats["right"]["mean"] == pytest.approx(1.3)


def test_plot_left_right_wheel_velocity_distribution_skipped_for_legacy_schema(tmp_path):
    from analysis.vla_eda import plot_left_right_wheel_velocity_distribution
    info = ActionSchemaInfo(schema=LEGACY_VELOCITY_SCHEMA_LABEL)
    plotted = plot_left_right_wheel_velocity_distribution([], info, tmp_path / "14.png")
    assert plotted is False
    assert not (tmp_path / "14.png").exists()


def test_wheel_velocity_outliers_not_available_for_legacy_schema():
    info = ActionSchemaInfo(schema=LEGACY_VELOCITY_SCHEMA_LABEL)
    result = wheel_velocity_outliers([], info)
    assert result["available"] is False


def test_wheel_velocity_outliers_counts_values_outside_iqr_fence():
    info = ActionSchemaInfo(schema=WHEEL_VELOCITY_SCHEMA_LABEL)
    normal = [0.20, 0.21, 0.19, 0.20, 0.22, 0.18, 0.21, 0.19]
    rows = [{"action_left_wheel_velocity_mps": str(v), "action_right_wheel_velocity_mps": str(v)} for v in normal]
    rows.append({"action_left_wheel_velocity_mps": "9.0", "action_right_wheel_velocity_mps": "0.20"})
    result = wheel_velocity_outliers(rows, info)
    assert result["available"] is True
    assert result["left_outliers"] == 1
    assert result["right_outliers"] == 0


# --- action classification -------------------------------------------------------


def test_classify_action_legacy_stop():
    assert classify_action_legacy(0.0, 0.0, ActionBalanceThresholds()) == "STOP"


def test_classify_action_legacy_forward():
    assert classify_action_legacy(0.3, 0.0, ActionBalanceThresholds()) == "FORWARD_STRAIGHT"


def test_classify_action_legacy_reverse():
    assert classify_action_legacy(-0.3, 0.0, ActionBalanceThresholds()) == "REVERSE"


def test_classify_action_legacy_left_turn():
    assert classify_action_legacy(0.0, 0.4, ActionBalanceThresholds()) == "LEFT_TURN"


def test_classify_action_legacy_right_turn():
    assert classify_action_legacy(0.0, -0.4, ActionBalanceThresholds()) == "RIGHT_TURN"


def test_classify_action_wheel_velocity_stop():
    assert classify_action_wheel_velocity(0.0, 0.0, ActionBalanceThresholds()) == "STOP"


def test_classify_action_wheel_velocity_straight():
    assert classify_action_wheel_velocity(1.0, 1.0, ActionBalanceThresholds()) == "FORWARD_STRAIGHT"


def test_classify_action_wheel_velocity_reverse():
    assert classify_action_wheel_velocity(-1.0, -1.0, ActionBalanceThresholds()) == "REVERSE"


def test_classify_action_wheel_velocity_right_turn_when_left_exceeds_right():
    assert classify_action_wheel_velocity(1.0, 0.2, ActionBalanceThresholds()) == "RIGHT_TURN"


def test_classify_action_wheel_velocity_left_turn_when_right_exceeds_left():
    assert classify_action_wheel_velocity(0.2, 1.0, ActionBalanceThresholds()) == "LEFT_TURN"


def test_classify_action_wheel_velocity_spin_left_when_left_negative_right_positive():
    assert classify_action_wheel_velocity(-0.5, 0.5, ActionBalanceThresholds()) == "SPIN_LEFT"


def test_classify_action_wheel_velocity_spin_right_when_left_positive_right_negative():
    assert classify_action_wheel_velocity(0.5, -0.5, ActionBalanceThresholds()) == "SPIN_RIGHT"


def test_action_balance_percentages_sum_to_100(tmp_path):
    _build_episode(tmp_path / "ep1", "ep1", n_steps=5)
    info = detect_action_schema(tmp_path)
    from analysis.vla_eda import load_all_step_rows
    rows = load_all_step_rows(tmp_path)
    balance = action_balance(rows, info)
    assert balance["available"] is True
    assert sum(balance["counts"].values()) == balance["total_frames"]


def test_plot_action_balance_from_tiny_fixture(tmp_path):
    _build_episode(tmp_path / "ep1", "ep1", n_steps=4)
    info = detect_action_schema(tmp_path)
    from analysis.vla_eda import load_all_step_rows
    rows = load_all_step_rows(tmp_path)
    balance = action_balance(rows, info)
    plotted = plot_action_balance(balance, tmp_path / "plot.png")
    assert plotted is True
    assert (tmp_path / "plot.png").is_file()


# --- split leakage -----------------------------------------------------------


def test_split_summary_detects_leakage(tmp_path):
    _build_episode(tmp_path / "ep_a", "ep_a")
    _build_episode(tmp_path / "ep_b", "ep_b")
    splits_path = tmp_path / "splits.yaml"
    splits_path.write_text(yaml.safe_dump({"train": ["ep_a", "ep_b"], "test": ["ep_a"]}), encoding="utf-8")
    result = split_summary(tmp_path, splits_path)
    assert result["has_leakage"] is True
    assert "ep_a" in result["leaked_episode_ids"]


def test_split_summary_no_leakage(tmp_path):
    _build_episode(tmp_path / "ep_a", "ep_a")
    _build_episode(tmp_path / "ep_b", "ep_b")
    splits_path = tmp_path / "splits.yaml"
    splits_path.write_text(yaml.safe_dump({"train": ["ep_a"], "test": ["ep_b"]}), encoding="utf-8")
    result = split_summary(tmp_path, splits_path)
    assert result["has_leakage"] is False
    assert result["splits"]["train"]["episodes"] == 1


def test_split_summary_missing_manifest_returns_empty_splits(tmp_path):
    _build_episode(tmp_path / "ep_a", "ep_a")
    result = split_summary(tmp_path, tmp_path / "does_not_exist.yaml")
    assert result["splits"] == {}
    assert result["has_leakage"] is False


# --- EDA must never mutate its inputs --------------------------------------------


def _file_hashes(directory: Path) -> dict[str, str]:
    return {
        str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(directory.rglob("*")) if p.is_file()
    }


def test_eda_functions_never_mutate_episode_directory(tmp_path):
    episode_dir = _build_episode(tmp_path / "ep1", "ep1", n_steps=4)
    before = _file_hashes(episode_dir)

    detect_action_schema(tmp_path)
    build_episode_table(tmp_path)
    from analysis.vla_eda import load_all_step_rows, all_episode_delta_ts, validate_rover_dataset
    load_all_step_rows(tmp_path)
    all_episode_delta_ts(tmp_path)
    validate_rover_dataset(tmp_path)

    after = _file_hashes(episode_dir)
    assert before == after


def test_real_fixture_builds_a_valid_episode_table():
    table = build_episode_table(SIMPLE_FIXTURE.parent)
    matching = [e for e in table if e["episode_id"] == "simple_rover_episode"]
    assert len(matching) == 1
    assert matching[0]["frame_count"] == 4
