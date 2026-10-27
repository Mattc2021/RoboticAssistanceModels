"""scripts/analyze_vla_action_distribution.py: classification, aggregation,
imbalance diagnostics, train-vs-test comparison, and the full discovery ->
report pipeline. Uses a real tiny LeRobot dataset (via build_lerobot_dataset,
same pattern as test_lerobot_writer.py) only where actual action frames
need to be read back through LeRobotDataset -- everything else is tested
against plain synthetic dicts/files, no GPU needed anywhere.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "analyze_vla_action_distribution.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("analyze_vla_action_distribution", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses + postponed annotations need this registered first
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod():
    return _load_module()


def _frame(split, episode_index, episode_id, linear, angular, thresholds):
    return {
        "split": split, "episode_index": episode_index, "episode_id": episode_id,
        "linear_velocity_mps": linear, "angular_velocity_radps": angular,
        "linear_class": None, "angular_class": None,
    }


# --- classification ---------------------------------------------------------------


def test_classify_linear_reverse_stop_forward(mod):
    t = mod.Thresholds()
    assert mod.classify_linear(-0.06, t) == "reverse"
    assert mod.classify_linear(-0.05, t) == "stop"  # boundary included in stop
    assert mod.classify_linear(0.0, t) == "stop"
    assert mod.classify_linear(0.05, t) == "stop"
    assert mod.classify_linear(0.06, t) == "forward"


def test_classify_angular_negative_straight_positive(mod):
    t = mod.Thresholds()
    assert mod.classify_angular(-0.06, t) == "negative"  # right_turn
    assert mod.classify_angular(-0.05, t) == "straight"
    assert mod.classify_angular(0.0, t) == "straight"
    assert mod.classify_angular(0.05, t) == "straight"
    assert mod.classify_angular(0.06, t) == "positive"   # left_turn


def test_angular_convention_matches_schemas_py():
    """The convention this script uses (positive = left) must match the
    one actually documented in src/vla/schemas.py, not an assumption."""
    schemas_text = (ROOT / "src" / "vla" / "schemas.py").read_text(encoding="utf-8")
    assert "positive = counterclockwise/left" in schemas_text


# --- validate_action_schema -------------------------------------------------------


def test_validate_action_schema_accepts_body_space_action(mod):
    version = mod.validate_action_schema({"schema_version": "3.0", "action_fields": ["linear_velocity_mps", "angular_velocity_radps"]})
    assert version == "3.0"


def test_validate_action_schema_rejects_wheel_velocity_schema(mod):
    with pytest.raises(mod.UnsupportedActionSchemaError, match="unsupported action_fields"):
        mod.validate_action_schema({"schema_version": "2.0", "action_fields": ["left_wheel_velocity_mps", "right_wheel_velocity_mps"]})


def test_validate_action_schema_rejects_missing_action_fields(mod):
    with pytest.raises(mod.UnsupportedActionSchemaError):
        mod.validate_action_schema({"schema_version": "3.0"})


# --- split_stats / per_episode_stats (plain synthetic frames) ---------------------


def _make_frames(mod, specs):
    """specs: [(split, episode_index, episode_id, linear, angular), ...]"""
    t = mod.Thresholds()
    frames = []
    for split, ep_idx, ep_id, linear, angular in specs:
        frames.append({
            "split": split, "episode_index": ep_idx, "episode_id": ep_id,
            "linear_velocity_mps": linear, "angular_velocity_radps": angular,
            "linear_class": mod.classify_linear(linear, t), "angular_class": mod.classify_angular(angular, t),
        })
    return frames


def test_split_stats_counts_and_percentages(mod):
    frames = _make_frames(mod, [
        ("train", 0, "ep_a", -0.6, 0.0),   # reverse, straight
        ("train", 0, "ep_a", 0.0, 0.3),    # stop, positive (left)
        ("train", 0, "ep_a", 0.6, -0.3),   # forward, negative (right)
        ("train", 0, "ep_a", 0.0, 0.0),    # stop, straight
    ])
    stats = mod.split_stats(frames)
    assert stats["frame_count"] == 4
    assert stats["linear"]["reverse_count"] == 1
    assert stats["linear"]["stop_count"] == 2
    assert stats["linear"]["forward_count"] == 1
    assert stats["linear"]["stop_pct"] == pytest.approx(50.0)
    assert stats["angular"]["negative_turn_count"] == 1
    assert stats["angular"]["positive_turn_count"] == 1
    assert stats["angular"]["straight_count"] == 2
    assert stats["angular"]["mean"] == pytest.approx(0.0)


def test_split_stats_empty_category_handling(mod):
    """Zero frames anywhere in a category must report 0/None, never crash
    or fabricate a nonzero value."""
    stats = mod.split_stats([])
    assert stats["frame_count"] == 0
    assert stats["linear"]["reverse_pct"] is None
    assert stats["linear"]["mean"] is None
    assert stats["angular"]["negative_turn_count"] == 0


def test_per_episode_stats_groups_by_split_episode(mod):
    frames = _make_frames(mod, [
        ("train", 0, "ep_a", -0.6, 0.3),
        ("train", 0, "ep_a", -0.6, 0.3),
        ("train", 1, "ep_b", 0.6, -0.3),
        ("test", 0, "ep_c", 0.0, 0.0),
    ])
    rows = mod.per_episode_stats(frames)
    assert len(rows) == 3
    by_id = {r["episode_id"]: r for r in rows}
    assert by_id["ep_a"]["frame_count"] == 2
    assert by_id["ep_a"]["reverse_count"] == 2
    assert by_id["ep_a"]["positive_turn_count"] == 2
    assert by_id["ep_b"]["forward_count"] == 1
    assert by_id["ep_c"]["split"] == "test"
    # Exact columns requested by the spec.
    for col in ("split", "episode_index", "episode_id", "frame_count", "reverse_count", "stop_count",
               "forward_count", "negative_turn_count", "straight_turn_count", "positive_turn_count",
               "mean_linear_velocity", "mean_angular_velocity", "std_linear_velocity", "std_angular_velocity"):
        assert col in rows[0]


# --- imbalance diagnostics ---------------------------------------------------------


def test_directional_ratio_basic(mod):
    assert mod.directional_ratio(10, 40) == pytest.approx(4.0)
    assert mod.directional_ratio(0, 5) == pytest.approx(5.0)  # max(1, min) avoids divide-by-zero


def test_imbalance_warnings_flags_strong_imbalance(mod):
    frames = _make_frames(mod, [("test", 0, "e", 0.0, 0.3)] * 10 + [("test", 0, "e", 0.0, -0.3)] * 1)
    stats = mod.split_stats(frames)
    warnings = mod.imbalance_warnings(stats)
    assert any("STRONG" in w for w in warnings)


def test_imbalance_warnings_flags_moderate_imbalance(mod):
    frames = _make_frames(mod, [("test", 0, "e", 0.0, 0.3)] * 3 + [("test", 0, "e", 0.0, -0.3)] * 1)
    stats = mod.split_stats(frames)
    warnings = mod.imbalance_warnings(stats)
    assert any("MODERATE" in w for w in warnings)


def test_imbalance_warnings_no_flag_when_balanced(mod):
    frames = _make_frames(mod, [("test", 0, "e", 0.0, 0.3)] * 5 + [("test", 0, "e", 0.0, -0.3)] * 5)
    stats = mod.split_stats(frames)
    warnings = mod.imbalance_warnings(stats)
    assert not any("IMBALANCE" in w.upper() and ("STRONG" in w or "MODERATE" in w) for w in warnings)


def test_imbalance_warnings_handles_empty_split(mod):
    stats = mod.split_stats([])
    warnings = mod.imbalance_warnings(stats)
    assert warnings == ["no frames in this split -- cannot assess imbalance"]


# --- train-vs-test comparison -------------------------------------------------------


def test_compare_train_test_reports_pct_point_differences(mod):
    train_frames = _make_frames(mod, [("train", 0, "e", 0.0, 0.0)] * 8 + [("train", 0, "e", 0.6, 0.0)] * 2)
    test_frames = _make_frames(mod, [("test", 0, "e", 0.0, 0.0)] * 2 + [("test", 0, "e", 0.6, 0.0)] * 8)
    diffs = mod.compare_train_test(mod.split_stats(train_frames), mod.split_stats(test_frames))
    assert diffs["stop_pct_point_diff"] == pytest.approx(60.0)
    assert diffs["forward_pct_point_diff"] == pytest.approx(60.0)


def test_compare_train_test_returns_none_when_a_percentage_is_unavailable(mod):
    diffs = mod.compare_train_test(mod.split_stats([]), mod.split_stats(_make_frames(mod, [("test", 0, "e", 0.0, 0.0)])))
    assert diffs["stop_pct_point_diff"] is None  # never fabricated as 0.0


# --- split discovery (no LeRobotDataset needed -- provenance + splits.yaml only) ----


def test_discover_split_episode_indices_absent_split_is_empty_not_an_error(mod, tmp_path):
    dataset_root = tmp_path / "ds"
    dataset_root.mkdir()
    (dataset_root / "rover_provenance.json").write_text(json.dumps({"0": {"episode_id": "a"}}), encoding="utf-8")
    splits_path = tmp_path / "splits.yaml"
    splits_path.write_text(yaml.safe_dump({"train": ["a"]}), encoding="utf-8")  # no validation/test keys at all

    result = mod.discover_split_episode_indices(dataset_root, splits_path)
    assert result["train"] == [0]
    assert result["validation"] == []
    assert result["test"] == []


def test_discover_split_episode_indices_raises_for_a_real_data_integrity_problem(mod, tmp_path):
    dataset_root = tmp_path / "ds"
    dataset_root.mkdir()
    (dataset_root / "rover_provenance.json").write_text(json.dumps({"0": {"episode_id": "a"}}), encoding="utf-8")
    splits_path = tmp_path / "splits.yaml"
    # "train" key IS present, but references an episode_id the provenance doesn't have.
    splits_path.write_text(yaml.safe_dump({"train": ["a", "does_not_exist"]}), encoding="utf-8")

    with pytest.raises(ValueError, match="not present in the dataset"):
        mod.discover_split_episode_indices(dataset_root, splits_path)


# --- full pipeline against a real tiny LeRobot dataset -------------------------------


@pytest.fixture
def tiny_physical_dataset(tmp_path):
    """A real, tiny LeRobotDataset with known action values, built the same
    way test_lerobot_writer.py does -- so load_action_frames (which reads
    through LeRobotDataset.hf_dataset) has something real to read."""
    from PIL import Image

    from vla.episode import save_episode
    from vla.lerobot_writer import build_lerobot_dataset
    from vla.schemas import CameraObservation, LegacyVelocityAction, PhysicalRoverState, RoverEpisode, RoverEpisodeMetadata, RoverObservation, RoverStep, RoverTask

    episodes_root = tmp_path / "episodes"
    # Episode 1: clearly reverse + right_turn dominant.
    episode_specs = [
        ("ep1", [(-0.6, -0.3)] * 4 + [(0.0, 0.0)] * 1),
        # Episode 2: clearly forward + left_turn dominant.
        ("ep2", [(0.6, 0.3)] * 3),
    ]
    episode_dirs = []
    for episode_id, action_values in episode_specs:
        episode_dir = episodes_root / episode_id
        steps = []
        for i, (linear, angular) in enumerate(action_values):
            t = i * 0.1
            front_left_path = f"front_left/frame_{i}.png"
            (episode_dir / "front_left").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 6), (10, 10, 10)).save(episode_dir / front_left_path)
            state = PhysicalRoverState(left_encoder_count=0.0, right_encoder_count=0.0, left_position_turns=0.0,
                                       right_position_turns=0.0, left_velocity_turns_s=0.0, right_velocity_turns_s=0.0)
            obs = RoverObservation(timestamp_s=t, front_left=CameraObservation(image_path=front_left_path, timestamp_s=t), state=state)
            action = LegacyVelocityAction(linear_velocity_mps=linear, angular_velocity_radps=angular)
            steps.append(RoverStep(observation=obs, action=action))
        metadata = RoverEpisodeMetadata(episode_id=episode_id, source="teleop", schema_version="3.0")
        episode = RoverEpisode(episode_id=episode_id, task=RoverTask(instruction="find it"), steps=steps, metadata=metadata)
        save_episode(episode, episode_dir)
        episode_dirs.append(episode_dir)

    dataset_root = tmp_path / "lerobot_ds"
    report = build_lerobot_dataset(episode_dirs, repo_id="local/action_dist_test", output_root=dataset_root)
    assert report.ok, report.errors

    splits_path = tmp_path / "splits.yaml"
    splits_path.write_text(yaml.safe_dump({"train": ["ep1"], "validation": [], "test": ["ep2"]}), encoding="utf-8")

    return dataset_root, splits_path


def test_load_action_frames_reads_real_dataset_and_assigns_splits(mod, tiny_physical_dataset):
    from vla.lerobot_writer import read_provenance

    dataset_root, splits_path = tiny_physical_dataset
    provenance = read_provenance(dataset_root)
    frames = mod.load_action_frames(dataset_root, "local/action_dist_test", splits_path, provenance)

    assert len(frames) == 8  # 5 (ep1) + 3 (ep2)
    train_frames = [f for f in frames if f["split"] == "train"]
    test_frames = [f for f in frames if f["split"] == "test"]
    assert len(train_frames) == 5
    assert len(test_frames) == 3
    assert all(f["linear_class"] == "forward" for f in test_frames)
    assert all(f["angular_class"] == "positive" for f in test_frames)


def test_cli_generates_csv_json_and_report(mod, tiny_physical_dataset, tmp_path):
    dataset_root, splits_path = tiny_physical_dataset
    output_dir = tmp_path / "out"

    old_argv = sys.argv
    try:
        sys.argv = ["analyze_vla_action_distribution.py", "--dataset-root", str(dataset_root),
                   "--splits", str(splits_path), "--repo-id", "local/action_dist_test",
                   "--output", str(output_dir)]
        exit_code = mod.main()
    finally:
        sys.argv = old_argv

    assert exit_code == 0
    assert (output_dir / "action_distribution_summary.json").is_file()
    assert (output_dir / "action_distribution_by_episode.csv").is_file()
    assert (output_dir / "action_distribution_report.html").is_file()
    for name, _ in mod.PLOT_BUILDERS_FRAMES + mod.PLOT_BUILDERS_HIST + mod.PLOT_BUILDERS_EPISODE:
        assert (output_dir / f"action_distribution_{name}.html").is_file()

    summary = json.loads((output_dir / "action_distribution_summary.json").read_text(encoding="utf-8"))
    assert summary["schema_version"] == "3.0"
    assert summary["by_split"]["train"]["frame_count"] == 5
    assert summary["by_split"]["test"]["frame_count"] == 3
    assert summary["by_split"]["validation"]["frame_count"] == 0


def test_cli_rejects_malformed_metadata(mod, tiny_physical_dataset, tmp_path, capsys):
    dataset_root, splits_path = tiny_physical_dataset
    (dataset_root / "rover_dataset_metadata.yaml").write_text("not: valid: yaml: at: all:::", encoding="utf-8")

    old_argv = sys.argv
    try:
        sys.argv = ["analyze_vla_action_distribution.py", "--dataset-root", str(dataset_root),
                   "--splits", str(splits_path), "--repo-id", "local/action_dist_test",
                   "--output", str(tmp_path / "out")]
        exit_code = mod.main()
    finally:
        sys.argv = old_argv

    assert exit_code == 2
    assert "CONFIGURATION ERROR" in capsys.readouterr().out


def test_cli_rejects_unsupported_action_schema(mod, tiny_physical_dataset, tmp_path, capsys):
    dataset_root, splits_path = tiny_physical_dataset
    meta_path = dataset_root / "rover_dataset_metadata.yaml"
    raw = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    raw["action_fields"] = ["left_wheel_velocity_mps", "right_wheel_velocity_mps"]
    meta_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    old_argv = sys.argv
    try:
        sys.argv = ["analyze_vla_action_distribution.py", "--dataset-root", str(dataset_root),
                   "--splits", str(splits_path), "--repo-id", "local/action_dist_test",
                   "--output", str(tmp_path / "out")]
        exit_code = mod.main()
    finally:
        sys.argv = old_argv

    assert exit_code == 2
    assert "unsupported action_fields" in capsys.readouterr().out


def test_cli_never_modifies_dataset_or_splits(mod, tiny_physical_dataset, tmp_path):
    dataset_root, splits_path = tiny_physical_dataset
    meta_path = dataset_root / "rover_dataset_metadata.yaml"
    before_meta = meta_path.read_bytes()
    before_splits = splits_path.read_bytes()

    old_argv = sys.argv
    try:
        sys.argv = ["analyze_vla_action_distribution.py", "--dataset-root", str(dataset_root),
                   "--splits", str(splits_path), "--repo-id", "local/action_dist_test",
                   "--output", str(tmp_path / "out")]
        mod.main()
    finally:
        sys.argv = old_argv

    assert meta_path.read_bytes() == before_meta
    assert splits_path.read_bytes() == before_splits
