"""Tests for scripts/analyze_control_pipeline.py's pure-Python logic (CSV
parsing, matching, correlation, padding math, verdict construction). Part B's
real GPU/SmolVLA stochasticity/offset tests are covered by one
`vla_integration`-marked end-to-end CLI test at the bottom.
"""
import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "analyze_control_pipeline.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("analyze_control_pipeline", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


acp = _load_module()


def _write_episode(root: Path, episode_id: str, *, instruction: str, commands: list[tuple], telemetry: list[tuple]) -> Path:
    """commands: list of (timestamp_s, linear_velocity_mps, angular_velocity_radps).
    telemetry: list of (timestamp_s, left_velocity_turns_s, right_velocity_turns_s)."""
    ep_dir = root / episode_id
    ep_dir.mkdir(parents=True)
    (ep_dir / "metadata.yaml").write_text(yaml.safe_dump({
        "episode_id": episode_id, "session_id": "session_test", "instruction": instruction,
        "object_category": "Test", "environment_id": "Lab",
    }), encoding="utf-8")
    with (ep_dir / "commands.csv").open("w", encoding="utf-8") as f:
        f.write("timestamp_s,kind,linear_velocity_mps,angular_velocity_radps\n")
        for ts, lv, av in commands:
            f.write(f"{ts},operator_requested,{lv},{av}\n")
    with (ep_dir / "telemetry.csv").open("w", encoding="utf-8") as f:
        f.write("timestamp_s,left_encoder_count,right_encoder_count,left_position_turns,right_position_turns,left_velocity_turns_s,right_velocity_turns_s\n")
        for ts, lw, rw in telemetry:
            f.write(f"{ts},0,0,0.0,0.0,{lw},{rw}\n")
    return ep_dir


# --- discovery / loading -----------------------------------------------------


def test_discover_episode_dirs_finds_nested_session_episodes(tmp_path):
    session_dir = tmp_path / "session_20260101_000000"
    _write_episode(session_dir / "episodes", "session_20260101_000000_ep001",
                    instruction="go", commands=[(0.0, 0.0, 0.0)], telemetry=[(0.0, 0.0, 0.0)])
    dirs = acp.discover_episode_dirs(tmp_path)
    assert len(dirs) == 1
    assert dirs[0].name == "session_20260101_000000_ep001"


def test_load_episode_commands_sorted_and_typed(tmp_path):
    ep_dir = _write_episode(tmp_path, "ep", instruction="x",
                             commands=[(1.0, 0.3, 0.0), (0.0, -0.1, 0.1)], telemetry=[])
    commands = acp.load_episode_commands(ep_dir)
    assert [c["timestamp_s"] for c in commands] == [0.0, 1.0]
    assert commands[0]["linear_velocity_mps"] == -0.1


def test_load_episode_metadata_missing_file_returns_empty_dict(tmp_path):
    assert acp.load_episode_metadata(tmp_path / "nonexistent") == {}


# --- matching ----------------------------------------------------------------


def test_match_commands_to_telemetry_within_tolerance(tmp_path):
    commands = [{"timestamp_s": 0.0, "linear_velocity_mps": 0.1, "angular_velocity_radps": 0.0}]
    telemetry = [{"timestamp_s": 0.05, "left_velocity_turns_s": 1.0, "right_velocity_turns_s": 1.0}]
    pairs = acp.match_commands_to_telemetry(commands, telemetry, tolerance_s=0.1)
    assert len(pairs) == 1


def test_match_commands_to_telemetry_beyond_tolerance_unmatched():
    commands = [{"timestamp_s": 0.0, "linear_velocity_mps": 0.1, "angular_velocity_radps": 0.0}]
    telemetry = [{"timestamp_s": 5.0, "left_velocity_turns_s": 1.0, "right_velocity_turns_s": 1.0}]
    pairs = acp.match_commands_to_telemetry(commands, telemetry, tolerance_s=0.1)
    assert len(pairs) == 0


# --- per-episode analysis -----------------------------------------------------


def test_analyze_episode_classifies_and_correlates(tmp_path):
    # Straight driving, increasing command magnitude; left wheel tracks command sign,
    # right wheel mirrors it (opposite sign) -- the expected real-world pattern.
    commands = [(float(i), 0.1 * i, 0.0) for i in range(1, 6)]
    telemetry = [(float(i), 2.0 * i, -2.0 * i) for i in range(1, 6)]
    ep_dir = _write_episode(tmp_path, "ep_straight", instruction="find the object", commands=commands, telemetry=telemetry)
    row, pairs = acp.analyze_episode(ep_dir)
    assert row["command_count"] == 5
    assert row["forward_count"] == 5  # all commands are > 0.05
    assert row["corr_linear_velocity_vs_left_wheel_turns_s"] == pytest.approx(1.0, abs=1e-6)
    assert row["corr_linear_velocity_vs_right_wheel_turns_s"] == pytest.approx(-1.0, abs=1e-6)
    assert len(pairs) == 5


def test_analyze_episode_all_reverse_when_commands_negative(tmp_path):
    commands = [(float(i), -0.3, 0.0) for i in range(5)]
    ep_dir = _write_episode(tmp_path, "ep_rev", instruction="find the object", commands=commands, telemetry=[])
    row, _ = acp.analyze_episode(ep_dir)
    assert row["reverse_count"] == 5
    assert row["forward_count"] == 0


# --- pooled statistics / mirrored-wheel detection -----------------------------


def test_pooled_wheel_statistics_detects_opposite_sign_mirroring():
    pairs = [
        ({"linear_velocity_mps": 0.1 * i, "angular_velocity_radps": 0.0},
         {"left_velocity_turns_s": 1.0 * i, "right_velocity_turns_s": -1.0 * i})
        for i in range(1, 6)
    ]
    pooled = acp.pooled_wheel_statistics(pairs)
    assert pooled["pooled_fraction_left_right_opposite_raw_sign_straight_driving"] == 1.0
    assert pooled["pooled_corr_linear_vs_left_wheel"] == pytest.approx(1.0, abs=1e-6)
    assert pooled["pooled_corr_linear_vs_right_wheel"] == pytest.approx(-1.0, abs=1e-6)


def test_pooled_wheel_statistics_empty_input_returns_none_correlations():
    pooled = acp.pooled_wheel_statistics([])
    assert pooled["straight_driving_pairs_pooled"] == 0
    assert pooled["pooled_corr_linear_vs_left_wheel"] is None
    assert pooled["pooled_fraction_left_right_opposite_raw_sign_straight_driving"] is None


# --- verdict construction -----------------------------------------------------


def _pooled_stub():
    return {
        "straight_driving_pairs_pooled": 10, "pooled_corr_linear_vs_left_wheel": 0.6,
        "pooled_corr_linear_vs_right_wheel": -0.6, "pooled_fraction_left_right_opposite_raw_sign_straight_driving": 0.95,
        "turn_in_place_pairs_pooled": 10, "pooled_corr_angular_vs_left_wheel": -0.5, "pooled_corr_angular_vs_right_wheel": 0.4,
    }


def test_linear_sign_verdict_always_inconclusive_without_ground_truth():
    rows = [{"episode_id": "ep1", "instruction": "find the object", "command_count": 10, "reverse_count": 10,
             "corr_linear_velocity_vs_left_wheel_turns_s": 0.6, "corr_linear_velocity_vs_right_wheel_turns_s": -0.6}]
    overall = {"reverse_pct": 100.0, "stop_pct": 0.0, "forward_pct": 0.0, "command_count": 10}
    verdict = acp.determine_linear_sign_verdict(rows, overall, _pooled_stub())
    assert verdict["verdict"] == "INCONCLUSIVE"
    assert verdict["suspicious_episode_count"] == 1
    assert "ep1" in verdict["suspicious_episode_ids"]


def test_linear_sign_verdict_does_not_flag_episode_with_reverse_language():
    rows = [{"episode_id": "ep2", "instruction": "back away from the shelf", "command_count": 10, "reverse_count": 10,
             "corr_linear_velocity_vs_left_wheel_turns_s": 0.6, "corr_linear_velocity_vs_right_wheel_turns_s": -0.6}]
    overall = {"reverse_pct": 100.0, "stop_pct": 0.0, "forward_pct": 0.0, "command_count": 10}
    verdict = acp.determine_linear_sign_verdict(rows, overall, _pooled_stub())
    assert verdict["suspicious_episode_count"] == 0


def test_angular_sign_verdict_too_few_pairs_is_inconclusive_with_reason():
    pooled = _pooled_stub()
    pooled["turn_in_place_pairs_pooled"] = 2
    verdict = acp.determine_angular_sign_verdict([], {}, pooled)
    assert verdict["verdict"] == "INCONCLUSIVE"
    assert any("Too few" in r for r in verdict["reasoning"])


# --- command/wheel bucket table -----------------------------------------------


def test_build_command_wheel_bucket_table_buckets_by_sign_and_magnitude():
    pairs = [
        ({"linear_velocity_mps": 0.5}, {"left_velocity_turns_s": 10.0, "right_velocity_turns_s": -10.0}),
        ({"linear_velocity_mps": -0.5}, {"left_velocity_turns_s": -10.0, "right_velocity_turns_s": 10.0}),
        ({"linear_velocity_mps": 0.0}, {"left_velocity_turns_s": 0.0, "right_velocity_turns_s": 0.0}),
    ]
    rows = acp.build_command_wheel_bucket_table(pairs)
    by_label = {r["command_bucket"]: r for r in rows}
    assert by_label["strong_positive (linear > 0.3)"]["n"] == 1
    assert by_label["strong_negative (linear < -0.3)"]["n"] == 1
    assert by_label["near_zero (|linear| <= 0.05)"]["n"] == 1


# --- padding mask key check (real installed lerobot package, no GPU needed) --


def test_verify_padding_key_mismatch_against_real_lerobot_install():
    result = acp.verify_padding_key_mismatch()
    assert result["dataset_produces_key_for_action"] == "action_is_pad"
    assert result["model_looks_up_key"] == "actions_id_pad"
    assert result["mismatch_confirmed"] is True


# --- padding quantification (pure arithmetic, no dataset/GPU needed) ---------


class _FakeMeta:
    def __init__(self, episode_bounds):
        self.total_episodes = len(episode_bounds)
        self.episodes = [{"dataset_from_index": a, "dataset_to_index": b} for a, b in episode_bounds]


def test_compute_padding_stats_matches_hand_computed_example():
    # One 5-frame episode, chunk deltas [0, 1, 2] (chunk_size=3):
    # valid counts by hand: [3, 3, 3, 2, 1]
    meta = _FakeMeta([(0, 5)])
    overall, per_episode = acp.compute_padding_stats(meta, [0, 1, 2])
    assert per_episode[0]["frame_count"] == 5
    assert per_episode[0]["min_valid_actions"] == 1
    assert per_episode[0]["max_valid_actions"] == 3
    assert overall["total_samples"] == 5
    assert overall["pct_samples_eq_50"] == pytest.approx(60.0)  # 3/5 frames reach full chunk_size=3
    assert overall["pct_samples_supporting_horizon_5"] == 0.0  # chunk_size is only 3, never reaches 5


def test_compute_padding_stats_two_episodes_independent_bounds():
    meta = _FakeMeta([(0, 3), (3, 6)])
    overall, per_episode = acp.compute_padding_stats(meta, [0, 1])
    assert len(per_episode) == 2
    assert overall["total_samples"] == 6
    # Last frame of each 3-frame episode (abs_idx=2 and abs_idx=5) only has 1 valid action (delta=0);
    # delta=1 would cross into the next episode's bounds or past the dataset end.
    assert overall["pct_samples_lt_10"] == 100.0  # chunk_size here is only 2, always < 10


# --- real end-to-end GPU test (Part B) ---------------------------------------


@pytest.mark.vla_integration
def test_full_cli_against_real_checkpoint_and_dataset(tmp_path):
    """Runs the actual script end to end against the real checkpoint/dataset
    this diagnostic was built for, with a small frame/repeat count to keep it
    fast. Confirms every declared output file is produced and the padding
    mismatch is detected against the real installed lerobot package."""
    dataset_root = Path("datasets/custom/vla/lerobot/full_episode_v1_success")
    checkpoint = Path("outputs/vla/training/full_episode_v1_stratified_2500/checkpoint")
    splits = Path("datasets/custom/vla/splits/full_episode_v1_stratified.yaml")
    if not dataset_root.is_dir() or not checkpoint.is_dir():
        pytest.skip("real rover dataset/checkpoint not present in this environment")

    output = tmp_path / "control_pipeline_diagnostic"
    argv = [
        "analyze_control_pipeline.py",
        "--raw-teleop-root", "datasets/raw/teleop",
        "--dataset-root", str(dataset_root),
        "--checkpoint", str(checkpoint),
        "--splits", str(splits),
        "--output", str(output),
        "--n-held-out-frames", "2",
        "--n-repeats", "3",
    ]
    old_argv = sys.argv
    sys.argv = argv
    try:
        rc = acp.main()
    finally:
        sys.argv = old_argv

    assert rc == 0
    for name in ("summary.json", "linear_sign_analysis.csv", "chunk_padding_analysis.csv",
                 "stochasticity_analysis.csv", "chunk_offset_metrics.csv", "report.html"):
        assert (output / name).is_file(), f"missing output file: {name}"

    import json
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["part_b"]["padding_key_check"]["mismatch_confirmed"] is True
    assert summary["verdicts"]["ACTION_PADDING"] in ("MASK MISMATCH", "HIGH PADDING RATE")
