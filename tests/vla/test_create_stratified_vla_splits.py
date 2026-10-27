"""scripts/create_stratified_vla_splits.py: split sizing, the cost
function, deterministic search, no-leakage/exactly-once assignment,
diagnostics output, and CLI error paths. No GPU needed.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "create_stratified_vla_splits.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("create_stratified_vla_splits", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses + postponed annotations need this registered first
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod():
    return _load_module()


def _episode(mod, episode_index, episode_id, *, reverse=0, stop=0, forward=0, negative=0, straight=0, positive=0):
    return mod.EpisodeStats(
        episode_index=episode_index, episode_id=episode_id,
        frame_count=reverse + stop + forward,
        reverse_count=reverse, stop_count=stop, forward_count=forward,
        negative_count=negative, straight_count=straight, positive_count=positive,
    )


# --- split sizing -------------------------------------------------------------------


def test_compute_split_sizes_matches_spec_example(mod):
    # 25 episodes, default 0.80/0.10/0.10 -> 20/2/3, exactly the spec's own example.
    sizes = mod.compute_split_sizes(25, 0.80, 0.10, 0.10)
    assert sizes == (20, 2, 3)


def test_compute_split_sizes_always_sums_to_total(mod):
    for n in (1, 2, 3, 7, 25, 100):
        sizes = mod.compute_split_sizes(n, 0.80, 0.10, 0.10)
        assert sum(sizes) == n


def test_compute_split_sizes_gives_nonzero_ratio_splits_at_least_one_when_possible(mod):
    train_n, val_n, test_n = mod.compute_split_sizes(10, 0.80, 0.10, 0.10)
    assert val_n >= 1
    assert test_n >= 1


def test_compute_split_sizes_tiny_dataset_does_not_crash(mod):
    for n in (1, 2, 3):
        sizes = mod.compute_split_sizes(n, 0.80, 0.10, 0.10)
        assert sum(sizes) == n
        assert all(s >= 0 for s in sizes)


def test_normalize_ratios_rejects_nonpositive_total(mod):
    with pytest.raises(ValueError):
        mod.normalize_ratios(0.0, 0.0, 0.0)


# --- aggregate --------------------------------------------------------------------


def test_aggregate_counts_and_percentages(mod):
    episodes = [_episode(mod, 0, "a", reverse=2, stop=1, forward=1, negative=1, straight=2, positive=1)]
    agg = mod.aggregate(episodes)
    assert agg["frame_count"] == 4
    assert agg["counts"]["reverse"] == 2
    assert agg["pct"]["reverse_pct"] == pytest.approx(50.0)


def test_aggregate_empty_list_gives_none_percentages_not_zero(mod):
    agg = mod.aggregate([])
    assert agg["frame_count"] == 0
    assert agg["pct"]["reverse_pct"] is None


# --- cost function prefers balance (Requirement: "objective prefers a balanced split") --


def test_split_cost_prefers_distribution_matching_overall(mod):
    # 10 episodes, half "all-reverse", half "all-forward" -- overall is 50/50.
    episodes = (
        [_episode(mod, i, f"rev_{i}", reverse=10) for i in range(5)]
        + [_episode(mod, i + 5, f"fwd_{i}", forward=10) for i in range(5)]
    )
    overall = mod.aggregate(episodes)
    ratios = {"train": 0.6, "validation": 0.2, "test": 0.2}

    balanced = {
        "train": episodes[0:3] + episodes[5:8],   # mix of both categories
        "validation": [episodes[3], episodes[8]],
        "test": [episodes[4], episodes[9]],
    }
    pathological = {
        "train": episodes[0:5] + episodes[5:7],   # mostly reverse
        "validation": [episodes[7]],               # all-forward only
        "test": [episodes[8], episodes[9]],         # all-forward only
    }

    balanced_cost = mod.split_cost(balanced, overall, ratios)
    pathological_cost = mod.split_cost(pathological, overall, ratios)
    assert balanced_cost < pathological_cost


def test_split_cost_penalizes_zero_category_episodes(mod):
    overall = mod.aggregate([_episode(mod, 0, "a", reverse=5, forward=5)])
    ratios = {"train": 1.0, "validation": 0.0, "test": 0.0}
    no_forward = {"train": [_episode(mod, 0, "a", reverse=10, forward=0)], "validation": [], "test": []}
    has_both = {"train": [_episode(mod, 0, "a", reverse=5, forward=5)], "validation": [], "test": []}
    assert mod.split_cost(no_forward, overall, ratios) > mod.split_cost(has_both, overall, ratios)


# --- deterministic search (no leakage, exactly-once, reproducible) -----------------


def _ten_episodes(mod):
    return [
        _episode(mod, i, f"ep_{i}", reverse=5 + i, stop=3, forward=2,
                negative=2 + i, straight=3, positive=5 - (i % 5))
        for i in range(10)
    ]


def test_search_assigns_every_episode_exactly_once_no_leakage(mod):
    episodes = _ten_episodes(mod)
    overall = mod.aggregate(episodes)
    ratios = mod.normalize_ratios(0.6, 0.2, 0.2)
    sizes = mod.compute_split_sizes(10, 0.6, 0.2, 0.2)
    groups, _ = mod.search_best_assignment(episodes, sizes, ratios, overall, mod.Thresholds(), seed=1, iterations=25)

    all_ids = [s.episode_id for eps in groups.values() for s in eps]
    assert sorted(all_ids) == sorted(s.episode_id for s in episodes)  # everyone assigned
    assert len(all_ids) == len(set(all_ids))  # no episode appears twice (no leakage)
    assert [len(groups[s]) for s in ("train", "validation", "test")] == list(sizes)


def test_search_is_deterministic_for_a_fixed_seed(mod):
    episodes = _ten_episodes(mod)
    overall = mod.aggregate(episodes)
    ratios = mod.normalize_ratios(0.6, 0.2, 0.2)
    sizes = mod.compute_split_sizes(10, 0.6, 0.2, 0.2)

    groups_a, cost_a = mod.search_best_assignment(episodes, sizes, ratios, overall, mod.Thresholds(), seed=7, iterations=50)
    groups_b, cost_b = mod.search_best_assignment(episodes, sizes, ratios, overall, mod.Thresholds(), seed=7, iterations=50)

    assert cost_a == cost_b
    assert {s.episode_id for s in groups_a["train"]} == {s.episode_id for s in groups_b["train"]}
    assert {s.episode_id for s in groups_a["test"]} == {s.episode_id for s in groups_b["test"]}


def test_search_different_seeds_can_produce_different_results(mod):
    episodes = _ten_episodes(mod)
    overall = mod.aggregate(episodes)
    ratios = mod.normalize_ratios(0.6, 0.2, 0.2)
    sizes = mod.compute_split_sizes(10, 0.6, 0.2, 0.2)

    groups_a, _ = mod.search_best_assignment(episodes, sizes, ratios, overall, mod.Thresholds(), seed=1, iterations=3)
    groups_b, _ = mod.search_best_assignment(episodes, sizes, ratios, overall, mod.Thresholds(), seed=999, iterations=3)
    # Not asserting they differ (they could coincidentally match) -- just that both are valid.
    for groups in (groups_a, groups_b):
        all_ids = [s.episode_id for eps in groups.values() for s in eps]
        assert len(all_ids) == len(set(all_ids)) == 10


# --- warnings -----------------------------------------------------------------------


def test_split_warnings_flags_zero_category(mod):
    overall = mod.aggregate([_episode(mod, 0, "a", reverse=5, positive=5, negative=5)])
    groups = {"train": [_episode(mod, 0, "a", reverse=10, positive=0, negative=5)], "validation": [], "test": []}
    warnings = mod.split_warnings(groups, overall)
    assert any("no positive_turn examples" in w for w in warnings["train"])


def test_split_warnings_flags_directional_imbalance(mod):
    overall = mod.aggregate([_episode(mod, 0, "a", positive=5, negative=5)])
    groups = {"train": [_episode(mod, 0, "a", positive=10, negative=1)], "validation": [], "test": []}
    warnings = mod.split_warnings(groups, overall)
    assert any("directional imbalance" in w for w in warnings["train"])


def test_split_warnings_empty_when_well_balanced(mod):
    overall = mod.aggregate([_episode(mod, 0, "a", reverse=5, stop=5, forward=5, negative=5, straight=5, positive=5)])
    groups = {"train": [_episode(mod, 0, "a", reverse=5, stop=5, forward=5, negative=5, straight=5, positive=5)],
             "validation": [], "test": []}
    warnings = mod.split_warnings(groups, overall)
    assert warnings["train"] == []


# --- malformed metadata / unsupported schema (shared with analyze_vla_action_distribution) --


def test_validate_action_schema_rejects_wheel_velocity(mod):
    from analysis.vla_action_distribution import UnsupportedActionSchemaError
    with pytest.raises(UnsupportedActionSchemaError):
        mod.validate_action_schema({"action_fields": ["left_wheel_velocity_mps", "right_wheel_velocity_mps"]})


# --- full pipeline against a real tiny LeRobot dataset -------------------------------


@pytest.fixture
def tiny_physical_dataset(tmp_path):
    from PIL import Image

    from vla.episode import save_episode
    from vla.lerobot_writer import build_lerobot_dataset
    from vla.schemas import CameraObservation, LegacyVelocityAction, PhysicalRoverState, RoverEpisode, RoverEpisodeMetadata, RoverObservation, RoverStep, RoverTask

    episodes_root = tmp_path / "episodes"
    episode_specs = [
        ("ep1", [(-0.6, -0.3)] * 6),
        ("ep2", [(0.6, 0.3)] * 6),
        ("ep3", [(0.0, 0.0)] * 6),
        ("ep4", [(-0.6, 0.3)] * 4 + [(0.6, -0.3)] * 2),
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
    report = build_lerobot_dataset(episode_dirs, repo_id="local/stratified_split_test", output_root=dataset_root)
    assert report.ok, report.errors
    return dataset_root


def test_compute_episode_stats_against_real_dataset(mod, tiny_physical_dataset):
    from vla.lerobot_writer import read_provenance

    provenance = read_provenance(tiny_physical_dataset)
    stats = mod.compute_episode_stats(tiny_physical_dataset, "local/stratified_split_test", provenance)
    assert len(stats) == 4
    by_id = {s.episode_id: s for s in stats}
    assert by_id["ep1"].reverse_count == 6
    assert by_id["ep2"].forward_count == 6
    assert by_id["ep3"].stop_count == 6


def test_cli_generates_yaml_and_diagnostics(mod, tiny_physical_dataset, tmp_path):
    output_path = tmp_path / "out" / "splits.yaml"
    old_argv = sys.argv
    try:
        sys.argv = ["create_stratified_vla_splits.py", "--dataset-root", str(tiny_physical_dataset),
                   "--repo-id", "local/stratified_split_test", "--output", str(output_path),
                   "--train-ratio", "0.5", "--validation-ratio", "0.25", "--test-ratio", "0.25",
                   "--seed", "42", "--search-iterations", "20"]
        exit_code = mod.main()
    finally:
        sys.argv = old_argv

    assert exit_code == 0
    assert output_path.is_file()
    diagnostics_path = output_path.with_name("splits_diagnostics.json")
    assert diagnostics_path.is_file()

    manifest = yaml.safe_load(output_path.read_text(encoding="utf-8"))
    all_ids = manifest["train"] + manifest["validation"] + manifest["test"]
    assert sorted(all_ids) == ["ep1", "ep2", "ep3", "ep4"]
    assert len(all_ids) == len(set(all_ids))

    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    assert diagnostics["seed"] == 42
    assert diagnostics["search_iterations"] == 20
    assert "optimization_score" in diagnostics
    for split in ("train", "validation", "test"):
        assert "episode_ids" in diagnostics["splits"][split]
        assert "pct_point_diff_from_overall" in diagnostics["splits"][split]


def test_cli_never_modifies_the_dataset(mod, tiny_physical_dataset, tmp_path):
    meta_path = tiny_physical_dataset / "rover_dataset_metadata.yaml"
    prov_path = tiny_physical_dataset / "rover_provenance.json"
    before_meta, before_prov = meta_path.read_bytes(), prov_path.read_bytes()

    old_argv = sys.argv
    try:
        sys.argv = ["create_stratified_vla_splits.py", "--dataset-root", str(tiny_physical_dataset),
                   "--repo-id", "local/stratified_split_test", "--output", str(tmp_path / "out.yaml"),
                   "--seed", "42", "--search-iterations", "5"]
        mod.main()
    finally:
        sys.argv = old_argv

    assert meta_path.read_bytes() == before_meta
    assert prov_path.read_bytes() == before_prov


def test_cli_rejects_unsupported_action_schema(mod, tiny_physical_dataset, tmp_path, capsys):
    meta_path = tiny_physical_dataset / "rover_dataset_metadata.yaml"
    raw = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    raw["action_fields"] = ["left_wheel_velocity_mps", "right_wheel_velocity_mps"]
    meta_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    old_argv = sys.argv
    try:
        sys.argv = ["create_stratified_vla_splits.py", "--dataset-root", str(tiny_physical_dataset),
                   "--repo-id", "local/stratified_split_test", "--output", str(tmp_path / "out.yaml")]
        exit_code = mod.main()
    finally:
        sys.argv = old_argv

    assert exit_code == 2
    assert "unsupported action_fields" in capsys.readouterr().out
