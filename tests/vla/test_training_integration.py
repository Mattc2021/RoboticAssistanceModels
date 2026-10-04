"""Real, expensive end-to-end test of src/vla/training.py: generate a tiny
demonstration dataset, build a real LeRobot dataset from it, split it, and
run a handful of real training steps + a checkpoint save/reload. Requires
GPU/internet/SmolVLA -- run explicitly with `pytest -m vla_integration`.
"""
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.vla_integration

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"


def _load_script_main(name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


@pytest.fixture(scope="module")
def tiny_lerobot_dataset(tmp_path_factory):
    from vla.lerobot_writer import build_lerobot_dataset

    root = tmp_path_factory.mktemp("training_integration")
    episodes_dir = root / "episodes"

    generate_main = _load_script_main("generate_vla_demonstrations")
    old_argv = sys.argv
    try:
        sys.argv = ["generate_vla_demonstrations.py", "--count", "6", "--seed", "1", "--output", str(episodes_dir)]
        assert generate_main() == 0
    finally:
        sys.argv = old_argv

    episode_dirs = sorted(p.parent for p in episodes_dir.glob("*/metadata.yaml"))
    dataset_root = root / "lerobot_ds"
    report = build_lerobot_dataset(episode_dirs, repo_id="local/train_integration", output_root=dataset_root)
    assert report.ok, report.errors

    splits_path = root / "splits.yaml"
    splits_path.write_text(yaml.safe_dump({
        "train": [d.name for d in episode_dirs[:4]],
        "validation": [d.name for d in episode_dirs[4:5]],
        "test": [d.name for d in episode_dirs[5:6]],
    }), encoding="utf-8")

    return dataset_root, splits_path


def test_real_training_run_and_checkpoint_reload(tiny_lerobot_dataset, tmp_path):
    from vla.training import TrainingConfig, train

    dataset_root, splits_path = tiny_lerobot_dataset
    output_dir = tmp_path / "training_run"

    config = TrainingConfig(
        dataset_root=dataset_root, splits_path=splits_path, output_dir=output_dir,
        seed=42, steps=4, batch_size=2, learning_rate=1e-5,
    )
    summary = train(config, repo_id="local/train_integration")
    assert summary.ok, summary.errors
    assert summary.steps == 4
    assert summary.train_episode_count == 4
    assert summary.checkpoint_dir is not None
    assert (output_dir / "training_log.csv").is_file()
    assert (output_dir / "training_config.yaml").is_file()
    assert (output_dir / "environment.json").is_file()

    # Fresh-process-style reload, same guarantee Day 6.0 established.
    from vla.config import load_vla_config, select_device
    from vla.policy import reload_policy_for_inference

    vla_config = load_vla_config()
    device, _ = select_device(vla_config)
    policy, preprocessor, _, load_time_s = reload_policy_for_inference(summary.checkpoint_dir, device)
    assert load_time_s > 0
    assert policy is not None


def test_offline_evaluation_on_held_out_split(tiny_lerobot_dataset, tmp_path):
    from vla.config import load_vla_config, select_device
    from vla.evaluation import evaluate_offline
    from vla.policy import reload_policy_for_inference
    from vla.training import TrainingConfig, episode_indices_for_split, train

    dataset_root, splits_path = tiny_lerobot_dataset
    output_dir = tmp_path / "training_run_2"
    config = TrainingConfig(
        dataset_root=dataset_root, splits_path=splits_path, output_dir=output_dir,
        seed=42, steps=2, batch_size=2, learning_rate=1e-5,
    )
    summary = train(config, repo_id="local/train_integration")
    assert summary.ok, summary.errors

    vla_config = load_vla_config()
    device, _ = select_device(vla_config)
    policy, preprocessor, _, _ = reload_policy_for_inference(summary.checkpoint_dir, device)

    test_indices = episode_indices_for_split(dataset_root, splits_path, "test")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dataset = LeRobotDataset("local/train_integration", root=dataset_root, episodes=test_indices)

    eval_summary, rows = evaluate_offline(policy, preprocessor, dataset, device, batch_size=4)
    assert eval_summary.ok
    assert eval_summary.num_frames == dataset.num_frames
    assert eval_summary.finite_action_rate == 1.0
    assert len(rows) == dataset.num_frames
