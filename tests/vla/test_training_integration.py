"""Real, expensive end-to-end test of src/vla/training.py: build a tiny
LeRobot dataset from copies of the synthetic fixture episode, split it, and
run a handful of real training steps + a checkpoint save/reload. Requires
GPU/internet/SmolVLA -- run explicitly with `pytest -m vla_integration`.
"""
import shutil
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.vla_integration

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "simple_rover_episode"


def _copy_fixture_episodes(root: Path, count: int) -> list[Path]:
    dirs = []
    for i in range(count):
        episode_id = f"fixture_copy_{i:03d}"
        dst = root / episode_id
        shutil.copytree(FIXTURE_DIR, dst)
        meta_path = dst / "metadata.yaml"
        raw = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
        raw["episode_id"] = episode_id
        raw["metadata"]["episode_id"] = episode_id
        meta_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        dirs.append(dst)
    return dirs


@pytest.fixture(scope="module")
def tiny_lerobot_dataset(tmp_path_factory):
    from vla.lerobot_writer import build_lerobot_dataset

    root = tmp_path_factory.mktemp("training_integration")
    episode_dirs = _copy_fixture_episodes(root / "episodes", count=6)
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
    from vla.training import TRAINING_LOG_FIELDS, TrainingConfig, train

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

    # Real CSV header/row shape from a real run -- not just existence.
    log_lines = (output_dir / "training_log.csv").read_text(encoding="utf-8").splitlines()
    assert log_lines[0] == ",".join(TRAINING_LOG_FIELDS)
    assert len(log_lines) == 1 + summary.steps
    first_row = log_lines[1].split(",")
    assert len(first_row) == len(TRAINING_LOG_FIELDS)
    assert first_row[0] == "0"

    # The three separate timing summaries are all populated from a real run.
    assert summary.median_step_latency_ms is not None and summary.median_step_latency_ms > 0
    assert summary.median_batch_latency_ms is not None and summary.median_batch_latency_ms > 0
    assert summary.median_total_step_latency_ms is not None and summary.median_total_step_latency_ms > 0
    # total >= train compute alone, since total also includes batch loading.
    assert summary.median_total_step_latency_ms >= summary.median_step_latency_ms

    # Fresh-process-style reload, same guarantee Day 6.0 established.
    from vla.config import load_vla_config, select_device
    from vla.policy import reload_policy_for_inference

    vla_config = load_vla_config()
    device, _ = select_device(vla_config)
    policy, preprocessor, postprocessor, load_time_s = reload_policy_for_inference(summary.checkpoint_dir, device)
    assert load_time_s > 0
    assert policy is not None

    # Real normalization-mismatch regression check: the saved/reloaded processors must carry
    # THIS dataset's own stats under the plain "action"/"observation.state" keys _apply_transform
    # looks up by -- never left as the pretrained checkpoint's inert, dataset-name-prefixed
    # buffers (e.g. "so100.buffer.action"), which make normalization a silent no-op.
    normalizer_step = next(s for s in preprocessor.steps if type(s).__name__ == "NormalizerProcessorStep")
    unnormalizer_step = next(s for s in postprocessor.steps if type(s).__name__ == "UnnormalizerProcessorStep")
    assert "action" in normalizer_step._tensor_stats
    assert "observation.state" in normalizer_step._tensor_stats
    assert "action" in unnormalizer_step._tensor_stats
    assert not any(k.startswith("so100") for k in normalizer_step._tensor_stats)
    assert not any(k.startswith("so100") for k in unnormalizer_step._tensor_stats)

    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    ds_meta = LeRobotDatasetMetadata("local/train_integration", root=dataset_root)
    import torch

    assert torch.allclose(
        normalizer_step._tensor_stats["action"]["mean"],
        torch.as_tensor(ds_meta.stats["action"]["mean"], dtype=torch.float32),
    )
    assert torch.allclose(
        normalizer_step._tensor_stats["action"]["std"],
        torch.as_tensor(ds_meta.stats["action"]["std"], dtype=torch.float32),
    )

    # Round trip: normalize then unnormalize must reproduce the original raw action (the
    # concrete check that the preprocessor/postprocessor pair is a true inverse pair now that
    # it is seeded with real stats, not an accidental identity no-op).
    for raw in ([0.0, 0.0], [-0.3, 0.0], [-0.3, -1.0], [-0.3, 1.0], [0.0, -2.0], [0.0, 2.0]):
        raw_t = torch.tensor(raw, dtype=torch.float32)
        normalized = normalizer_step._normalize_action(raw_t.clone(), inverse=False)
        recovered = unnormalizer_step._normalize_action(normalized.clone(), inverse=True)
        assert torch.allclose(recovered, raw_t, atol=1e-4), (raw, normalized, recovered)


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
    policy, preprocessor, postprocessor, _ = reload_policy_for_inference(summary.checkpoint_dir, device)

    test_indices = episode_indices_for_split(dataset_root, splits_path, "test")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dataset = LeRobotDataset("local/train_integration", root=dataset_root, episodes=test_indices)

    eval_summary, rows = evaluate_offline(
        policy, preprocessor, dataset, device, postprocessor=postprocessor, batch_size=4,
    )
    assert eval_summary.ok
    assert eval_summary.num_frames == dataset.num_frames
    assert eval_summary.finite_action_rate == 1.0
    assert len(rows) == dataset.num_frames
