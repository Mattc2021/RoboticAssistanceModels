"""Real, expensive end-to-end test of src/vla/training.py: build a tiny
LeRobot dataset from copies of the synthetic fixture episode, split it, and
run a handful of real training steps + a checkpoint save/reload. Requires
GPU/internet/SmolVLA -- run explicitly with `pytest -m vla_integration`.
"""
import json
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


def test_short_action_horizon_training_and_reload_preserves_chunk_size(tiny_lerobot_dataset, tmp_path):
    """Real GPU run of the next experiment's exact configuration: chunk_size=10,
    n_action_steps=10 (vs. the 50/50 default), with the action-padding-mask
    alias active and action_horizon_diagnostics.json written. Also covers
    Part 7 item 10: checkpoint save/reload must preserve chunk_size/n_action_steps."""
    from vla.training import TrainingConfig, train

    dataset_root, splits_path = tiny_lerobot_dataset
    output_dir = tmp_path / "training_run_short_horizon"

    config = TrainingConfig(
        dataset_root=dataset_root, splits_path=splits_path, output_dir=output_dir,
        seed=42, steps=4, batch_size=2, learning_rate=1e-5,
        chunk_size=10, n_action_steps=10,
    )
    summary = train(config, repo_id="local/train_integration")
    assert summary.ok, summary.errors
    assert summary.chunk_size == 10
    assert summary.n_action_steps == 10

    # Part 1.2: saved in training_config.yaml and summary.json.
    training_config_yaml = yaml.safe_load((output_dir / "training_config.yaml").read_text(encoding="utf-8"))
    assert training_config_yaml["chunk_size"] == 10
    assert training_config_yaml["n_action_steps"] == 10

    # Part 4: horizon diagnostics written, scoped to chunk_size=10, never failing training
    # merely because this tiny fixture's short episodes are heavily padded at chunk_size=10.
    diagnostics_path = output_dir / "action_horizon_diagnostics.json"
    assert diagnostics_path.is_file()
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    assert diagnostics["chunk_size"] == 10
    assert diagnostics["total_samples"] > 0

    # Part 7 item 10: fresh-process-style reload preserves chunk_size/n_action_steps.
    from vla.config import load_vla_config, select_device
    from vla.policy import reload_policy_for_inference

    vla_config = load_vla_config()
    device, _ = select_device(vla_config)
    policy, _, _, _ = reload_policy_for_inference(summary.checkpoint_dir, device)
    assert policy.config.chunk_size == 10
    assert policy.config.n_action_steps == 10


def test_fixed_noise_evaluation_is_deterministic_on_real_checkpoint(tiny_lerobot_dataset, tmp_path):
    """Real GPU confirmation of Part 5: same checkpoint + same input + same
    noise seed must reproduce identical predictions; a different seed need not."""
    from vla.config import load_vla_config, select_device
    from vla.evaluation import evaluate_offline
    from vla.policy import reload_policy_for_inference
    from vla.training import TrainingConfig, episode_indices_for_split, train

    dataset_root, splits_path = tiny_lerobot_dataset
    output_dir = tmp_path / "training_run_for_noise_eval"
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

    _, rows_a = evaluate_offline(
        policy, preprocessor, dataset, device, postprocessor=postprocessor, batch_size=4,
        noise_mode="fixed", noise_seed=123,
    )
    _, rows_b = evaluate_offline(
        policy, preprocessor, dataset, device, postprocessor=postprocessor, batch_size=4,
        noise_mode="fixed", noise_seed=123,
    )
    assert rows_a == rows_b

    _, rows_different_seed = evaluate_offline(
        policy, preprocessor, dataset, device, postprocessor=postprocessor, batch_size=4,
        noise_mode="fixed", noise_seed=999,
    )
    assert rows_a != rows_different_seed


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


def test_true_resume_continues_optimizer_and_global_step(tiny_lerobot_dataset, tmp_path):
    """Part 4's real-GPU proof: a SECOND, separate train() call with resume_from must
    restore real optimizer state and continue the global step count, not restart at 0."""
    from vla.training import TRAINING_STATE_FILENAME, TrainingConfig, load_training_state, train

    dataset_root, splits_path = tiny_lerobot_dataset
    stage_a_dir = tmp_path / "resume_stage_a"
    config_a = TrainingConfig(
        dataset_root=dataset_root, splits_path=splits_path, output_dir=stage_a_dir,
        seed=42, steps=4, batch_size=2, learning_rate=1e-5,
        chunk_size=10, n_action_steps=10, optimizer_preset="smolvla",
    )
    summary_a = train(config_a, repo_id="local/train_integration")
    assert summary_a.ok, summary_a.errors
    assert summary_a.resume_mode == "fresh"
    assert summary_a.start_step == 0
    assert summary_a.steps == 4

    checkpoint_a = Path(summary_a.checkpoint_dir)
    state_path = checkpoint_a / TRAINING_STATE_FILENAME
    assert state_path.is_file()
    state_a = load_training_state(state_path)
    assert state_a["global_step"] == 4
    # Real optimizer state captured, not an empty dict -- Adam tracks per-param state.
    assert len(state_a["optimizer_state_dict"]["state"]) > 0

    stage_b_dir = tmp_path / "resume_stage_b"
    config_b = TrainingConfig(
        dataset_root=dataset_root, splits_path=splits_path, output_dir=stage_b_dir,
        seed=42, steps=8, batch_size=2, learning_rate=1e-5,
        chunk_size=10, n_action_steps=10, optimizer_preset="smolvla",
        resume_from=checkpoint_a,
    )
    summary_b = train(config_b, repo_id="local/train_integration")
    assert summary_b.ok, summary_b.errors
    assert summary_b.resume_mode == "resumed"
    assert summary_b.start_step == 4
    assert summary_b.steps == 4  # only the REMAINING 8-4=4 steps run in this invocation

    log_lines = (stage_b_dir / "training_log.csv").read_text(encoding="utf-8").splitlines()
    first_row_step = int(log_lines[1].split(",")[0])
    assert first_row_step == 4  # absolute global step continues from stage A, not reset to 0

    checkpoint_b = Path(summary_b.checkpoint_dir)
    state_b = load_training_state(checkpoint_b / TRAINING_STATE_FILENAME)
    assert state_b["global_step"] == 8


def test_resume_from_weights_only_checkpoint_is_refused(tiny_lerobot_dataset, tmp_path):
    """A checkpoint saved before this feature existed (or with its state file removed) has
    no training_state.pt -- must be refused, never silently treated as a valid resume."""
    from vla.training import TRAINING_STATE_FILENAME, TrainingConfig, train

    dataset_root, splits_path = tiny_lerobot_dataset
    output_dir = tmp_path / "weights_only_source"
    config = TrainingConfig(
        dataset_root=dataset_root, splits_path=splits_path, output_dir=output_dir,
        seed=42, steps=2, batch_size=2, learning_rate=1e-5, chunk_size=10, n_action_steps=10,
    )
    summary = train(config, repo_id="local/train_integration")
    assert summary.ok, summary.errors

    checkpoint = Path(summary.checkpoint_dir)
    (checkpoint / TRAINING_STATE_FILENAME).unlink()  # simulate a pre-Part-4 weights-only checkpoint

    resumed_config = TrainingConfig(
        dataset_root=dataset_root, splits_path=splits_path, output_dir=tmp_path / "weights_only_resume_attempt",
        seed=42, steps=4, batch_size=2, learning_rate=1e-5, chunk_size=10, n_action_steps=10,
        resume_from=checkpoint,
    )
    resumed_summary = train(resumed_config, repo_id="local/train_integration")
    assert not resumed_summary.ok
    assert any(TRAINING_STATE_FILENAME in e for e in resumed_summary.errors)


def test_resume_with_mismatched_action_horizon_is_refused(tiny_lerobot_dataset, tmp_path):
    """Resuming into a different chunk_size/n_action_steps than the checkpoint was trained
    with must be refused -- a mismatched resume would silently corrupt the action horizon."""
    from vla.training import TrainingConfig, train

    dataset_root, splits_path = tiny_lerobot_dataset
    output_dir = tmp_path / "mismatch_source"
    config = TrainingConfig(
        dataset_root=dataset_root, splits_path=splits_path, output_dir=output_dir,
        seed=42, steps=2, batch_size=2, learning_rate=1e-5, chunk_size=10, n_action_steps=10,
    )
    summary = train(config, repo_id="local/train_integration")
    assert summary.ok, summary.errors

    mismatched_config = TrainingConfig(
        dataset_root=dataset_root, splits_path=splits_path, output_dir=tmp_path / "mismatch_resume_attempt",
        seed=42, steps=4, batch_size=2, learning_rate=1e-5, chunk_size=5, n_action_steps=5,
        resume_from=Path(summary.checkpoint_dir),
    )
    mismatched_summary = train(mismatched_config, repo_id="local/train_integration")
    assert not mismatched_summary.ok
    assert any("chunk_size" in e for e in mismatched_summary.errors)


def test_log_action_dim_loss_writes_real_per_dimension_csv(tiny_lerobot_dataset, tmp_path):
    """Real GPU confirmation that compute_action_dim_losses() wires up correctly
    against the real SmolVLAPolicy/model (not just the fake-policy fast tests in
    test_training.py): training_loss_by_action_dim.csv gets one finite row per
    step, with linear/angular/total losses that are all non-negative floats."""
    import csv

    from vla.training import ACTION_DIM_LOSS_LOG_FIELDS, TrainingConfig, train

    dataset_root, splits_path = tiny_lerobot_dataset
    output_dir = tmp_path / "training_run_action_dim_loss"
    config = TrainingConfig(
        dataset_root=dataset_root, splits_path=splits_path, output_dir=output_dir,
        seed=42, steps=3, batch_size=2, learning_rate=1e-5,
        chunk_size=10, n_action_steps=10, log_action_dim_loss=True,
    )
    summary = train(config, repo_id="local/train_integration")
    assert summary.ok, summary.errors

    csv_path = output_dir / "training_loss_by_action_dim.csv"
    assert csv_path.is_file()
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames) == ACTION_DIM_LOSS_LOG_FIELDS
        rows = list(reader)
    assert len(rows) == 3
    for row in rows:
        total_loss, linear_loss, angular_loss = float(row["total_loss"]), float(row["linear_loss"]), float(row["angular_loss"])
        assert total_loss >= 0.0
        assert linear_loss >= 0.0
        assert angular_loss >= 0.0
