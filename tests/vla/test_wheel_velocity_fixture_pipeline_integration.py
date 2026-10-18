"""Real, expensive end-to-end validation of the schema 2.0 software pipeline:

    5 SYNTHETIC_FIXTURE wheel-velocity episodes
        -> LeRobot writer (src/vla/lerobot_writer.py)
        -> LeRobotDataset reload
        -> SmolVLA forward pass
        -> backward pass + one optimizer step

This proves schema 2.0 reaches the actual training mechanics. It is still
pipeline validation only and makes no claim that the synthetic fixtures teach
a useful rover policy. Requires GPU/internet/SmolVLA; run explicitly with
`pytest -m vla_integration`.
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest

pytestmark = pytest.mark.vla_integration

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "wheel_velocity_fixtures"


def test_wheel_velocity_fixtures_through_lerobot_and_smolvla_forward_pass(tmp_path):
    from vla.config import load_vla_config, select_device
    from vla.lerobot_writer import WriterConfig, build_lerobot_dataset, read_dataset_metadata
    from vla.policy import build_dataset, load_smolvla_policy

    episode_dirs = sorted(p for p in FIXTURES_DIR.iterdir() if p.is_dir())
    assert len(episode_dirs) == 5

    dataset_root = tmp_path / "lerobot_ds"
    report = build_lerobot_dataset(
        episode_dirs, repo_id="local/wheel_velocity_fixture", output_root=dataset_root,
        config=WriterConfig(fps=10),
    )
    assert report.ok, report.errors
    assert report.num_written_episodes == 5

    metadata = read_dataset_metadata(dataset_root)
    assert metadata["schema_version"] == "2.0"
    assert metadata["action_schema"] == "WHEEL_VELOCITY_ACTION_SCHEMA_2_0"
    assert metadata["action_fields"] == ["left_wheel_velocity_mps", "right_wheel_velocity_mps"]

    # Fresh reload -- proves the writer produced a dataset LeRobot itself can read back,
    # not just something build_lerobot_dataset happens to remember in memory.
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    reloaded = LeRobotDataset("local/wheel_velocity_fixture", root=dataset_root)
    assert reloaded.num_episodes == 5
    sample = reloaded[0]
    assert list(sample["action"].shape) == [2]  # un-chunked: [left_wheel_velocity_mps, right_wheel_velocity_mps]
    assert list(sample["observation.state"].shape) == [5]

    vla_config = load_vla_config()
    device, _ = select_device(vla_config)
    loaded = load_smolvla_policy(vla_config.pretrained, "local/wheel_velocity_fixture", device, root=dataset_root)
    loaded.policy.train()

    chunked_dataset = build_dataset("local/wheel_velocity_fixture", loaded.policy.config, loaded.dataset_meta, root=dataset_root)
    import torch

    loader = torch.utils.data.DataLoader(chunked_dataset, batch_size=2, shuffle=True, num_workers=0, drop_last=False)
    batch = next(iter(loader))
    for k, v in batch.items():
        if hasattr(v, "to"):
            batch[k] = v.to(device)
    batch = loaded.preprocessor(batch)

    # Action is now chunked to the policy's own horizon -- still 2-dimensional
    # per step, proving the wheel-velocity action survived the chunking path
    # unchanged (SmolVLA treats action_dim generically; it never assumes 2 == [v, omega]).
    assert batch["action"].shape[-1] == 2

    loss, _ = loaded.policy.forward(batch)
    loss_value = loss.item()
    assert math.isfinite(loss_value)

    optimizer = torch.optim.AdamW(loaded.policy.parameters(), lr=1e-6)
    optimizer.zero_grad()
    loss.backward()
    finite_gradients = [
        torch.isfinite(p.grad).all().item()
        for p in loaded.policy.parameters()
        if p.grad is not None
    ]
    assert finite_gradients and all(finite_gradients)
    optimizer.step()