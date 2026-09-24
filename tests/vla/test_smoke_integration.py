"""Real, expensive smoke-stack tests: dataset load, model load, forward,
backward, checkpoint, reload, inference against the actual `lerobot`
package and a real Hub download. Requires GPU + internet + SmolVLA.

Explicitly excluded from the default `pytest` run (see pyproject.toml's
`addopts = "-m 'not vla_integration'"`). Run deliberately with:

    pytest -m vla_integration tests/vla/test_smoke_integration.py -v

Kept to a handful of steps (not the full configured smoke_steps) so the
marker stays usable as a pre-flight sanity check, not a multi-minute
training run every time.
"""
import math

import pytest

pytestmark = pytest.mark.vla_integration


@pytest.fixture(scope="module")
def config():
    from vla.config import load_vla_config
    return load_vla_config()


@pytest.fixture(scope="module")
def device(config):
    from vla.config import select_device
    device, _ = select_device(config)
    return device


@pytest.fixture(scope="module")
def loaded_policy(config, device):
    from vla.policy import load_smolvla_policy
    return load_smolvla_policy(config.pretrained, config.reference_dataset_repo_id, device)


def test_dataset_loads_with_expected_features(config):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(config.reference_dataset_repo_id)
    assert dataset.num_episodes > 0
    assert dataset.num_frames > 0
    sample = dataset[0]
    assert "action" in sample
    assert any(k.startswith("observation.images") for k in sample)


def test_model_loads_on_configured_device(loaded_policy, device):
    assert loaded_policy.num_parameters > 0
    assert loaded_policy.num_trainable_parameters > 0
    assert next(loaded_policy.policy.parameters()).device.type == device.type


def test_forward_pass_produces_finite_loss(config, device, loaded_policy):
    import torch
    from vla.policy import build_dataset

    dataset = build_dataset(config.reference_dataset_repo_id, loaded_policy.policy.config, loaded_policy.dataset_meta)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=True)
    batch = next(iter(dataloader))
    for k, v in batch.items():
        if hasattr(v, "to"):
            batch[k] = v.to(device)
    batch = loaded_policy.preprocessor(batch)

    loaded_policy.policy.train()
    loss, _ = loaded_policy.policy.forward(batch)
    assert math.isfinite(loss.item())


def test_backward_pass_produces_nonzero_gradients(config, device, loaded_policy):
    import torch
    from vla.policy import build_dataset

    dataset = build_dataset(config.reference_dataset_repo_id, loaded_policy.policy.config, loaded_policy.dataset_meta)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=True)
    batch = next(iter(dataloader))
    for k, v in batch.items():
        if hasattr(v, "to"):
            batch[k] = v.to(device)
    batch = loaded_policy.preprocessor(batch)

    optimizer = torch.optim.AdamW(loaded_policy.policy.parameters(), lr=1e-5)
    loaded_policy.policy.train()
    loss, _ = loaded_policy.policy.forward(batch)
    optimizer.zero_grad()
    loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in loaded_policy.policy.parameters() if p.grad is not None)
    assert grad_norm > 0
    optimizer.step()


def test_checkpoint_save_and_fresh_process_style_reload(tmp_path, config, device, loaded_policy):
    """Doesn't literally spawn a new OS process (that's what
    `scripts/vla_smoke_test.py --checkpoint ... --inference-only` is for and
    is exercised manually/in the Day 6.0 report) -- this test instead builds
    a brand-new policy object purely from the saved files, the same call
    reload_policy_for_inference() makes, so it still verifies the checkpoint
    is self-contained rather than relying on any in-memory state."""
    from vla.policy import build_dataset, reload_policy_for_inference

    checkpoint_dir = tmp_path / "checkpoint"
    loaded_policy.policy.save_pretrained(checkpoint_dir)
    loaded_policy.policy.config.save_pretrained(checkpoint_dir)
    loaded_policy.preprocessor.save_pretrained(checkpoint_dir)
    loaded_policy.postprocessor.save_pretrained(checkpoint_dir)

    policy, preprocessor, postprocessor, load_time_s = reload_policy_for_inference(checkpoint_dir, device)
    assert load_time_s > 0

    dataset = build_dataset(config.reference_dataset_repo_id, policy.config, loaded_policy.dataset_meta)
    sample = dataset[0]
    batch = {k: (v.unsqueeze(0).to(device) if hasattr(v, "to") else [v]) for k, v in sample.items()}
    batch = preprocessor(batch)

    import torch
    with torch.no_grad():
        action = policy.select_action(batch)

    assert torch.isfinite(action).all()
    assert action.shape[-1] == 6  # this reference dataset's action dim
