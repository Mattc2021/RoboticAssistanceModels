"""Thin wrappers around LeRobot's SmolVLA policy factory. Nothing here is
rover-specific -- this is purely "does the external stack work" plumbing
for Day 6.0's smoke test. src/vla/schemas.py and friends never import this
module.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


@dataclass
class LoadedPolicy:
    policy: Any
    preprocessor: Any
    postprocessor: Any
    dataset_meta: Any
    num_parameters: int
    num_trainable_parameters: int
    load_time_s: float
    gpu_memory_allocated_mb: float | None


def build_dataset_metadata(repo_id: str, root=None):
    """`root` selects a purely local dataset (e.g. one this project wrote
    with src/vla/lerobot_writer.py) instead of a Hugging Face Hub repo --
    `repo_id` is then just a local identifier, never fetched remotely."""
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    return LeRobotDatasetMetadata(repo_id, root=root)


def build_dataset(repo_id: str, policy_config, dataset_meta=None, root=None):
    """Build the LeRobotDataset with `delta_timestamps` resolved from the
    policy config -- SmolVLA (like ACT/Diffusion/pi0) trains on a *chunk* of
    `chunk_size` future actions per sample, not a single-timestep action.
    Skipping this (i.e. just `LeRobotDataset(repo_id)`) silently gives every
    sample a single-timestep action instead of the [batch, chunk_size,
    action_dim] shape the model's suffix embedding expects -- the fix
    lerobot_train.py itself applies via resolve_delta_timestamps(), which we
    mirror here rather than reinvent."""
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset_meta = dataset_meta or build_dataset_metadata(repo_id, root=root)
    delta_timestamps = resolve_delta_timestamps(policy_config, dataset_meta)
    return LeRobotDataset(repo_id, root=root, delta_timestamps=delta_timestamps)


def load_smolvla_policy(pretrained: str, repo_id: str, device, root=None) -> LoadedPolicy:
    """Load SmolVLA sized to `repo_id`'s features, with pretrained weights
    from `pretrained`, on `device`. Mirrors lerobot_train.py's own
    make_policy()/make_pre_post_processors() call pattern rather than
    reimplementing policy construction."""
    import torch
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    t0 = time.time()
    ds_meta = build_dataset_metadata(repo_id, root=root)

    cfg = SmolVLAConfig(pretrained_path=pretrained, device=str(device))
    policy = make_policy(cfg, ds_meta=ds_meta)
    preprocessor, postprocessor = make_pre_post_processors(
        cfg, pretrained_path=pretrained, dataset_stats=ds_meta.stats,
    )
    load_time_s = time.time() - t0

    num_parameters = sum(p.numel() for p in policy.parameters())
    num_trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    gpu_mb = torch.cuda.memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else None

    return LoadedPolicy(
        policy=policy, preprocessor=preprocessor, postprocessor=postprocessor,
        dataset_meta=ds_meta, num_parameters=num_parameters,
        num_trainable_parameters=num_trainable, load_time_s=load_time_s,
        gpu_memory_allocated_mb=gpu_mb,
    )


def reload_policy_for_inference(checkpoint_dir, device):
    """Load a checkpoint saved by save_checkpoint() -- meant to be called
    from a *fresh* process (a checkpoint that only works in the same Python
    process it trained in is not good enough)."""
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    t0 = time.time()
    policy = SmolVLAPolicy.from_pretrained(str(checkpoint_dir))
    policy.to(device)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=str(checkpoint_dir))
    load_time_s = time.time() - t0
    return policy, preprocessor, postprocessor, load_time_s
