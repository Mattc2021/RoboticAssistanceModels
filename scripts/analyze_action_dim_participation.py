"""Diagnostic from the continuous-action SmolVLA fitting investigation (docs/devlog.md):
numerically verify (not just infer from source) whether SmolVLA's padded
action dimensions (2..31, beyond the rover's real 2-D [v, omega] action)
contribute to the scalar training loss policy.forward() returns, and
whether gradients from those dimensions reach policy.model.action_out_proj.

Loads a real checkpoint and a real rover training batch (same dataset/
delta_timestamps construction src/vla/training.py's train() itself uses --
reused via vla.policy.build_dataset(), never reimplemented) and reports
exact tensor shapes plus a per-action-dimension loss breakdown.

Read-only: never writes to the checkpoint, dataset, or split manifests, and
never calls optimizer.step() -- the gradient test calls .backward()
only to inspect .grad, then discards it.

Usage:
    python scripts/analyze_action_dim_participation.py \\
        --checkpoint outputs/vla/training/memorization_overfit_v1/checkpoint \\
        --dataset-root datasets/custom/vla/lerobot/full_episode_v1_success \\
        --repo-id rover/full_episode_v1_success \\
        --episode-indices 11,17 \\
        --output outputs/vla/analysis/action_dim_participation
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla.training import (
    apply_action_padding_mask_alias,
    classify_action_dim_participation,
    compute_full_action_dim_losses,
    per_dimension_loss_means,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--repo-id", default="rover/full_episode_v1_success")
    parser.add_argument("--episode-indices", required=True, help="comma-separated LeRobot episode indices, e.g. 11,17")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not args.checkpoint.is_dir():
        print(f"Checkpoint not found: {args.checkpoint}")
        return 1

    episode_indices = [int(x) for x in args.episode_indices.split(",")]

    import torch

    from vla.config import load_vla_config, select_device
    from vla.policy import build_dataset
    from vla.policy import reload_policy_for_inference

    config = load_vla_config()
    device, _ = select_device(config)

    print(f"Loading checkpoint: {args.checkpoint}")
    policy, preprocessor, postprocessor, load_time_s = reload_policy_for_inference(args.checkpoint, device)
    print(f"Checkpoint load time: {load_time_s:.2f}s")
    # Mirror train()'s own policy.train() state -- this is a training-forward-pass diagnostic,
    # not an inference-time evaluation.
    policy.train()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = build_dataset(args.repo_id, policy.config, root=args.dataset_root)
    dataset = LeRobotDataset(
        args.repo_id, root=args.dataset_root, episodes=episode_indices,
        delta_timestamps=dataset.delta_timestamps,
    )
    print(f"Episodes: {episode_indices}   Frames: {dataset.num_frames}")

    generator = torch.Generator().manual_seed(42)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=False, generator=generator,
    )
    batch = next(iter(dataloader))
    for k, v in batch.items():
        if hasattr(v, "to"):
            batch[k] = v.to(device)
    raw_action_shape = list(batch["action"].shape)
    batch = preprocessor(batch)
    batch = apply_action_padding_mask_alias(batch)

    real_action_dim = policy.config.action_feature.shape[0]
    max_action_dim = policy.config.max_action_dim

    prepared_action = policy.prepare_action(batch)
    prepared_action_shape = list(prepared_action.shape)

    # ---- Shapes + per-dimension loss (read-only) --------------------------------------------
    with torch.no_grad():
        losses = compute_full_action_dim_losses(policy, batch)
    raw_loss_shape = list(losses.shape)
    per_dim_means = per_dimension_loss_means(losses)
    participation = classify_action_dim_participation(per_dim_means, real_action_dim)

    print(f"\npolicy.config.action_feature.shape: {tuple(policy.config.action_feature.shape)}")
    print(f"policy.config.max_action_dim: {max_action_dim}")
    print(f"batch['action'].shape (pre-prepare_action): {raw_action_shape}")
    print(f"prepared action shape (policy.prepare_action): {prepared_action_shape}")
    print(f"raw loss tensor shape (policy.model.forward): {raw_loss_shape}")
    print(f"\nPer-action-dimension mean loss (dims 0..{max_action_dim - 1}):")
    for i, m in enumerate(per_dim_means):
        tag = "REAL" if i < real_action_dim else "padded"
        print(f"  dim {i:2d} [{tag}]: {m:.6f}")
    print(f"\nVERDICT: {participation['verdict']}")
    print(f"  real dims ({real_action_dim}) loss sum:   {participation['real_dims_loss_sum']:.6f}  "
          f"({participation['real_dims_fraction_of_total']:.4%} of total)")
    print(f"  padded dims ({participation['num_padded_dims']}) loss sum: {participation['padded_dims_loss_sum']:.6f}  "
          f"({participation['padded_dims_fraction_of_total']:.4%} of total)")

    # ---- Gradient flow into action_out_proj --------------------------------------------------
    action_out_proj = policy.model.action_out_proj

    def _grad_norm_from_loss(loss) -> float:
        policy.zero_grad(set_to_none=True)
        loss.backward()
        grad = action_out_proj.weight.grad
        norm = float(grad.norm().item()) if grad is not None else 0.0
        policy.zero_grad(set_to_none=True)
        return norm

    losses_grad = compute_full_action_dim_losses(policy, batch)
    loss_real = losses_grad[:, :, :real_action_dim].mean()
    real_grad_norm = _grad_norm_from_loss(loss_real)

    losses_grad2 = compute_full_action_dim_losses(policy, batch)
    loss_padded = losses_grad2[:, :, real_action_dim:].mean()
    padded_grad_norm = _grad_norm_from_loss(loss_padded)

    print("\nGradient flow into policy.model.action_out_proj.weight:")
    print(f"  grad norm from dims 0-{real_action_dim - 1} loss only:  {real_grad_norm:.6f}")
    print(f"  grad norm from dims {real_action_dim}-{max_action_dim - 1} loss only: {padded_grad_norm:.6f}")
    reaches_proj = padded_grad_norm > 1e-9
    print(f"  padded-dim gradients reach action_out_proj: {reaches_proj}")

    report = {
        "checkpoint": str(args.checkpoint),
        "dataset_root": str(args.dataset_root),
        "repo_id": args.repo_id,
        "episode_indices": episode_indices,
        "shapes": {
            "action_feature_shape": list(policy.config.action_feature.shape),
            "max_action_dim": max_action_dim,
            "batch_action_shape": raw_action_shape,
            "prepared_action_shape": prepared_action_shape,
            "raw_loss_tensor_shape": raw_loss_shape,
        },
        "per_dimension_loss_means": per_dim_means,
        "participation": participation,
        "gradient_test": {
            "real_dims_grad_norm": real_grad_norm,
            "padded_dims_grad_norm": padded_grad_norm,
            "padded_dim_gradients_reach_action_out_proj": reaches_proj,
        },
    }
    output_dir = args.output or (ROOT / "outputs" / "vla" / "analysis" / "action_dim_participation")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote: {output_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
