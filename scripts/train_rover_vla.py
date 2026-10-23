"""Train the first rover-relevant SmolVLA policy on our own generated
demonstration dataset (never lerobot/svla_so100_pickplace -- that stays
pipeline-validation-only, see docs/vla.md).

Model inputs: front_left RGB, state (model-facing subset per the dataset's own
schema -- see configs/vla.yaml / configs/vla.physical_rover.yaml), natural-language task.
Model output is taken from the written dataset's schema metadata:
- schema 1.0 (historical/simulation): [linear_velocity_mps, angular_velocity_radps]
- schema 2.0 (historical/experimental): [left_wheel_velocity_mps, right_wheel_velocity_mps]
- schema 3.0 (current physical rover contract): [linear_velocity_mps, angular_velocity_radps]
  (the same body-space Twist quantity as schema 1.0, reused verbatim -- see src/vla/schemas.py)

SmolVLA treats the 2-D action vector generically; the LeRobot writer
records the exact action field names and refuses to mix schema versions.

Does not claim convergence or useful control from training loss alone --
see scripts/evaluate_rover_vla.py for offline evaluation against held-out
episodes.

Usage:
    python scripts/train_rover_vla.py \\
        --dataset-root datasets/custom/vla/lerobot/approach_v1 \\
        --splits datasets/custom/vla/splits/approach_v1.yaml \\
        --output outputs/vla/training/approach_v1_<timestamp> \\
        --steps 800 --batch-size 8
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla.training import TrainingConfig, train, write_summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, required=True, help="LeRobot dataset built by scripts/build_vla_dataset.py")
    parser.add_argument("--splits", type=Path, required=True, help="split manifest from scripts/create_vla_splits.py")
    parser.add_argument("--repo-id", default="rover/approach_v1", help="must match the --repo-id used when building the dataset")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--pretrained", default="lerobot/smolvla_base")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    args = parser.parse_args()

    if not args.dataset_root.is_dir():
        print(f"Dataset root not found: {args.dataset_root}")
        return 1
    if not args.splits.is_file():
        print(f"Split manifest not found: {args.splits}")
        return 1

    output = args.output or (ROOT / "outputs" / "vla" / "training" / f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}")

    config = TrainingConfig(
        dataset_root=args.dataset_root, splits_path=args.splits, output_dir=output,
        pretrained=args.pretrained, train_split=args.train_split, seed=args.seed,
        steps=args.steps, batch_size=args.batch_size, learning_rate=args.learning_rate,
    )

    print(f"Training on: {args.dataset_root}")
    print(f"Train split: {args.train_split} (from {args.splits})")
    print(f"Steps: {args.steps}   Batch size: {args.batch_size}   Seed: {args.seed}")
    print(f"Output: {output}\n")

    summary = train(config, repo_id=args.repo_id)
    write_summary(summary, output / "summary.json")

    if summary.errors:
        print("Errors:")
        for e in summary.errors:
            print(f"  - {e}")
        print("\nTRAINING FAILED")
        return 1

    print(f"Train episodes: {summary.train_episode_count}   Frames: {summary.train_frame_count}")
    print(f"Steps completed: {summary.steps}")
    print(f"Loss: {summary.initial_loss:.4f} -> {summary.final_loss:.4f} "
          f"(median of last 10%: {summary.median_loss_last_10pct:.4f})")
    print("(loss improvement is informational only, not a claim of a useful policy)")
    print(f"Median batch latency: {summary.median_batch_latency_ms:.1f}ms")
    print(f"Median training latency: {summary.median_step_latency_ms:.1f}ms")
    print(f"Median total step latency: {summary.median_total_step_latency_ms:.1f}ms")
    if summary.peak_gpu_memory_mb:
        print(f"Peak GPU memory: {summary.peak_gpu_memory_mb:.1f}MB")
    print(f"Duration: {summary.duration_s:.1f}s")
    print(f"Checkpoint: {summary.checkpoint_dir}")
    print("\nTRAINING PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())