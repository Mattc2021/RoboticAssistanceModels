"""Evaluate a trained rover SmolVLA checkpoint against held-out episodes.

LEGACY: compares schema 1.0 velocity predictions only.
TODO(VLA): Compare schema 2.0 torque predictions. Blocked on the same torque mapping and
# validated physical episodes as train_rover_vla.py.

Loads the checkpoint fresh (a genuinely separate process from training, the
same "fresh reload" guarantee Day 6.0 established), compares its predicted
[v, omega] against the recorded expert action for the same observation
frame, and writes a failure-analysis CSV categorizing disagreements.

Usage:
    python scripts/evaluate_rover_vla.py \\
        --checkpoint outputs/vla/training/<run>/checkpoint \\
        --dataset-root datasets/custom/vla/lerobot/approach_v1 \\
        --splits datasets/custom/vla/splits/approach_v1.yaml \\
        --eval-split test \\
        --output outputs/vla/evaluation/<run>
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla.evaluation import evaluate_offline, write_failure_analysis_csv, write_summary
from vla.training import episode_indices_for_split


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--repo-id", default="rover/approach_v1")
    parser.add_argument("--eval-split", default="test", choices=["validation", "test"])
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if not args.checkpoint.is_dir():
        print(f"Checkpoint not found: {args.checkpoint}")
        return 1

    output = args.output or (ROOT / "outputs" / "vla" / "evaluation" / f"eval_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}")
    output.mkdir(parents=True, exist_ok=True)

    from vla.config import load_vla_config, select_device
    from vla.policy import reload_policy_for_inference

    config = load_vla_config()
    device, _ = select_device(config)

    print(f"Loading checkpoint: {args.checkpoint}")
    policy, preprocessor, _, load_time_s = reload_policy_for_inference(args.checkpoint, device)
    print(f"Checkpoint load time: {load_time_s:.2f}s")

    try:
        eval_indices = episode_indices_for_split(args.dataset_root, args.splits, args.eval_split)
    except ValueError as exc:
        print(f"Failed to resolve eval split: {exc}")
        return 1
    if not eval_indices:
        print(f"Eval split {args.eval_split!r} is empty")
        return 1

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    # No delta_timestamps here on purpose: evaluation compares against the
    # single recorded action per frame, not an action chunk.
    dataset = LeRobotDataset(args.repo_id, root=args.dataset_root, episodes=eval_indices)
    print(f"Eval episodes: {len(eval_indices)}   Frames: {dataset.num_frames}\n")

    summary, per_frame_rows = evaluate_offline(policy, preprocessor, dataset, device, batch_size=args.batch_size)
    write_summary(summary, output / "summary.json")
    write_failure_analysis_csv(per_frame_rows, output / "failure_analysis.csv")

    if not summary.ok:
        print("Errors:")
        for e in summary.errors:
            print(f"  - {e}")
        return 1

    print(f"Frames evaluated: {summary.num_frames}")
    print(f"Finite-action rate: {summary.finite_action_rate:.3f}")
    print(f"MAE linear_velocity_mps: {summary.mae_linear_velocity:.4f}")
    print(f"MAE angular_velocity_radps: {summary.mae_angular_velocity:.4f}")
    print(f"Turn-direction agreement: {summary.turn_direction_agreement:.3f}")
    print(f"Motion-category (forward/reverse/stop) agreement: {summary.motion_category_agreement:.3f}")
    if summary.stop_accuracy is not None:
        print(f"Stop accuracy (on expert-stop frames): {summary.stop_accuracy:.3f}")
    print(f"Mean action magnitude error: {summary.mean_action_magnitude_error:.4f}")
    if summary.mean_action_smoothness is not None:
        print(f"Mean action smoothness (consecutive-frame delta): {summary.mean_action_smoothness:.4f}")
    print(f"Median inference latency: {summary.median_inference_latency_ms:.2f}ms")
    print(f"\nFailure category counts: {summary.failure_counts}")
    print(f"\nWrote: {output / 'summary.json'}")
    print(f"Wrote: {output / 'failure_analysis.csv'}")
    print("\nEVALUATION PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
