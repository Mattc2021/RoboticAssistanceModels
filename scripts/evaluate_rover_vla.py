"""Evaluate a trained rover SmolVLA checkpoint against held-out episodes.

Supports all persisted action schemas:
- schema 1.0 (historical/simulation): [linear_velocity_mps, angular_velocity_radps]
- schema 2.0 (historical/experimental): [left_wheel_velocity_mps, right_wheel_velocity_mps]
- schema 3.0 (current physical rover contract): [linear_velocity_mps, angular_velocity_radps]
  (body-space metrics apply, same as schema 1.0 -- never wheel-direction metrics)

The action semantics are read from rover_dataset_metadata.yaml rather than
inferred from vector length.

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
from vla.recipe import load_training_recipe
from vla.training import episode_indices_for_split


def main() -> int:
    # See scripts/train_rover_vla.py's own two-pass --recipe parse for why this needs a
    # preliminary pass: --num-steps's default must come from the recipe file BEFORE the
    # real parser's defaults are fixed, while still letting an explicit --num-steps win.
    recipe_parser = argparse.ArgumentParser(add_help=False)
    recipe_parser.add_argument("--recipe", type=Path, default=None)
    recipe_args, _ = recipe_parser.parse_known_args()
    recipe = load_training_recipe(recipe_args.recipe) if recipe_args.recipe else None

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--repo-id", default="rover/approach_v1")
    # "train" is allowed so a checkpoint can be evaluated against its own training data (a
    # fit-vs-generalize memorization diagnostic) -- this never changes any metric's computation,
    # only which split's episode indices are loaded.
    parser.add_argument("--eval-split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--noise-mode", choices=["random", "fixed"], default="random",
                       help="'fixed' makes predict_action_chunk's flow-matching noise deterministic (--noise-seed)")
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--num-noise-samples", type=int, default=1,
                       help="when > 1, run N independent stochastic predictions per frame and report mean/std "
                            "(ignores --noise-mode/--noise-seed for those draws -- see evaluate_offline's docstring)")
    parser.add_argument("--num-steps", type=int, default=None,
                       help="evaluation-only override for the flow-matching ODE integration step count "
                            "(SmolVLAConfig.num_steps, default 10). Never retrains or edits the checkpoint "
                            "-- overrides the in-memory policy.config.num_steps before this run only.")
    parser.add_argument("--recipe", type=Path, default=None,
                       help="load --num-steps's DEFAULT from a canonical recipe YAML "
                            "(e.g. configs/vla/physical_rover_continuous.yaml); an explicit "
                            "--num-steps still overrides it.")
    if recipe is not None:
        parser.set_defaults(num_steps=recipe.inference_num_steps)
    args = parser.parse_args()

    if args.num_noise_samples > 1 and args.noise_mode == "fixed":
        print("Note: --num-noise-samples > 1 always uses independent random noise per draw; "
              "--noise-mode fixed is ignored for this run (fixed noise repeated N times would "
              "just repeat one prediction, defeating the point of a stochastic estimate).")

    if not args.checkpoint.is_dir():
        print(f"Checkpoint not found: {args.checkpoint}")
        return 1

    output = args.output or (ROOT / "outputs" / "vla" / "evaluation" / f"eval_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}")
    output.mkdir(parents=True, exist_ok=True)

    from vla.config import load_vla_config, select_device
    from vla.lerobot_writer import read_dataset_metadata
    from vla.policy import reload_policy_for_inference

    config = load_vla_config()
    device, _ = select_device(config)

    if recipe is not None:
        print(f"Recipe defaults loaded from: {recipe.source_path} (an explicit --num-steps still overrides it)")
    print(f"Loading checkpoint: {args.checkpoint}")
    policy, preprocessor, postprocessor, load_time_s = reload_policy_for_inference(args.checkpoint, device)
    print(f"Checkpoint load time: {load_time_s:.2f}s")
    if args.num_steps is not None:
        print(f"ODE num_steps override: {policy.config.num_steps} -> {args.num_steps} (evaluation only)")
        policy.config.num_steps = args.num_steps
    print(f"Evaluation noise mode: {args.noise_mode}")
    print(f"Noise seed: {args.noise_seed}")
    if args.num_noise_samples > 1:
        print(f"Num noise samples: {args.num_noise_samples} (stochastic, independent draws)")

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
    dataset_metadata = read_dataset_metadata(args.dataset_root)
    action_fields = tuple(dataset_metadata.get("action_fields") or ())
    schema_version = str(dataset_metadata.get("schema_version"))
    print(f"Eval episodes: {len(eval_indices)}   Frames: {dataset.num_frames}")
    print(f"Schema: {schema_version}   Actions: {action_fields}\n")

    try:
        summary, per_frame_rows = evaluate_offline(
            policy,
            preprocessor,
            dataset,
            device,
            postprocessor=postprocessor,
            action_fields=action_fields,
            schema_version=schema_version,
            batch_size=args.batch_size,
            noise_mode=args.noise_mode,
            noise_seed=args.noise_seed,
            num_noise_samples=args.num_noise_samples,
        )
    except ValueError as exc:
        print(f"Evaluation configuration error: {exc}")
        return 1
    # Provenance only -- never affects the computed metrics above.
    summary.checkpoint_dir = str(args.checkpoint)
    summary.dataset_root = str(args.dataset_root)
    write_summary(summary, output / "summary.json")
    write_failure_analysis_csv(per_frame_rows, output / "failure_analysis.csv")

    if not summary.ok:
        print("Errors:")
        for e in summary.errors:
            print(f"  - {e}")
        return 1

    print(f"Frames evaluated: {summary.num_frames}")
    print(f"Finite-action rate: {summary.finite_action_rate:.3f}")
    if summary.mae_left_wheel_velocity is not None:
        print(f"MAE left_wheel_velocity_mps: {summary.mae_left_wheel_velocity:.4f}")
        print(f"MAE right_wheel_velocity_mps: {summary.mae_right_wheel_velocity:.4f}")
        print(f"Steering-direction agreement: {summary.steering_direction_agreement:.3f}")
        if summary.straight_motion_agreement is not None:
            print(f"Straight-motion agreement: {summary.straight_motion_agreement:.3f}")
    else:
        print(f"MAE linear_velocity_mps: {summary.mae_linear_velocity:.4f}")
        print(f"MAE angular_velocity_radps: {summary.mae_angular_velocity:.4f}")
        print(f"Turn-direction agreement: {summary.turn_direction_agreement:.3f}")
    print(f"Motion-category (forward/reverse/stop) agreement: {summary.motion_category_agreement:.3f}")
    if summary.stop_accuracy is not None:
        print(f"Stop accuracy (on expert-stop frames): {summary.stop_accuracy:.3f}")
    if summary.reverse_accuracy is not None:
        print(f"Reverse accuracy (on expert-reverse frames): {summary.reverse_accuracy:.3f}")
    print(f"Mean action magnitude error: {summary.mean_action_magnitude_error:.4f}")
    if summary.mean_action_smoothness is not None:
        print(f"Mean action smoothness (consecutive-frame delta): {summary.mean_action_smoothness:.4f}")
    print(f"Median inference latency: {summary.median_inference_latency_ms:.2f}ms")
    if summary.ode_num_steps is not None:
        print(f"ODE num_steps: {summary.ode_num_steps}")
    if summary.mean_prediction_std_v is not None:
        print(f"\nMean prediction std (v): {summary.mean_prediction_std_v:.4f}")
        print(f"Mean prediction std (omega): {summary.mean_prediction_std_omega:.4f}")
        print(f"Angular sign consistency: {summary.angular_sign_consistency:.3f}")
        print(f"Stop/move consistency: {summary.stop_move_consistency:.3f}")
    print(f"\nFailure category counts: {summary.failure_counts}")
    print(f"\nWrote: {output / 'summary.json'}")
    print(f"Wrote: {output / 'failure_analysis.csv'}")
    print("\nEVALUATION PASSED")
    print(f"\nTo update historical plots:\n    python scripts/plot_vla_history.py --current-run {output.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())