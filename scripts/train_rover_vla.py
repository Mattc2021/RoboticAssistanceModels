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

from vla.recipe import load_training_recipe
from vla.training import TrainingConfig, resolve_action_horizon, train, write_summary


def main() -> int:
    # Two-pass parse: --recipe, if given, supplies DEFAULTS for chunk-size/n-action-steps/
    # learning-rate/optimizer-preset/mask-padded-action-dims below -- any of those flags
    # passed explicitly on the command line still override it (ordinary argparse default
    # semantics), never the other way around.
    recipe_parser = argparse.ArgumentParser(add_help=False)
    recipe_parser.add_argument("--recipe", type=Path, default=None)
    recipe_args, _ = recipe_parser.parse_known_args()
    recipe = load_training_recipe(recipe_args.recipe) if recipe_args.recipe else None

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
    parser.add_argument("--chunk-size", type=int, default=None,
                       help="SmolVLA action-chunk size (default: SmolVLA's own default, 50 -- unchanged unless passed)")
    parser.add_argument("--n-action-steps", type=int, default=None,
                       help="SmolVLA executed action steps per chunk, must be <= --chunk-size (default: 50 -- unchanged unless passed)")
    parser.add_argument("--log-action-dim-loss", action="store_true",
                       help="diagnostic only (default off): also record a per-action-dimension loss "
                            "breakdown to training_loss_by_action_dim.csv; never affects the gradient step")
    parser.add_argument("--mask-padded-action-dims", action="store_true",
                       help="default off (preserves historical behavior): exclude SmolVLA's padded "
                            "action dimensions (beyond the rover's real 2-D action) from the training "
                            "loss average entirely, instead of them silently diluting it")
    parser.add_argument("--optimizer-preset", choices=["legacy", "smolvla"], default="legacy",
                       help="'legacy' (default): plain AdamW with torch's own defaults, as this module has "
                            "always used. 'smolvla': AdamW betas/eps/weight_decay + grad clipping from "
                            "SmolVLAConfig.get_optimizer_preset() -- --learning-rate still sets the actual lr")
    parser.add_argument("--checkpoint-steps", default=None,
                       help="comma-separated step counts (e.g. '3000,5000,7500,10000'); also saves a full "
                            "checkpoint to output_dir/checkpoint_step_<N> right after completing step N, in "
                            "addition to the usual final checkpoint. Default off (no intermediate saves).")
    parser.add_argument("--linear-action-weight", type=float, default=1.0,
                       help="only takes effect with --mask-padded-action-dims (default 1.0, "
                            "no-op): static multiplier on the linear_velocity_mps loss dimension")
    parser.add_argument("--angular-action-weight", type=float, default=1.0,
                       help="only takes effect with --mask-padded-action-dims (default 1.0, "
                            "no-op): static multiplier on the angular_velocity_radps loss dimension")
    parser.add_argument("--zero-omega-weight", type=float, default=1.0,
                       help="only takes effect with --mask-padded-action-dims (default 1.0, "
                            "no-op): additional multiplier on the angular loss (combined "
                            "multiplicatively with --angular-action-weight) for timesteps where "
                            "the RAW expert angular_velocity_radps satisfies "
                            "abs(omega) <= --zero-omega-threshold-radps")
    parser.add_argument("--zero-omega-threshold-radps", type=float, default=0.05,
                       help="near-zero-expert-omega classification threshold for --zero-omega-weight "
                            "(default 0.05, matches the project's existing TURN_DEADBAND_RADPS)")
    parser.add_argument("--resume-from", type=Path, default=None,
                       help="true optimizer/scheduler/global-step resume from a checkpoint directory saved by "
                            "THIS script (must contain training_state.pt). --steps is then the ABSOLUTE target "
                            "global step, not an additional count. A weights-only checkpoint is refused, never "
                            "silently treated as resumable.")
    parser.add_argument("--recipe", type=Path, default=None,
                       help="load chunk-size/n-action-steps/learning-rate/optimizer-preset/"
                            "mask-padded-action-dims DEFAULTS from a canonical recipe YAML "
                            "(e.g. configs/vla/physical_rover_continuous.yaml); any of those flags "
                            "passed explicitly on this command line still override the recipe.")
    if recipe is not None:
        parser.set_defaults(
            chunk_size=recipe.chunk_size, n_action_steps=recipe.n_action_steps,
            learning_rate=recipe.learning_rate, optimizer_preset=recipe.optimizer_preset,
            mask_padded_action_dims=recipe.mask_padded_action_dims,
        )
    args = parser.parse_args()
    checkpoint_steps = None
    if args.checkpoint_steps:
        checkpoint_steps = tuple(sorted(int(s) for s in args.checkpoint_steps.split(",") if s.strip()))

    if not args.dataset_root.is_dir():
        print(f"Dataset root not found: {args.dataset_root}")
        return 1
    if not args.splits.is_file():
        print(f"Split manifest not found: {args.splits}")
        return 1

    try:
        resolve_action_horizon(args.chunk_size, args.n_action_steps)
    except ValueError as exc:
        print(f"Invalid action horizon: {exc}")
        return 1

    output = args.output or (ROOT / "outputs" / "vla" / "training" / f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}")

    config = TrainingConfig(
        dataset_root=args.dataset_root, splits_path=args.splits, output_dir=output,
        pretrained=args.pretrained, train_split=args.train_split, seed=args.seed,
        steps=args.steps, batch_size=args.batch_size, learning_rate=args.learning_rate,
        chunk_size=args.chunk_size, n_action_steps=args.n_action_steps,
        log_action_dim_loss=args.log_action_dim_loss,
        mask_padded_action_dims=args.mask_padded_action_dims,
        optimizer_preset=args.optimizer_preset,
        checkpoint_steps=checkpoint_steps,
        resume_from=args.resume_from,
        linear_action_weight=args.linear_action_weight,
        angular_action_weight=args.angular_action_weight,
        zero_omega_weight=args.zero_omega_weight,
        zero_omega_threshold_radps=args.zero_omega_threshold_radps,
    )

    if recipe is not None:
        print(f"Recipe defaults loaded from: {recipe.source_path} (explicit CLI flags still override)")
    print(f"Training on: {args.dataset_root}")
    print(f"Train split: {args.train_split} (from {args.splits})")
    print(f"Steps: {args.steps}   Batch size: {args.batch_size}   Seed: {args.seed}")
    print(f"Requested chunk_size: {args.chunk_size if args.chunk_size is not None else '(default 50)'}   "
          f"Requested n_action_steps: {args.n_action_steps if args.n_action_steps is not None else '(default 50)'}")
    if (args.linear_action_weight, args.angular_action_weight, args.zero_omega_weight) != (1.0, 1.0, 1.0):
        print(f"Loss weighting active (requires --mask-padded-action-dims): "
              f"linear={args.linear_action_weight} angular={args.angular_action_weight} "
              f"zero_omega={args.zero_omega_weight} (threshold={args.zero_omega_threshold_radps} radps)")
    print(f"Output: {output}\n")

    summary = train(config, repo_id=args.repo_id)
    write_summary(summary, output / "summary.json")

    if summary.errors:
        print("Errors:")
        for e in summary.errors:
            print(f"  - {e}")
        print("\nTRAINING FAILED")
        return 1

    resume_note = f" (resumed from global_step={summary.start_step})" if summary.resume_mode == "resumed" else ""
    print(f"Training mode: {summary.resume_mode}{resume_note}")
    print(f"Train episodes: {summary.train_episode_count}   Frames: {summary.train_frame_count}")
    print(f"Effective chunk_size: {summary.chunk_size}   n_action_steps: {summary.n_action_steps}")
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
    if summary.intermediate_checkpoint_dirs:
        for s, d in sorted(summary.intermediate_checkpoint_dirs.items()):
            print(f"Intermediate checkpoint (step {s}): {d}")
    if args.log_action_dim_loss:
        print(f"Per-action-dimension loss log: {output / 'training_loss_by_action_dim.csv'}")
    print("\nTRAINING PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())