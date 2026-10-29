"""Part 7 of the continuous-action SmolVLA deployment-path investigation:
evaluate every checkpoint from a production training run against the SAME
held-out split, with fixed-noise evaluation (seed=42), and select a "best"
checkpoint by an EXPLICIT, documented scoring rule -- never just "the final
one" (see score_checkpoint()'s docstring).

Never deletes or overwrites any checkpoint directory -- this script only
reads checkpoints and writes its own comparison CSV/JSON under --output.

    python scripts/compare_production_checkpoints.py \\
        --checkpoint 5000=outputs/vla/training/<run>/checkpoint_step_5000 \\
        --checkpoint 10000=outputs/vla/training/<run>/checkpoint_step_10000 \\
        --checkpoint 15000=outputs/vla/training/<run>/checkpoint_step_15000 \\
        --checkpoint 20000=outputs/vla/training/<run>/checkpoint_step_20000 \\
        --dataset-root datasets/custom/vla/lerobot/full_episode_v1_success \\
        --splits datasets/custom/vla/splits/full_episode_v1_stratified.yaml \\
        --repo-id rover/full_episode_v1_success --eval-split test \\
        --output outputs/vla/evaluation/<run>_checkpoint_comparison
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis.common import ensure_dir, pearson_correlation, write_csv_table, write_json

COMPARISON_CSV_FIELDS = (
    "checkpoint_step", "linear_mae", "angular_mae", "turn_agreement", "motion_agreement",
    "stop_accuracy", "reverse_accuracy", "corr_v", "corr_omega", "wrong_turn_count", "fail_to_stop_count",
)

# Reuses this investigation's own already-agreed-upon pass-criteria targets (see
# scripts/analyze_memorization_convergence.py's PASS_* constants) rather than inventing a
# new weighted blend -- see score_checkpoint()'s docstring.
ANGULAR_MAE_TARGET = 0.20
OMEGA_CORRELATION_TARGET = 0.95
TURN_AGREEMENT_TARGET = 0.80
STOP_ACCURACY_TARGET = 0.70


def evaluate_one_checkpoint(checkpoint_dir: Path, dataset, device, *, batch_size: int, noise_seed: int) -> dict:
    """Runs a real fixed-noise evaluation for one checkpoint. Imported lazily inside this
    function (not at module scope) so --help and the pure scoring/aggregation logic below
    never require torch/lerobot to be importable."""
    from vla.evaluation import evaluate_offline
    from vla.policy import reload_policy_for_inference

    policy, preprocessor, postprocessor, _ = reload_policy_for_inference(checkpoint_dir, device)
    summary, rows = evaluate_offline(
        policy, preprocessor, dataset, device, postprocessor=postprocessor,
        batch_size=batch_size, noise_mode="fixed", noise_seed=noise_seed,
    )
    expert_v = [r["expert_v"] for r in rows if r.get("expert_v") is not None]
    pred_v = [r["pred_v"] for r in rows if r.get("pred_v") is not None]
    expert_omega = [r["expert_omega"] for r in rows if r.get("expert_omega") is not None]
    pred_omega = [r["pred_omega"] for r in rows if r.get("pred_omega") is not None]
    failure_counts = summary.failure_counts or {}
    return {
        "checkpoint_step": None,  # filled in by the caller, which knows the step
        "checkpoint_dir": str(checkpoint_dir),
        "linear_mae": summary.mae_linear_velocity,
        "angular_mae": summary.mae_angular_velocity,
        "turn_agreement": summary.turn_direction_agreement,
        "motion_agreement": summary.motion_category_agreement,
        "stop_accuracy": summary.stop_accuracy,
        "reverse_accuracy": summary.reverse_accuracy,
        "corr_v": pearson_correlation(expert_v, pred_v),
        "corr_omega": pearson_correlation(expert_omega, pred_omega),
        "wrong_turn_count": failure_counts.get("WRONG_TURN_DIRECTION", 0),
        "fail_to_stop_count": failure_counts.get("FAIL_TO_STOP", 0),
    }


def score_checkpoint(metrics: dict) -> tuple:
    """Explicit scoring rule (never an implicit "pick the final checkpoint" or an
    unexplained weighted blend): rank primarily by how many of this investigation's own
    4 established pass-criteria thresholds (angular MAE < 0.20, corr(omega) > 0.95, turn
    agreement > 0.80, stop accuracy > 0.70 -- see docs/vla.md / the project CLAUDE.md's
    continuous-action investigation log) the checkpoint meets, then breaks ties by the
    LOWEST angular MAE (the metric this investigation found hardest to fix). A tuple
    sorts lexicographically, so max(checkpoints, key=score_checkpoint) picks correctly."""
    thresholds_met = sum((
        metrics["angular_mae"] is not None and metrics["angular_mae"] < ANGULAR_MAE_TARGET,
        metrics["corr_omega"] is not None and metrics["corr_omega"] > OMEGA_CORRELATION_TARGET,
        metrics["turn_agreement"] is not None and metrics["turn_agreement"] > TURN_AGREEMENT_TARGET,
        metrics["stop_accuracy"] is not None and metrics["stop_accuracy"] > STOP_ACCURACY_TARGET,
    ))
    angular_mae = metrics["angular_mae"] if metrics["angular_mae"] is not None else float("inf")
    return (thresholds_met, -angular_mae)


def select_best_checkpoint(all_metrics: list[dict]) -> dict:
    if not all_metrics:
        raise ValueError("no checkpoint metrics to select from")
    return max(all_metrics, key=score_checkpoint)


def parse_checkpoint_arg(value: str) -> tuple[int, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(f"--checkpoint must be STEP=CHECKPOINT_DIR, got {value!r}")
    step_str, dir_str = value.split("=", 1)
    return int(step_str), Path(dir_str)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", dest="checkpoints", action="append", type=parse_checkpoint_arg, required=True,
                         help="STEP=CHECKPOINT_DIR, repeatable")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--repo-id", default="rover/approach_v1")
    parser.add_argument("--eval-split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--noise-seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    for _, checkpoint_dir in args.checkpoints:
        if not checkpoint_dir.is_dir():
            print(f"CONFIGURATION ERROR: checkpoint not found: {checkpoint_dir}")
            return 2

    from vla.config import load_vla_config, select_device
    from vla.training import episode_indices_for_split

    vla_config = load_vla_config()
    device, _ = select_device(vla_config)

    eval_indices = episode_indices_for_split(args.dataset_root, args.splits, args.eval_split)
    if not eval_indices:
        print(f"Eval split {args.eval_split!r} is empty")
        return 1

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dataset = LeRobotDataset(args.repo_id, root=args.dataset_root, episodes=eval_indices)
    print(f"Eval split: {args.eval_split}  episodes={len(eval_indices)}  frames={dataset.num_frames}  "
          f"noise_mode=fixed  noise_seed={args.noise_seed}")

    all_metrics = []
    for step, checkpoint_dir in sorted(args.checkpoints, key=lambda pair: pair[0]):
        print(f"Evaluating checkpoint_step={step} ({checkpoint_dir}) ...")
        metrics = evaluate_one_checkpoint(checkpoint_dir, dataset, device, batch_size=args.batch_size, noise_seed=args.noise_seed)
        metrics["checkpoint_step"] = step
        all_metrics.append(metrics)
        print(f"  linear_mae={metrics['linear_mae']:.4f}  angular_mae={metrics['angular_mae']:.4f}  "
              f"turn_agr={metrics['turn_agreement']:.3f}  stop_acc={metrics['stop_accuracy']:.3f}  "
              f"corr_omega={metrics['corr_omega']:.3f}")

    best = select_best_checkpoint(all_metrics)

    output_dir = ensure_dir(args.output)
    comparison_rows = [{field: m[field] for field in COMPARISON_CSV_FIELDS} for m in all_metrics]
    write_csv_table(comparison_rows, output_dir / "checkpoint_comparison.csv", fieldnames=list(COMPARISON_CSV_FIELDS))
    write_json(
        {"checkpoints": all_metrics, "best_checkpoint": best, "scoring_rule": score_checkpoint.__doc__},
        output_dir / "report.json",
    )

    print(f"\nBest checkpoint by explicit scoring rule: step={best['checkpoint_step']} ({best['checkpoint_dir']})")
    print(f"Wrote: {output_dir / 'checkpoint_comparison.csv'}")
    print(f"Wrote: {output_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
