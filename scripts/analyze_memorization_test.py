"""Reports PASS/FAIL for the tiny overfit/memorization pipeline diagnostic
(see outputs/vla/analysis/memorization_test/ for the split manifest this
experiment trained and evaluated on).

Because evaluation == training data here, this is NOT a claim the model
generalizes or is ready for the rover -- see this repo's standing
"Explicitly not started" section. It answers one narrow question: can the
current chunk_size=10 pipeline (padding-mask fix, rover-specific
normalization, action representation) fit its own training data at all? A
heavily overfit model that still cannot do so points at a pipeline/model/
action-representation problem rather than insufficient data.

    python scripts/analyze_memorization_test.py \\
        --training-dir outputs/vla/training/memorization_overfit_v1 \\
        --evaluation-dir outputs/vla/evaluation/memorization_overfit_v1 \\
        --output outputs/vla/analysis/memorization_test

Diagnostics only: never touches the checkpoint, dataset, split manifests,
training code, or evaluation code -- reads only what
scripts/train_rover_vla.py / scripts/evaluate_rover_vla.py already wrote.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis.common import descriptive_stats, ensure_dir, pearson_correlation, write_json
from vla.evaluation import _is_stop, _motion_category

# Part 4's own diagnostic targets, verbatim -- NOT rover deployment requirements.
LINEAR_MAE_TARGET = 0.10
ANGULAR_MAE_TARGET = 0.30
TURN_AGREEMENT_TARGET = 0.80
STOP_ACCURACY_TARGET = 0.70
# "strongly positive" correlation -- documented threshold, not a formal study.
STRONG_POSITIVE_CORRELATION = 0.5


def load_failure_rows(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [
            {
                "pred_v": float(row["pred_v"]), "pred_omega": float(row["pred_omega"]),
                "expert_v": float(row["expert_v"]), "expert_omega": float(row["expert_omega"]),
            }
            for row in reader
        ]


# --- Part 4: memorization PASS/FAIL ------------------------------------------------


def memorization_verdict(eval_summary: dict, angular_correlation: Optional[float]) -> dict:
    linear_mae = eval_summary.get("mae_linear_velocity")
    angular_mae = eval_summary.get("mae_angular_velocity")
    turn_agreement = eval_summary.get("turn_direction_agreement")
    stop_accuracy = eval_summary.get("stop_accuracy")

    checks = {
        "linear_mae_below_target": (linear_mae is not None and linear_mae < LINEAR_MAE_TARGET),
        "angular_mae_below_target": (angular_mae is not None and angular_mae < ANGULAR_MAE_TARGET),
        "turn_agreement_above_target": (turn_agreement is not None and turn_agreement > TURN_AGREEMENT_TARGET),
        "stop_accuracy_above_target": (stop_accuracy is not None and stop_accuracy > STOP_ACCURACY_TARGET),
        "angular_correlation_strongly_positive": (
            angular_correlation is not None and angular_correlation > STRONG_POSITIVE_CORRELATION
        ),
    }
    passed = all(checks.values())
    return {
        "verdict": "MEMORIZATION TEST PASSED" if passed else "MEMORIZATION TEST FAILED",
        "passed": passed,
        "checks": checks,
        "values": {
            "linear_mae": linear_mae, "angular_mae": angular_mae,
            "turn_agreement": turn_agreement, "stop_accuracy": stop_accuracy,
            "angular_correlation": angular_correlation,
        },
        "targets": {
            "linear_mae_target": LINEAR_MAE_TARGET, "angular_mae_target": ANGULAR_MAE_TARGET,
            "turn_agreement_target": TURN_AGREEMENT_TARGET, "stop_accuracy_target": STOP_ACCURACY_TARGET,
            "strong_positive_correlation_target": STRONG_POSITIVE_CORRELATION,
        },
    }


# --- Part 5: per-action-dimension loss trend ---------------------------------------


def load_action_dim_loss_rows(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [
            {"step": int(row["step"]), "total_loss": float(row["total_loss"]),
             "linear_loss": float(row["linear_loss"]), "angular_loss": float(row["angular_loss"])}
            for row in reader
        ]


def action_dim_loss_trend(rows: list[dict]) -> dict:
    """First-10%-vs-last-10%-of-steps mean loss per dimension -- descriptive
    only, never a formal convergence claim."""
    if not rows:
        return {"available": False}
    n = len(rows)
    head = rows[: max(1, n // 10)]
    tail = rows[-max(1, n // 10):]

    def _mean(key: str, subset: list[dict]) -> float:
        return sum(r[key] for r in subset) / len(subset)

    result = {"available": True, "num_steps": n}
    for key in ("total_loss", "linear_loss", "angular_loss"):
        result[f"{key}_first_decile_mean"] = _mean(key, head)
        result[f"{key}_last_decile_mean"] = _mean(key, tail)
        result[f"{key}_decreased"] = _mean(key, tail) < _mean(key, head)
    return result


# --- Part 6: stop behavior breakdown ------------------------------------------------


def stop_behavior_breakdown(rows: list[dict]) -> dict:
    expert_stop_rows = [r for r in rows if _is_stop(r["expert_v"], r["expert_omega"])]
    if not expert_stop_rows:
        return {"expert_stop_frame_count": 0}

    predicted_classes = [_motion_category(r["pred_v"]) for r in expert_stop_rows]
    return {
        "expert_stop_frame_count": len(expert_stop_rows),
        "predicted_stop_count": predicted_classes.count("stop"),
        "predicted_reverse_count": predicted_classes.count("reverse"),
        "predicted_forward_count": predicted_classes.count("forward"),
        "predicted_abs_linear_velocity_stats": descriptive_stats([abs(r["pred_v"]) for r in expert_stop_rows]),
        "predicted_abs_angular_velocity_stats": descriptive_stats([abs(r["pred_omega"]) for r in expert_stop_rows]),
    }


# --- terminal report ----------------------------------------------------------------


def print_report(verdict: dict, loss_trend: dict, stop_breakdown: dict) -> None:
    print(f"\n{verdict['verdict']}")
    print("\nChecks (diagnostic targets, not rover deployment requirements):")
    for name, passed in verdict["checks"].items():
        print(f"  [{'x' if passed else ' '}] {name}")
    print("\nValues:")
    for key, value in verdict["values"].items():
        print(f"  {key}: {value}")

    print("\nPer-action-dimension loss trend (Part 5):")
    if not loss_trend.get("available"):
        print("  no training_loss_by_action_dim.csv rows found")
    else:
        for key in ("total_loss", "linear_loss", "angular_loss"):
            print(f"  {key}: first-decile mean={loss_trend[f'{key}_first_decile_mean']:.4f}  "
                  f"last-decile mean={loss_trend[f'{key}_last_decile_mean']:.4f}  "
                  f"decreased={loss_trend[f'{key}_decreased']}")

    print("\nStop behavior breakdown on expert-stop frames (Part 6):")
    if stop_breakdown.get("expert_stop_frame_count", 0) == 0:
        print("  no expert-stop frames in this evaluation split")
    else:
        print(f"  expert_stop_frame_count: {stop_breakdown['expert_stop_frame_count']}")
        print(f"  predicted stop/reverse/forward: {stop_breakdown['predicted_stop_count']}/"
              f"{stop_breakdown['predicted_reverse_count']}/{stop_breakdown['predicted_forward_count']}")
        print(f"  predicted |v| stats: {stop_breakdown['predicted_abs_linear_velocity_stats']}")
        print(f"  predicted |omega| stats: {stop_breakdown['predicted_abs_angular_velocity_stats']}")

    if not verdict["passed"]:
        print(
            "\nA heavily overfit model still failing these targets is an INDICATOR of a "
            "pipeline/model/action-representation problem, not merely insufficient data."
        )
    else:
        print(
            "\nMemorization succeeded -- this INDICATES the current problem (on the real held-out "
            "evaluation) is primarily generalization/data, not a fitting/pipeline problem."
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    eval_summary_path = args.evaluation_dir / "summary.json"
    eval_csv_path = args.evaluation_dir / "failure_analysis.csv"
    loss_csv_path = args.training_dir / "training_loss_by_action_dim.csv"
    for path in (eval_summary_path, eval_csv_path):
        if not path.is_file():
            print(f"CONFIGURATION ERROR: not found: {path}")
            return 2

    eval_summary = json.loads(eval_summary_path.read_text(encoding="utf-8"))
    eval_rows = load_failure_rows(eval_csv_path)

    expert_omega = [r["expert_omega"] for r in eval_rows]
    pred_omega = [r["pred_omega"] for r in eval_rows]
    expert_v = [r["expert_v"] for r in eval_rows]
    pred_v = [r["pred_v"] for r in eval_rows]
    angular_correlation = pearson_correlation(expert_omega, pred_omega)
    linear_correlation = pearson_correlation(expert_v, pred_v)

    verdict = memorization_verdict(eval_summary, angular_correlation)
    verdict["linear_correlation"] = linear_correlation

    if loss_csv_path.is_file():
        loss_trend = action_dim_loss_trend(load_action_dim_loss_rows(loss_csv_path))
    else:
        loss_trend = {"available": False, "reason": f"not found: {loss_csv_path}"}

    stop_breakdown = stop_behavior_breakdown(eval_rows)

    output_dir = args.output or (ROOT / "outputs" / "vla" / "analysis" / "memorization_test")
    ensure_dir(output_dir)
    report = {
        "memorization_verdict": verdict, "action_dim_loss_trend": loss_trend,
        "stop_behavior_breakdown": stop_breakdown,
        "training_dir": str(args.training_dir), "evaluation_dir": str(args.evaluation_dir),
    }
    write_json(report, output_dir / "report.json")

    print_report(verdict, loss_trend, stop_breakdown)
    print(f"\nWrote: {output_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
