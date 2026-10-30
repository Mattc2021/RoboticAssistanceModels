"""Parts 6/7/8 of the full-dataset continuous-action SmolVLA production run: deeper,
single-checkpoint analysis of whichever checkpoint
scripts/analyze_production_checkpoints.py selected as the deployment candidate.

Reads ONLY what scripts/evaluate_rover_vla.py already wrote for each of the (up to three)
eval runs on that one checkpoint -- fixed-noise/test, stochastic/test, fixed-noise/train.
Never re-runs inference, never touches a checkpoint or dataset.

    python scripts/analyze_best_checkpoint.py \\
        --fixed-test outputs/vla/evaluation/full_episode_v1_run1_best_fixed \\
        --stochastic-test outputs/vla/evaluation/full_episode_v1_run1_best_stochastic \\
        --fixed-train outputs/vla/evaluation/full_episode_v1_run1_best_train \\
        --output outputs/vla/evaluation/full_episode_v1_run1_best_checkpoint_analysis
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

from analysis.common import ensure_dir, pearson_correlation, write_csv_table, write_json
from vla.evaluation import _angular_class, _motion_category  # see analyze_production_checkpoints.py's note

ANGULAR_CLASSES = ("left", "straight", "right")
MOTION_CLASSES = ("forward", "stop", "reverse")

# Same pre-established pass-criteria thresholds reused throughout this investigation.
ANGULAR_MAE_TARGET = 0.20
OMEGA_CORRELATION_TARGET = 0.95
TURN_AGREEMENT_TARGET = 0.80
STOP_ACCURACY_TARGET = 0.70
# Documented judgment call for Part 8's GOOD/BAD split classification: a split counts as
# "GOOD" if it clears a MAJORITY (3 of 4) of the established pass thresholds -- not all 4
# (that's the stricter full-PASS bar used elsewhere), since Part 8's purpose is narrower:
# distinguishing underfitting from a generalization gap, not a deployment go/no-go.
GOOD_SPLIT_THRESHOLDS_REQUIRED = 3


def load_summary(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_frame_rows(csv_path: Path) -> list[dict]:
    with Path(csv_path).open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [
            {
                "pred_v": float(row["pred_v"]), "pred_omega": float(row["pred_omega"]),
                "expert_v": float(row["expert_v"]), "expert_omega": float(row["expert_omega"]),
            }
            for row in reader
        ]


def confusion_matrix(rows: list[dict], *, expert_key: str, pred_key: str, classify_fn, classes: tuple[str, ...]) -> dict:
    """Raw counts AND row-normalized percentages (each row = one EXPERT class's frames,
    columns = what the policy predicted for them -- the standard confusion-matrix
    convention: each row sums to 100%, or to 0 frames if the expert class never occurred)."""
    counts = {c: {c2: 0 for c2 in classes} for c in classes}
    for r in rows:
        expert_class = classify_fn(r[expert_key])
        pred_class = classify_fn(r[pred_key])
        counts[expert_class][pred_class] += 1

    percentages = {}
    for c in classes:
        row_total = sum(counts[c].values())
        percentages[c] = {c2: (counts[c][c2] / row_total * 100 if row_total else None) for c2 in classes}
    return {"classes": list(classes), "counts": counts, "row_normalized_percentages": percentages}


def build_confusion_matrices(eval_dir: Path) -> dict:
    """Part 6: angular (left/straight/right) and motion (forward/stop/reverse) confusion
    matrices for the fixed-noise test-split evaluation of the selected best checkpoint."""
    rows = load_frame_rows(Path(eval_dir) / "failure_analysis.csv")
    angular_cm = confusion_matrix(rows, expert_key="expert_omega", pred_key="pred_omega",
                                   classify_fn=_angular_class, classes=ANGULAR_CLASSES)
    motion_cm = confusion_matrix(rows, expert_key="expert_v", pred_key="pred_v",
                                  classify_fn=_motion_category, classes=MOTION_CLASSES)
    return {"angular_confusion_matrix": angular_cm, "motion_confusion_matrix": motion_cm}


def fixed_vs_stochastic_comparison(fixed_summary: dict, stochastic_summary: dict) -> list[dict]:
    """Part 7: compares the fixed-noise (seed=42) result against the 30-sample stochastic
    mean-prediction result on the same held-out split. The stochastic-only diagnostics
    (mean_prediction_std_v/omega, angular_sign_consistency, stop_move_consistency) have no
    fixed-noise counterpart -- reported with fixed=None rather than omitted, so the table
    shape is self-documenting."""
    paired_fields = (
        ("linear_mae", "mae_linear_velocity"), ("angular_mae", "mae_angular_velocity"),
        ("turn_agreement", "turn_direction_agreement"), ("stop_accuracy", "stop_accuracy"),
        ("latency_ms", "median_inference_latency_ms"),
    )
    rows = [
        {"metric": label, "fixed_noise": fixed_summary.get(key), "stochastic_mean_prediction": stochastic_summary.get(key)}
        for label, key in paired_fields
    ]
    stochastic_only_fields = (
        "mean_prediction_std_v", "mean_prediction_std_omega", "angular_sign_consistency", "stop_move_consistency",
    )
    for key in stochastic_only_fields:
        rows.append({"metric": key, "fixed_noise": None, "stochastic_mean_prediction": stochastic_summary.get(key)})
    return rows


def classify_split_quality(metrics: dict) -> bool:
    """Part 8's per-split GOOD/BAD call: GOOD if at least GOOD_SPLIT_THRESHOLDS_REQUIRED of
    the 4 established pass-criteria thresholds are met on that split alone."""
    checks = (
        metrics.get("angular_mae") is not None and metrics["angular_mae"] < ANGULAR_MAE_TARGET,
        metrics.get("corr_omega") is not None and metrics["corr_omega"] > OMEGA_CORRELATION_TARGET,
        metrics.get("turn_agreement") is not None and metrics["turn_agreement"] > TURN_AGREEMENT_TARGET,
        metrics.get("stop_accuracy") is not None and metrics["stop_accuracy"] > STOP_ACCURACY_TARGET,
    )
    return sum(checks) >= GOOD_SPLIT_THRESHOLDS_REQUIRED


def train_vs_test_rows(train_eval_dir: Path, test_eval_dir: Path) -> tuple[list[dict], dict, dict]:
    """Part 8: builds the train-vs-test metric table plus each split's own corr(v)/corr(omega)
    (computed from each split's failure_analysis.csv, same as the production comparison
    script) and returns (rows, train_metrics, test_metrics) so the caller can classify."""

    def _metrics_for(eval_dir: Path) -> dict:
        summary = load_summary(Path(eval_dir) / "summary.json")
        rows = load_frame_rows(Path(eval_dir) / "failure_analysis.csv")
        failure_counts = summary.get("failure_counts") or {}
        num_frames = summary.get("num_frames") or len(rows)
        wrong_turn_count = failure_counts.get("WRONG_TURN_DIRECTION", 0)
        fail_to_stop_count = failure_counts.get("FAIL_TO_STOP", 0)
        return {
            "linear_mae": summary.get("mae_linear_velocity"),
            "angular_mae": summary.get("mae_angular_velocity"),
            "turn_agreement": summary.get("turn_direction_agreement"),
            "motion_agreement": summary.get("motion_category_agreement"),
            "stop_accuracy": summary.get("stop_accuracy"),
            "corr_v": pearson_correlation([r["expert_v"] for r in rows], [r["pred_v"] for r in rows]),
            "corr_omega": pearson_correlation([r["expert_omega"] for r in rows], [r["pred_omega"] for r in rows]),
            "wrong_turn_rate": (wrong_turn_count / num_frames) if num_frames else None,
            "fail_to_stop_rate": (fail_to_stop_count / num_frames) if num_frames else None,
        }

    train_metrics = _metrics_for(train_eval_dir)
    test_metrics = _metrics_for(test_eval_dir)
    fields = ("linear_mae", "angular_mae", "turn_agreement", "motion_agreement", "stop_accuracy",
              "corr_v", "corr_omega", "wrong_turn_rate", "fail_to_stop_rate")
    rows = [{"metric": f, "train": train_metrics[f], "test": test_metrics[f]} for f in fields]
    return rows, train_metrics, test_metrics


def train_vs_test_verdict(train_metrics: dict, test_metrics: dict) -> str:
    train_good = classify_split_quality(train_metrics)
    test_good = classify_split_quality(test_metrics)
    if train_good and test_good:
        return "TRAIN GOOD + TEST GOOD"
    if train_good and not test_good:
        return "TRAIN GOOD + TEST BAD"
    if not train_good and not test_good:
        return "TRAIN BAD + TEST BAD"
    # Not one of the task's three named categories -- flagged explicitly rather than forced
    # into the nearest bucket, since a model generalizing BETTER than it fits its own
    # training data would be a surprising result worth a human look, not a labeling choice.
    return "TRAIN BAD + TEST GOOD (unexpected -- not one of the task's named categories)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixed-test", type=Path, required=True, help="eval dir: fixed-noise evaluation on the test split")
    parser.add_argument("--stochastic-test", type=Path, default=None, help="eval dir: num_noise_samples=30 evaluation on the test split")
    parser.add_argument("--fixed-train", type=Path, default=None, help="eval dir: fixed-noise evaluation on the train split")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    for label, path in (("--fixed-test", args.fixed_test), ("--stochastic-test", args.stochastic_test), ("--fixed-train", args.fixed_train)):
        if path is not None and not (path / "summary.json").is_file():
            print(f"CONFIGURATION ERROR: {label} eval dir has no summary.json: {path}")
            return 2

    output_dir = ensure_dir(args.output)
    report: dict = {}

    print("=== Part 6: confusion matrices (fixed-noise, test split, selected best checkpoint) ===")
    confusion = build_confusion_matrices(args.fixed_test)
    report["confusion_matrices"] = confusion
    for name in ("angular_confusion_matrix", "motion_confusion_matrix"):
        cm = confusion[name]
        print(f"  {name}: counts={cm['counts']}")
    write_json(confusion, output_dir / "confusion_matrices.json")
    print(f"Wrote: {output_dir / 'confusion_matrices.json'}")

    if args.stochastic_test is not None:
        print("\n=== Part 7: fixed-noise vs. stochastic (30-sample) robustness ===")
        fixed_summary = load_summary(args.fixed_test / "summary.json")
        stochastic_summary = load_summary(args.stochastic_test / "summary.json")
        comparison_rows = fixed_vs_stochastic_comparison(fixed_summary, stochastic_summary)
        for row in comparison_rows:
            print(f"  {row['metric']}: fixed={row['fixed_noise']}  stochastic={row['stochastic_mean_prediction']}")
        write_csv_table(comparison_rows, output_dir / "fixed_vs_stochastic.csv", fieldnames=["metric", "fixed_noise", "stochastic_mean_prediction"])
        report["fixed_vs_stochastic"] = comparison_rows
        print(f"Wrote: {output_dir / 'fixed_vs_stochastic.csv'}")
        print("NOTE: this 30-sample mean is a robustness diagnostic only -- NOT the intended deployed controller.")

    if args.fixed_train is not None:
        print("\n=== Part 8: train-split vs. test-split (underfitting vs. generalization check) ===")
        rows, train_metrics, test_metrics = train_vs_test_rows(args.fixed_train, args.fixed_test)
        verdict = train_vs_test_verdict(train_metrics, test_metrics)
        for row in rows:
            print(f"  {row['metric']:>18}  train={row['train']}  test={row['test']}")
        print(f"\n{verdict}")
        write_csv_table(rows, output_dir / "train_vs_test.csv", fieldnames=["metric", "train", "test"])
        report["train_vs_test"] = {"rows": rows, "verdict": verdict, "train_metrics": train_metrics, "test_metrics": test_metrics}
        print(f"Wrote: {output_dir / 'train_vs_test.csv'}")

    write_json(report, output_dir / "report.json")
    print(f"\nWrote: {output_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
