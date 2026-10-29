"""Train-vs-test comparison for a single SmolVLA checkpoint, to tell apart a
fitting/training problem from a generalization/data problem.

    python scripts/compare_train_test_generalization.py \\
        --train-evaluation-dir outputs/vla/evaluation/full_episode_v1_chunk10_2500_train_fixed \\
        --test-evaluation-dir outputs/vla/evaluation/full_episode_v1_chunk10_2500_fixed \\
        --output outputs/vla/analysis/train_test_comparison/full_episode_v1_chunk10_2500

Reads only what scripts/evaluate_rover_vla.py already wrote for each run
(summary.json + failure_analysis.csv) -- never touches the checkpoint,
dataset, split manifests, or training code. Schema 1.0/3.0 body-space
actions only (pred_v/pred_omega/expert_v/expert_omega columns); a
wheel-velocity (schema 2.0) failure_analysis.csv is rejected with a clear
error, never silently reinterpreted.

Interpretation categories (A/B/C) are a documented heuristic over the
metrics actually computed here -- never a claim of root cause beyond that
classification:

    A. TRAIN BAD + TEST BAD  -> fitting/training/action-representation problem
    B. TRAIN GOOD + TEST BAD -> generalization/data problem
    C. TRAIN GOOD + TEST GOOD -> evaluator or deployment concern instead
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

from analysis.common import descriptive_stats, ensure_dir, pearson_correlation, write_csv_table, write_json
from analysis.vla_action_distribution import LEFT_TURN_LABEL, RIGHT_TURN_LABEL, Thresholds, classify_angular, classify_linear

REQUIRED_COLUMNS = ("pred_v", "pred_omega", "expert_v", "expert_omega")
ANGULAR_LABELS = (RIGHT_TURN_LABEL, "straight", LEFT_TURN_LABEL)
LINEAR_LABELS = ("reverse", "stop", "forward")
_ANGULAR_CLASS_TO_LABEL = {"negative": RIGHT_TURN_LABEL, "straight": "straight", "positive": LEFT_TURN_LABEL}

# Diagnostic heuristic thresholds, documented rather than hidden -- not a formal study, and
# every conclusion built on them is phrased as a classification label, not a root cause.
GOOD_TURN_AGREEMENT = 0.5
GOOD_MOTION_AGREEMENT = 0.5
GOOD_STOP_ACCURACY = 0.3


class MissingPredictionColumnsError(ValueError):
    pass


def load_rows(failure_analysis_path: Path) -> list[dict]:
    with Path(failure_analysis_path).open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        missing = [c for c in REQUIRED_COLUMNS if c not in fieldnames]
        if missing:
            raise MissingPredictionColumnsError(
                f"{failure_analysis_path} is missing required column(s) {missing}. This tool only "
                f"compares schema 1.0/3.0's body-space columns {list(REQUIRED_COLUMNS)} -- a "
                "wheel-velocity (schema 2.0) failure_analysis.csv is not supported here."
            )
        return [
            {
                "pred_v": float(row["pred_v"]), "pred_omega": float(row["pred_omega"]),
                "expert_v": float(row["expert_v"]), "expert_omega": float(row["expert_omega"]),
                "failure_category": row.get("failure_category") or "",
            }
            for row in reader
        ]


def distribution_block(rows: list[dict], thresholds: Thresholds) -> dict:
    expert_v = [r["expert_v"] for r in rows]
    pred_v = [r["pred_v"] for r in rows]
    expert_omega = [r["expert_omega"] for r in rows]
    pred_omega = [r["pred_omega"] for r in rows]

    expert_angular = [_ANGULAR_CLASS_TO_LABEL[classify_angular(o, thresholds)] for o in expert_omega]
    pred_angular = [_ANGULAR_CLASS_TO_LABEL[classify_angular(o, thresholds)] for o in pred_omega]
    expert_linear = [classify_linear(v, thresholds) for v in expert_v]
    pred_linear = [classify_linear(v, thresholds) for v in pred_v]

    return {
        "expert_angular_distribution": {
            "counts": {label: expert_angular.count(label) for label in ANGULAR_LABELS},
            "stats": descriptive_stats(expert_omega),
        },
        "predicted_angular_distribution": {
            "counts": {label: pred_angular.count(label) for label in ANGULAR_LABELS},
            "stats": descriptive_stats(pred_omega),
        },
        "expert_linear_distribution": {
            "counts": {label: expert_linear.count(label) for label in LINEAR_LABELS},
            "stats": descriptive_stats(expert_v),
        },
        "predicted_linear_distribution": {
            "counts": {label: pred_linear.count(label) for label in LINEAR_LABELS},
            "stats": descriptive_stats(pred_v),
        },
        "correlation": {
            "linear": pearson_correlation(expert_v, pred_v),
            "angular": pearson_correlation(expert_omega, pred_omega),
        },
    }


_COMPARISON_METRICS = (
    ("linear_mae", "mae_linear_velocity"),
    ("angular_mae", "mae_angular_velocity"),
    ("turn_agreement", "turn_direction_agreement"),
    ("motion_agreement", "motion_category_agreement"),
    ("stop_accuracy", "stop_accuracy"),
    ("reverse_accuracy", "reverse_accuracy"),
)


def comparison_table(train_summary: dict, test_summary: dict) -> list[dict]:
    rows = []
    for label, key in _COMPARISON_METRICS:
        rows.append({"metric": label, "train": train_summary.get(key), "test": test_summary.get(key)})

    for category_label, failure_key in (("wrong_turn", "WRONG_TURN_DIRECTION"), ("fail_to_stop", "FAIL_TO_STOP")):
        train_count = train_summary.get("failure_counts", {}).get(failure_key)
        test_count = test_summary.get("failure_counts", {}).get(failure_key)
        train_n = train_summary.get("num_frames") or 0
        test_n = test_summary.get("num_frames") or 0
        rows.append({"metric": f"{category_label}_count", "train": train_count, "test": test_count})
        rows.append({
            "metric": f"{category_label}_rate",
            "train": (train_count / train_n) if (train_count is not None and train_n) else None,
            "test": (test_count / test_n) if (test_count is not None and test_n) else None,
        })
    return rows


def _is_good(summary: dict) -> Optional[bool]:
    """Diagnostic heuristic only (see GOOD_*_AGREEMENT/ACCURACY constants) -- None when there's
    not enough information in this summary.json to judge either way."""
    checks = []
    if summary.get("turn_direction_agreement") is not None:
        checks.append(summary["turn_direction_agreement"] >= GOOD_TURN_AGREEMENT)
    if summary.get("motion_category_agreement") is not None:
        checks.append(summary["motion_category_agreement"] >= GOOD_MOTION_AGREEMENT)
    if summary.get("stop_accuracy") is not None:
        checks.append(summary["stop_accuracy"] >= GOOD_STOP_ACCURACY)
    if not checks:
        return None
    return all(checks)


def classify_generalization(train_summary: dict, test_summary: dict) -> dict:
    train_good = _is_good(train_summary)
    test_good = _is_good(test_summary)
    if train_good is None or test_good is None:
        category, interpretation = "INCONCLUSIVE", "not enough metrics available in one or both summary.json files"
    elif not train_good and not test_good:
        category = "A"
        interpretation = "TRAIN BAD + TEST BAD -> fitting/training/action-representation problem"
    elif train_good and not test_good:
        category = "B"
        interpretation = "TRAIN GOOD + TEST BAD -> generalization/data problem"
    elif train_good and test_good:
        category = "C"
        interpretation = "TRAIN GOOD + TEST GOOD -> evaluator or deployment concern instead"
    else:
        category = "INCONCLUSIVE"
        interpretation = "TRAIN BAD + TEST GOOD -- unexpected combination, not one of the three expected categories"
    return {
        "train_good": train_good, "test_good": test_good,
        "category": category, "interpretation": interpretation,
        "heuristic_thresholds": {
            "turn_agreement": GOOD_TURN_AGREEMENT, "motion_agreement": GOOD_MOTION_AGREEMENT,
            "stop_accuracy": GOOD_STOP_ACCURACY,
        },
    }


def print_terminal_summary(table: list[dict], distributions: dict, classification: dict) -> None:
    print(f"{'metric':<24}{'train':>14}{'test':>14}")
    print("-" * 52)
    for row in table:
        train_v = row["train"]
        test_v = row["test"]
        train_s = "n/a" if train_v is None else (f"{train_v:.4f}" if isinstance(train_v, float) else str(train_v))
        test_s = "n/a" if test_v is None else (f"{test_v:.4f}" if isinstance(test_v, float) else str(test_v))
        print(f"{row['metric']:<24}{train_s:>14}{test_s:>14}")

    for split in ("train", "test"):
        corr = distributions[split]["correlation"]
        print(f"\n{split.upper()} correlation: corr(expert_v, pred_v)={corr['linear']}   "
              f"corr(expert_omega, pred_omega)={corr['angular']}")

    print(f"\nCLASSIFICATION: {classification['category']}")
    print(f"  {classification['interpretation']}")
    print(f"  train_good={classification['train_good']}  test_good={classification['test_good']} "
          f"(heuristic thresholds: {classification['heuristic_thresholds']})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-evaluation-dir", type=Path, required=True)
    parser.add_argument("--test-evaluation-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    train_summary_path = args.train_evaluation_dir / "summary.json"
    test_summary_path = args.test_evaluation_dir / "summary.json"
    train_csv_path = args.train_evaluation_dir / "failure_analysis.csv"
    test_csv_path = args.test_evaluation_dir / "failure_analysis.csv"
    for path in (train_summary_path, test_summary_path, train_csv_path, test_csv_path):
        if not path.is_file():
            print(f"CONFIGURATION ERROR: not found: {path}")
            return 2

    train_summary = json.loads(train_summary_path.read_text(encoding="utf-8"))
    test_summary = json.loads(test_summary_path.read_text(encoding="utf-8"))
    try:
        train_rows = load_rows(train_csv_path)
        test_rows = load_rows(test_csv_path)
    except MissingPredictionColumnsError as exc:
        print(f"CONFIGURATION ERROR: {exc}")
        return 2

    thresholds = Thresholds()
    distributions = {
        "train": distribution_block(train_rows, thresholds),
        "test": distribution_block(test_rows, thresholds),
    }
    table = comparison_table(train_summary, test_summary)
    classification = classify_generalization(train_summary, test_summary)

    output_dir = args.output or (ROOT / "outputs" / "vla" / "analysis" / "train_test_comparison")
    ensure_dir(output_dir)
    write_csv_table(table, output_dir / "train_vs_test_comparison.csv", fieldnames=["metric", "train", "test"])
    write_json(
        {
            "comparison_table": table, "distributions": distributions, "classification": classification,
            "train_evaluation_dir": str(args.train_evaluation_dir), "test_evaluation_dir": str(args.test_evaluation_dir),
        },
        output_dir / "train_vs_test_summary.json",
    )

    print_terminal_summary(table, distributions, classification)
    print(f"\nWrote: {output_dir / 'train_vs_test_comparison.csv'}")
    print(f"Wrote: {output_dir / 'train_vs_test_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
