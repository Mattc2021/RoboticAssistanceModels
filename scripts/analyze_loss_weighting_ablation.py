"""Parts 5/6 of the targeted continuous-action loss-weighting investigation: compare the
four tiny memorization-split ablation variants (A/B/C/D, each trained+evaluated by
scripts/train_rover_vla.py + scripts/evaluate_rover_vla.py onto
outputs/vla/evaluation/loss_weighting_ablation_<name>), and select one weighting recipe
(or reject all of them) by the task's explicit, documented rule.

Reads ONLY each variant's own summary.json + failure_analysis.csv -- never re-runs
inference, never touches a checkpoint or dataset. Reuses vla.evaluation's own
_angular_class (same 0.05 rad/s deadband as the rest of this project) and
analysis.common's angular_near_zero_diagnostic rather than reimplementing either.

    python scripts/analyze_loss_weighting_ablation.py \\
        --variant A=outputs/vla/evaluation/loss_weighting_ablation_A \\
        --variant B=outputs/vla/evaluation/loss_weighting_ablation_B \\
        --variant C=outputs/vla/evaluation/loss_weighting_ablation_C \\
        --variant D=outputs/vla/evaluation/loss_weighting_ablation_D \\
        --output outputs/vla/evaluation/loss_weighting_ablation_comparison
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis.common import angular_near_zero_diagnostic, ensure_dir, pearson_correlation, write_csv_table, write_json
from vla.evaluation import _angular_class  # noqa: F401 -- see module docstring; same deadband as the rest of the pipeline

# Part 6's pass bar for "preserving turning": corr(omega) must stay above this for a
# candidate to even be considered -- below it, turning itself is already broken.
CORR_OMEGA_MIN = 0.95


def load_summary(path: Path) -> dict:
    return json.loads((Path(path) / "summary.json").read_text(encoding="utf-8"))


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


def direction_breakdown(rows: list[dict], *, threshold: float = 0.05) -> dict:
    """Part 5's "do not destroy turning while fixing zero" check: splits frames by the
    RAW expert omega sign/magnitude into three disjoint groups and reports each group's own
    angular error and class-agreement rate (via _angular_class, so "agreement" here means
    the SAME left/straight/right deadband classification the rest of the pipeline uses --
    not a separate ad hoc definition)."""

    def _summarize(subset: list[dict]) -> dict:
        if not subset:
            return {"count": 0}
        errors = [abs(r["pred_omega"] - r["expert_omega"]) for r in subset]
        agree = sum(1 for r in subset if _angular_class(r["pred_omega"]) == _angular_class(r["expert_omega"]))
        return {
            "count": len(subset),
            "angular_mae": sum(errors) / len(errors),
            "mean_pred_omega": sum(r["pred_omega"] for r in subset) / len(subset),
            "class_agreement_rate": agree / len(subset),
        }

    right_turn = [r for r in rows if r["expert_omega"] < -threshold]
    near_zero = [r for r in rows if abs(r["expert_omega"]) <= threshold]
    left_turn = [r for r in rows if r["expert_omega"] > threshold]
    return {
        "expert_omega_lt_neg0.05": _summarize(right_turn),
        "expert_omega_near_zero": _summarize(near_zero),
        "expert_omega_gt_pos0.05": _summarize(left_turn),
    }


def load_variant_metrics(name: str, eval_dir: Path) -> dict:
    """Part 5's full per-variant metrics bundle, assembled entirely from files
    scripts/evaluate_rover_vla.py already wrote."""
    eval_dir = Path(eval_dir)
    summary = load_summary(eval_dir)
    rows = load_frame_rows(eval_dir / "failure_analysis.csv")
    failure_counts = summary.get("failure_counts") or {}

    expert_v = [r["expert_v"] for r in rows]
    pred_v = [r["pred_v"] for r in rows]
    expert_omega = [r["expert_omega"] for r in rows]
    pred_omega = [r["pred_omega"] for r in rows]

    return {
        "variant": name,
        "eval_dir": str(eval_dir),
        "num_frames": summary.get("num_frames") or len(rows),
        "linear_mae": summary.get("mae_linear_velocity"),
        "angular_mae": summary.get("mae_angular_velocity"),
        "turn_agreement": summary.get("turn_direction_agreement"),
        "stop_accuracy": summary.get("stop_accuracy"),
        "corr_v": pearson_correlation(expert_v, pred_v),
        "corr_omega": pearson_correlation(expert_omega, pred_omega),
        "wrong_turn_count": failure_counts.get("WRONG_TURN_DIRECTION", 0),
        "fail_to_stop_count": failure_counts.get("FAIL_TO_STOP", 0),
        "near_zero_omega_diagnostic": angular_near_zero_diagnostic(rows),
        "direction_breakdown": direction_breakdown(rows),
    }


def select_weighting_recipe(variants: list[dict]) -> dict:
    """Part 6's explicit, documented selection rule -- NOT a weighted score (the task asks
    for a qualitative preference rule here, unlike Part 5 of the prior full-dataset task).

    A variant (B/C/D only -- the control A is never itself "selected", it is the baseline
    everything else is compared against) is an ELIGIBLE candidate only if, relative to A:
      - corr(omega) stays > CORR_OMEGA_MIN (0.95) -- turning isn't already broken
      - turn_agreement is maintained or improved (>= A's, allowing a small 1% numerical-noise
        tolerance -- see TURN_AGREEMENT_NOISE_TOLERANCE)
      - linear_mae is not materially worsened (<= A's * (1 + LINEAR_MAE_REGRESSION_TOLERANCE))
    Among eligible candidates, the winner is the one with the LOWEST median |pred omega| on
    near-zero-expert-omega frames (Part 6's primary ask: "reduces median |pred omega| on
    zero-omega frames"), with stop_accuracy as the documented tie-break (never the primary
    criterion, per the task's explicit "do NOT choose purely by stop accuracy").

    If no candidate is eligible, returns a LOSS WEIGHTING REJECTED verdict and keeps A."""
    by_name = {v["variant"]: v for v in variants}
    control = by_name.get("A")
    if control is None:
        raise ValueError("variant 'A' (control) is required to evaluate relative improvement")

    TURN_AGREEMENT_NOISE_TOLERANCE = 0.01
    LINEAR_MAE_REGRESSION_TOLERANCE = 0.25  # 25% relative -- linear MAE is a secondary metric here

    eligible: list[dict] = []
    rejected: dict[str, str] = {}
    for v in variants:
        name = v["variant"]
        if name == "A":
            continue
        reasons = []
        if v["corr_omega"] is None or v["corr_omega"] <= CORR_OMEGA_MIN:
            reasons.append(f"corr(omega)={v['corr_omega']} <= {CORR_OMEGA_MIN}")
        if v["turn_agreement"] is None or control["turn_agreement"] is None or \
                v["turn_agreement"] < control["turn_agreement"] - TURN_AGREEMENT_NOISE_TOLERANCE:
            reasons.append(f"turn_agreement={v['turn_agreement']} worse than control={control['turn_agreement']}")
        if v["linear_mae"] is None or control["linear_mae"] is None or \
                v["linear_mae"] > control["linear_mae"] * (1 + LINEAR_MAE_REGRESSION_TOLERANCE):
            reasons.append(f"linear_mae={v['linear_mae']} regresses vs control={control['linear_mae']}")
        if reasons:
            rejected[name] = "; ".join(reasons)
        else:
            eligible.append(v)

    if not eligible:
        return {
            "verdict": "LOSS WEIGHTING REJECTED",
            "selected_variant": "A",
            "reason": "no candidate variant preserved turning (corr(omega)/turn_agreement) and linear MAE "
                      "relative to the control -- keeping baseline control A",
            "rejected": rejected,
        }

    def _median_abs_pred_omega_near_zero(v: dict) -> float:
        diag = v["near_zero_omega_diagnostic"]
        return diag.get("median_abs_pred_omega", float("inf")) if diag.get("count", 0) else float("inf")

    eligible.sort(key=lambda v: (_median_abs_pred_omega_near_zero(v), -(v["stop_accuracy"] or 0.0)))
    winner = eligible[0]
    return {
        "verdict": "LOSS WEIGHTING SELECTED",
        "selected_variant": winner["variant"],
        "reason": f"lowest median |pred omega| on near-zero-expert-omega frames "
                  f"({_median_abs_pred_omega_near_zero(winner):.4f}) among eligible candidates "
                  f"{[v['variant'] for v in eligible]} (ties broken by higher stop_accuracy)",
        "rejected": rejected,
        "eligible_variants": [v["variant"] for v in eligible],
    }


COMPARISON_CSV_FIELDS = (
    "variant", "linear_mae", "angular_mae", "turn_agreement", "stop_accuracy", "corr_v", "corr_omega",
    "wrong_turn_count", "fail_to_stop_count", "near_zero_count", "near_zero_mean_abs_pred_omega",
    "near_zero_median_abs_pred_omega", "near_zero_pct_le_0.05", "near_zero_pct_le_0.10",
)


def to_comparison_row(v: dict) -> dict:
    diag = v["near_zero_omega_diagnostic"]
    return {
        "variant": v["variant"], "linear_mae": v["linear_mae"], "angular_mae": v["angular_mae"],
        "turn_agreement": v["turn_agreement"], "stop_accuracy": v["stop_accuracy"],
        "corr_v": v["corr_v"], "corr_omega": v["corr_omega"],
        "wrong_turn_count": v["wrong_turn_count"], "fail_to_stop_count": v["fail_to_stop_count"],
        "near_zero_count": diag.get("count", 0),
        "near_zero_mean_abs_pred_omega": diag.get("mean_abs_pred_omega"),
        "near_zero_median_abs_pred_omega": diag.get("median_abs_pred_omega"),
        "near_zero_pct_le_0.05": diag.get("pct_abs_pred_omega_le_0.05"),
        "near_zero_pct_le_0.10": diag.get("pct_abs_pred_omega_le_0.10"),
    }


def parse_variant_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(f"expected NAME=EVAL_DIR, got {value!r}")
    name, _, path = value.partition("=")
    return name, Path(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", dest="variants", action="append", type=parse_variant_arg, required=True,
                         help="NAME=EVAL_DIR, repeatable; EVAL_DIR must contain summary.json + failure_analysis.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    all_metrics = []
    for name, eval_dir in args.variants:
        if not (eval_dir / "summary.json").is_file():
            print(f"CONFIGURATION ERROR: not found: {eval_dir / 'summary.json'}")
            return 2
        all_metrics.append(load_variant_metrics(name, eval_dir))

    selection = select_weighting_recipe(all_metrics)

    output_dir = ensure_dir(args.output)
    comparison_rows = [to_comparison_row(v) for v in sorted(all_metrics, key=lambda v: v["variant"])]
    write_csv_table(comparison_rows, output_dir / "ablation_comparison.csv", fieldnames=list(COMPARISON_CSV_FIELDS))
    write_json({"variants": all_metrics, "selection": selection}, output_dir / "report.json")

    print("Per-variant metrics:")
    for v in sorted(all_metrics, key=lambda x: x["variant"]):
        diag = v["near_zero_omega_diagnostic"]
        print(f"  {v['variant']}: linear_mae={v['linear_mae']:.4f} angular_mae={v['angular_mae']:.4f} "
              f"turn_agr={v['turn_agreement']:.3f} stop_acc={v['stop_accuracy']:.3f} "
              f"corr_v={v['corr_v']:.3f} corr_omega={v['corr_omega']:.3f} "
              f"wrong_turn={v['wrong_turn_count']} fail_to_stop={v['fail_to_stop_count']} "
              f"near_zero_median|pred omega|={diag.get('median_abs_pred_omega', float('nan')):.4f}")
    print(f"\n{selection['verdict']}: {selection['selected_variant']}")
    print(f"Reason: {selection['reason']}")
    if selection.get("rejected"):
        print("Rejected candidates:")
        for name, reason in selection["rejected"].items():
            print(f"  {name}: {reason}")
    print(f"\nWrote: {output_dir / 'ablation_comparison.csv'}")
    print(f"Wrote: {output_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
