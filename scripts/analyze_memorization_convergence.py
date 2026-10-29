"""Part 4-6 of the continuous-action memorization follow-up investigation:
does residual angular-velocity-near-zero error keep improving with more
optimization (longer training on the SAME two memorization episodes,
v3's exact masked-action-dim + SmolVLA-optimizer-preset recipe), or has it
plateaued?

Reads ONLY what scripts/train_rover_vla.py / scripts/evaluate_rover_vla.py
already wrote for each checkpoint step -- never touches the checkpoint,
dataset, or training/evaluation code itself.

    python scripts/analyze_memorization_convergence.py \\
        --checkpoint 3000=outputs/vla/evaluation/memorization_overfit_v4_10k_step3000 \\
        --checkpoint 5000=outputs/vla/evaluation/memorization_overfit_v4_10k_step5000 \\
        --checkpoint 7500=outputs/vla/evaluation/memorization_overfit_v4_10k_step7500 \\
        --checkpoint 10000=outputs/vla/evaluation/memorization_overfit_v4_10k_step10000 \\
        --output outputs/vla/analysis/memorization_convergence_v4

Diagnostic-only thresholds below (OMEGA_ZERO_THRESHOLD_RADPS,
ANGULAR_MAE_STRONG_FIT_TARGET, PLATEAU_RELATIVE_IMPROVEMENT_FLOOR, ...) are
documented judgment calls for THIS follow-up experiment, not a formal study
and not rover deployment requirements -- mirrors the existing convention in
analyze_memorization_test.py's STRONG_POSITIVE_CORRELATION constant.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis.common import ensure_dir, pearson_correlation, write_csv_table, write_json

# --- Part 6 decision-rule targets, verbatim from the task spec ---------------------
PASS_ANGULAR_MAE_TARGET = 0.20
PASS_OMEGA_CORRELATION_TARGET = 0.95
PASS_TURN_AGREEMENT_TARGET = 0.80
PASS_STOP_ACCURACY_TARGET = 0.70

# "correlation/MAE remain strong" for the PLATEAU verdict -- reuses this investigation's
# OWN previously-stated success-criteria bar (angular MAE < 0.30, corr(omega) > 0.80),
# not a new number.
STRONG_FIT_ANGULAR_MAE = 0.30
STRONG_FIT_OMEGA_CORRELATION = 0.80

# "plateaus above the deadband" -- a documented judgment call: the near-zero-omega
# metric is still above the stop/turn deadband (0.05 rad/s, see src/vla/evaluation.py's
# STOP_THRESHOLD_RADPS/TURN_DEADBAND_RADPS) AND improved by less than this fraction,
# relative to its first checkpoint's value, by the final checkpoint.
OMEGA_ZERO_DEADBAND_RADPS = 0.05
PLATEAU_RELATIVE_IMPROVEMENT_FLOOR = 0.15

# "degrade with more training" -- a documented judgment call: the final checkpoint is
# worse than the BEST checkpoint seen by more than this relative margin.
DEGRADATION_RELATIVE_MARGIN = 0.05

NEAR_ZERO_PCT_THRESHOLDS = (0.05, 0.10, 0.15, 0.20)

CONVERGENCE_CSV_FIELDS = (
    "step", "linear_mae", "angular_mae", "turn_agreement", "stop_accuracy",
    "omega_correlation", "mean_abs_pred_omega_on_zero_omega", "median_abs_pred_omega_on_zero_omega",
    "wrong_turn_count", "fail_to_stop_count",
)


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


def angular_near_zero_diagnostic(
    rows: list[dict], *, zero_threshold: float = OMEGA_ZERO_DEADBAND_RADPS,
    pct_thresholds: tuple[float, ...] = NEAR_ZERO_PCT_THRESHOLDS,
) -> dict:
    """Part 4's core diagnostic: among frames where the EXPERT's angular
    velocity is itself near zero, how close does the prediction get?"""
    zero_omega_rows = [r for r in rows if abs(r["expert_omega"]) <= zero_threshold]
    if not zero_omega_rows:
        return {"count": 0}
    pred_omegas = [r["pred_omega"] for r in zero_omega_rows]
    abs_pred_omegas = [abs(x) for x in pred_omegas]
    result = {
        "count": len(zero_omega_rows),
        "mean_pred_omega": statistics.mean(pred_omegas),
        "median_pred_omega": statistics.median(pred_omegas),
        "mean_abs_pred_omega": statistics.mean(abs_pred_omegas),
        "median_abs_pred_omega": statistics.median(abs_pred_omegas),
    }
    for t in pct_thresholds:
        key = f"pct_abs_pred_omega_le_{t:.2f}"
        result[key] = sum(1 for a in abs_pred_omegas if a <= t) / len(abs_pred_omegas) * 100
    return result


def stop_vs_straight_breakdown(
    rows: list[dict], *, v_threshold: float = 0.05, omega_threshold: float = OMEGA_ZERO_DEADBAND_RADPS,
) -> dict:
    """Separates near-zero-expert-omega frames into (A) full expert stop
    (|v|<=thresh AND |omega|<=thresh) vs. (B) straight-while-moving
    (|v|>thresh AND |omega|<=thresh), so a residual-omega problem can be
    attributed to stop-specifically vs. general straight-line driving."""

    def _summarize(subset: list[dict]) -> dict:
        if not subset:
            return {"count": 0}
        abs_pred_omegas = [abs(r["pred_omega"]) for r in subset]
        return {
            "count": len(subset),
            "mean_abs_pred_omega": statistics.mean(abs_pred_omegas),
            "median_abs_pred_omega": statistics.median(abs_pred_omegas),
        }

    full_stop = [r for r in rows if abs(r["expert_v"]) <= v_threshold and abs(r["expert_omega"]) <= omega_threshold]
    straight_moving = [r for r in rows if abs(r["expert_v"]) > v_threshold and abs(r["expert_omega"]) <= omega_threshold]
    return {"full_expert_stop": _summarize(full_stop), "straight_while_moving": _summarize(straight_moving)}


def load_checkpoint_metrics(step: int, eval_dir: Path) -> dict:
    summary_path = eval_dir / "summary.json"
    csv_path = eval_dir / "failure_analysis.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(f"not found: {summary_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"not found: {csv_path}")

    eval_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = load_failure_rows(csv_path)

    expert_v = [r["expert_v"] for r in rows]
    pred_v = [r["pred_v"] for r in rows]
    expert_omega = [r["expert_omega"] for r in rows]
    pred_omega = [r["pred_omega"] for r in rows]

    near_zero = angular_near_zero_diagnostic(rows)
    stop_vs_straight = stop_vs_straight_breakdown(rows)
    failure_counts = eval_summary.get("failure_counts", {})

    return {
        "step": step,
        "eval_dir": str(eval_dir),
        "linear_mae": eval_summary.get("mae_linear_velocity"),
        "angular_mae": eval_summary.get("mae_angular_velocity"),
        "turn_agreement": eval_summary.get("turn_direction_agreement"),
        "motion_agreement": eval_summary.get("motion_category_agreement"),
        "stop_accuracy": eval_summary.get("stop_accuracy"),
        "linear_correlation": pearson_correlation(expert_v, pred_v),
        "omega_correlation": pearson_correlation(expert_omega, pred_omega),
        "wrong_turn_count": failure_counts.get("WRONG_TURN_DIRECTION", 0),
        "fail_to_stop_count": failure_counts.get("FAIL_TO_STOP", 0),
        "median_inference_latency_ms": eval_summary.get("median_inference_latency_ms"),
        "angular_near_zero_diagnostic": near_zero,
        "stop_vs_straight_breakdown": stop_vs_straight,
        "mean_abs_pred_omega_on_zero_omega": near_zero.get("mean_abs_pred_omega"),
        "median_abs_pred_omega_on_zero_omega": near_zero.get("median_abs_pred_omega"),
    }


def decision_rule(checkpoint_metrics: list[dict]) -> dict:
    """Part 6's verdict. `checkpoint_metrics` must be sorted ascending by
    step; the LAST entry is treated as the most-trained checkpoint."""
    first, final = checkpoint_metrics[0], checkpoint_metrics[-1]

    pass_checks = {
        "angular_mae_below_target": final["angular_mae"] is not None and final["angular_mae"] < PASS_ANGULAR_MAE_TARGET,
        "omega_correlation_above_target": (
            final["omega_correlation"] is not None and final["omega_correlation"] > PASS_OMEGA_CORRELATION_TARGET
        ),
        "turn_agreement_above_target": (
            final["turn_agreement"] is not None and final["turn_agreement"] > PASS_TURN_AGREEMENT_TARGET
        ),
        "stop_accuracy_above_target": (
            final["stop_accuracy"] is not None and final["stop_accuracy"] > PASS_STOP_ACCURACY_TARGET
        ),
    }
    if all(pass_checks.values()):
        return {
            "verdict": "CONTINUOUS MEMORIZATION PASSED", "basis": "pass_criteria", "checks": pass_checks,
            "recommendation": "Recommend a full-dataset training run with the same corrected recipe.",
        }

    strong_fit = (
        final["angular_mae"] is not None and final["angular_mae"] < STRONG_FIT_ANGULAR_MAE
        and final["omega_correlation"] is not None and final["omega_correlation"] > STRONG_FIT_OMEGA_CORRELATION
    )
    below_turn_target = final["turn_agreement"] is not None and final["turn_agreement"] < PASS_TURN_AGREEMENT_TARGET
    below_stop_target = final["stop_accuracy"] is not None and final["stop_accuracy"] < PASS_STOP_ACCURACY_TARGET

    final_median_omega = final["median_abs_pred_omega_on_zero_omega"]
    first_median_omega = first["median_abs_pred_omega_on_zero_omega"]
    relative_improvement = None
    if final_median_omega is not None and first_median_omega not in (None, 0):
        relative_improvement = (first_median_omega - final_median_omega) / first_median_omega
    plateaued = (
        final_median_omega is not None and final_median_omega > OMEGA_ZERO_DEADBAND_RADPS
        and (relative_improvement is None or relative_improvement < PLATEAU_RELATIVE_IMPROVEMENT_FLOOR)
    )

    if strong_fit and below_turn_target and below_stop_target and plateaued:
        return {
            "verdict": "CONTINUOUS MAGNITUDE CALIBRATION PLATEAU",
            "basis": "plateau_criteria",
            "checks": {
                "strong_fit": strong_fit, "below_turn_target": below_turn_target,
                "below_stop_target": below_stop_target, "near_zero_omega_plateaued": plateaued,
            },
            "near_zero_omega_relative_improvement": relative_improvement,
            "recommendation": (
                "Target angular zero-settling specifically (e.g. a stop/near-deadband loss "
                "term or calibration pass) rather than more training steps."
            ),
        }

    def _best(key: str, better) -> Optional[float]:
        values = [m[key] for m in checkpoint_metrics if m[key] is not None]
        return better(values) if values else None

    best_angular_mae = _best("angular_mae", min)
    best_omega_correlation = _best("omega_correlation", max)
    angular_mae_degraded = (
        final["angular_mae"] is not None and best_angular_mae is not None
        and final["angular_mae"] > best_angular_mae * (1 + DEGRADATION_RELATIVE_MARGIN)
    )
    omega_correlation_degraded = (
        final["omega_correlation"] is not None and best_omega_correlation is not None
        and final["omega_correlation"] < best_omega_correlation * (1 - DEGRADATION_RELATIVE_MARGIN)
    )
    if angular_mae_degraded or omega_correlation_degraded:
        return {
            "verdict": "OVERTRAINING / OPTIMIZATION DEGRADATION",
            "basis": "degradation_criteria",
            "checks": {
                "angular_mae_degraded_from_best": angular_mae_degraded,
                "omega_correlation_degraded_from_best": omega_correlation_degraded,
            },
            "best_angular_mae_seen": best_angular_mae,
            "best_omega_correlation_seen": best_omega_correlation,
            "recommendation": "Back off training steps/learning rate; the longer run is actively hurting fit.",
        }

    # Fourth named outcome (not a generic fallback): none of PASS/PLATEAU/DEGRADATION fit --
    # residual error is neither plateaued nor degrading, just not yet past the PASS bar.
    return {
        "verdict": "CONTINUOUS MEMORIZATION STILL IMPROVING",
        "basis": "still_improving",
        "checks": {**pass_checks, "strong_fit": strong_fit, "plateaued": plateaued,
                   "angular_mae_degraded": angular_mae_degraded, "omega_correlation_degraded": omega_correlation_degraded},
        "recommendation": "Recommend training to 30,000 steps; residual error has not plateaued or degraded.",
    }


def build_plotly_report(checkpoint_metrics: list[dict], verdict: dict, path: Path) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    steps = [m["step"] for m in checkpoint_metrics]
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=(
            "Linear MAE", "Angular MAE", "Turn agreement / Stop accuracy",
            "corr(v) / corr(omega)", "Residual |pred omega| on expert-zero-omega frames",
            "Wrong-turn / fail-to-stop counts",
        ),
    )

    fig.add_trace(go.Scatter(x=steps, y=[m["linear_mae"] for m in checkpoint_metrics],
                              mode="lines+markers", name="linear_mae"), row=1, col=1)
    fig.add_trace(go.Scatter(x=steps, y=[m["angular_mae"] for m in checkpoint_metrics],
                              mode="lines+markers", name="angular_mae"), row=1, col=2)
    fig.add_hline(y=PASS_ANGULAR_MAE_TARGET, line_dash="dot", row=1, col=2,
                  annotation_text=f"PASS target {PASS_ANGULAR_MAE_TARGET}")

    fig.add_trace(go.Scatter(x=steps, y=[m["turn_agreement"] for m in checkpoint_metrics],
                              mode="lines+markers", name="turn_agreement"), row=2, col=1)
    fig.add_trace(go.Scatter(x=steps, y=[m["stop_accuracy"] for m in checkpoint_metrics],
                              mode="lines+markers", name="stop_accuracy"), row=2, col=1)
    fig.add_hline(y=PASS_TURN_AGREEMENT_TARGET, line_dash="dot", row=2, col=1)
    fig.add_hline(y=PASS_STOP_ACCURACY_TARGET, line_dash="dot", row=2, col=1)

    fig.add_trace(go.Scatter(x=steps, y=[m["linear_correlation"] for m in checkpoint_metrics],
                              mode="lines+markers", name="corr(v)"), row=2, col=2)
    fig.add_trace(go.Scatter(x=steps, y=[m["omega_correlation"] for m in checkpoint_metrics],
                              mode="lines+markers", name="corr(omega)"), row=2, col=2)
    fig.add_hline(y=PASS_OMEGA_CORRELATION_TARGET, line_dash="dot", row=2, col=2)

    fig.add_trace(go.Scatter(x=steps, y=[m["mean_abs_pred_omega_on_zero_omega"] for m in checkpoint_metrics],
                              mode="lines+markers", name="mean |pred omega|"), row=3, col=1)
    fig.add_trace(go.Scatter(x=steps, y=[m["median_abs_pred_omega_on_zero_omega"] for m in checkpoint_metrics],
                              mode="lines+markers", name="median |pred omega|"), row=3, col=1)
    fig.add_hline(y=OMEGA_ZERO_DEADBAND_RADPS, line_dash="dot", row=3, col=1,
                  annotation_text=f"deadband {OMEGA_ZERO_DEADBAND_RADPS}")

    fig.add_trace(go.Scatter(x=steps, y=[m["wrong_turn_count"] for m in checkpoint_metrics],
                              mode="lines+markers", name="wrong_turn_count"), row=3, col=2)
    fig.add_trace(go.Scatter(x=steps, y=[m["fail_to_stop_count"] for m in checkpoint_metrics],
                              mode="lines+markers", name="fail_to_stop_count"), row=3, col=2)

    fig.update_xaxes(title_text="training step")
    fig.update_layout(
        height=1000, width=1100,
        title_text=f"Continuous-action memorization convergence -- {verdict['verdict']}",
        showlegend=True,
    )
    ensure_dir(path.parent)
    fig.write_html(str(path))


def parse_checkpoint_arg(value: str) -> tuple[int, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(f"--checkpoint must be STEP=EVAL_DIR, got {value!r}")
    step_str, dir_str = value.split("=", 1)
    return int(step_str), Path(dir_str)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", dest="checkpoints", action="append", type=parse_checkpoint_arg, required=True,
                         help="STEP=EVAL_DIR, repeatable; EVAL_DIR must contain summary.json + failure_analysis.csv")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    checkpoints = sorted(args.checkpoints, key=lambda pair: pair[0])
    checkpoint_metrics = []
    for step, eval_dir in checkpoints:
        try:
            checkpoint_metrics.append(load_checkpoint_metrics(step, eval_dir))
        except FileNotFoundError as exc:
            print(f"CONFIGURATION ERROR: {exc}")
            return 2

    verdict = decision_rule(checkpoint_metrics)

    output_dir = args.output or (ROOT / "outputs" / "vla" / "analysis" / "memorization_convergence")
    ensure_dir(output_dir)

    convergence_rows = [{field: m[field] for field in CONVERGENCE_CSV_FIELDS} for m in checkpoint_metrics]
    write_csv_table(convergence_rows, output_dir / "memorization_convergence.csv", fieldnames=list(CONVERGENCE_CSV_FIELDS))
    build_plotly_report(checkpoint_metrics, verdict, output_dir / "memorization_convergence.html")
    write_json({"verdict": verdict, "checkpoints": checkpoint_metrics}, output_dir / "report.json")

    print("Per-checkpoint metrics:")
    for m in checkpoint_metrics:
        print(
            f"  step={m['step']:>6}  linear_mae={m['linear_mae']:.4f}  angular_mae={m['angular_mae']:.4f}  "
            f"turn_agr={m['turn_agreement']:.3f}  stop_acc={m['stop_accuracy']:.3f}  "
            f"corr_v={m['linear_correlation']:.3f}  corr_omega={m['omega_correlation']:.3f}  "
            f"wrong_turn={m['wrong_turn_count']}  fail_to_stop={m['fail_to_stop_count']}  "
            f"mean|pred_omega|@zero={m['mean_abs_pred_omega_on_zero_omega']:.4f}  "
            f"median|pred_omega|@zero={m['median_abs_pred_omega_on_zero_omega']:.4f}"
        )
        breakdown = m["stop_vs_straight_breakdown"]
        print(f"    full_expert_stop: {breakdown['full_expert_stop']}")
        print(f"    straight_while_moving: {breakdown['straight_while_moving']}")
        near_zero = m["angular_near_zero_diagnostic"]
        pct_keys = [k for k in near_zero if k.startswith("pct_abs_pred_omega_le_")]
        print(f"    near-zero-omega count={near_zero.get('count')}  " +
              "  ".join(f"{k}={near_zero[k]:.1f}%" for k in sorted(pct_keys)))

    print(f"\n{verdict['verdict']}")
    print(f"Recommendation: {verdict['recommendation']}")
    print(f"\nWrote: {output_dir / 'memorization_convergence.csv'}")
    print(f"Wrote: {output_dir / 'memorization_convergence.html'}")
    print(f"Wrote: {output_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
