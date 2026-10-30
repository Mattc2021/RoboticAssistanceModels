"""Parts 3/4/5/9 of the full-dataset continuous-action SmolVLA production run:
compare every evaluated checkpoint from scripts/evaluate_rover_vla.py, select a
deployment candidate by an explicit documented rule, and check for the same
peak-then-regress overtraining pattern seen in the memorization investigation.

Reads ONLY what scripts/evaluate_rover_vla.py already wrote (summary.json +
failure_analysis.csv) for each checkpoint's eval directory -- never re-runs
inference, never touches a checkpoint or dataset.

    python scripts/analyze_production_checkpoints.py \\
        --checkpoint 5000=outputs/vla/evaluation/full_episode_v1_run1_step5000 \\
        --checkpoint 10000=outputs/vla/evaluation/full_episode_v1_run1_step10000 \\
        --checkpoint 15000=outputs/vla/evaluation/full_episode_v1_run1_step15000 \\
        --checkpoint 17500=outputs/vla/evaluation/full_episode_v1_run1_step17500 \\
        --checkpoint 20000=outputs/vla/evaluation/full_episode_v1_run1_step20000 \\
        --output outputs/vla/evaluation/full_episode_v1_run1_checkpoint_comparison
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis.common import (
    angular_near_zero_diagnostic,
    ensure_dir,
    pearson_correlation,
    stop_vs_straight_breakdown,
    write_csv_table,
    write_json,
)
# Reused verbatim from vla.evaluation (not reimplemented) so the class labels used here for
# distributions/confusion matrices are GUARANTEED identical to the thresholds
# turn_direction_agreement/motion_category_agreement were themselves computed with --
# reimplementing the same deadband logic in a second place is exactly the kind of drift bug
# this project has hit before (see CLAUDE.md's Day 1/Day 5 "check the real on-disk format
# before assuming" lessons).
from vla.evaluation import _angular_class, _motion_category  # noqa: F401 (re-exported below)

# --- Part 5's pre-established pass-criteria thresholds, reused for the "engineering review"
# perspective and for Part 8's per-split GOOD/BAD classification -- same constants as
# scripts/compare_production_checkpoints.py / scripts/analyze_memorization_convergence.py.
ANGULAR_MAE_TARGET = 0.20
OMEGA_CORRELATION_TARGET = 0.95
TURN_AGREEMENT_TARGET = 0.80
STOP_ACCURACY_TARGET = 0.70

# Documented judgment call: a near-zero-expert-omega subset below this count is reported as
# "too few frames for a meaningful conclusion" rather than silently given a mean/median.
STRAIGHT_MOVING_MIN_FRAMES = 5

# Documented judgment call for Part 9's verdict: the final checkpoint's weighted score must
# trail the best-seen score by more than this RELATIVE margin (of the best score's magnitude)
# to call it "OVERTRAINING OBSERVED" rather than "INCONCLUSIVE" -- mirrors
# analyze_memorization_convergence.py's DEGRADATION_RELATIVE_MARGIN.
OVERTRAINING_RELATIVE_MARGIN = 0.05

COMPARISON_CSV_FIELDS = (
    "checkpoint_step", "linear_mae", "angular_mae", "turn_agreement", "motion_agreement",
    "stop_accuracy", "reverse_accuracy", "corr_v", "corr_omega", "wrong_turn_count",
    "wrong_turn_rate", "fail_to_stop_count", "fail_to_stop_rate",
    "mean_abs_pred_omega_near_zero", "median_abs_pred_omega_near_zero",
    "near_zero_omega_within_005_rate", "smoothness", "latency_ms",
)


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


def load_checkpoint_eval(step: int, eval_dir: Path) -> dict:
    """Part 2/3's per-checkpoint metrics, assembled entirely from files
    scripts/evaluate_rover_vla.py already wrote -- no re-evaluation."""
    eval_dir = Path(eval_dir)
    summary_path = eval_dir / "summary.json"
    csv_path = eval_dir / "failure_analysis.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(f"not found: {summary_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"not found: {csv_path}")

    eval_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = load_frame_rows(csv_path)
    num_frames = eval_summary.get("num_frames") or len(rows)
    failure_counts = eval_summary.get("failure_counts") or {}
    wrong_turn_count = failure_counts.get("WRONG_TURN_DIRECTION", 0)
    fail_to_stop_count = failure_counts.get("FAIL_TO_STOP", 0)

    expert_v = [r["expert_v"] for r in rows]
    pred_v = [r["pred_v"] for r in rows]
    expert_omega = [r["expert_omega"] for r in rows]
    pred_omega = [r["pred_omega"] for r in rows]

    near_zero = angular_near_zero_diagnostic(rows)
    stop_vs_straight = stop_vs_straight_breakdown(rows)
    straight_count = stop_vs_straight.get("straight_while_moving", {}).get("count", 0)

    return {
        "step": step,
        "eval_dir": str(eval_dir),
        "num_frames": num_frames,
        "linear_mae": eval_summary.get("mae_linear_velocity"),
        "angular_mae": eval_summary.get("mae_angular_velocity"),
        "turn_agreement": eval_summary.get("turn_direction_agreement"),
        "motion_agreement": eval_summary.get("motion_category_agreement"),
        "stop_accuracy": eval_summary.get("stop_accuracy"),
        "reverse_accuracy": eval_summary.get("reverse_accuracy"),
        "mean_action_magnitude_error": eval_summary.get("mean_action_magnitude_error"),
        "smoothness": eval_summary.get("mean_action_smoothness"),
        "latency_ms": eval_summary.get("median_inference_latency_ms"),
        "corr_v": pearson_correlation(expert_v, pred_v),
        "corr_omega": pearson_correlation(expert_omega, pred_omega),
        "wrong_turn_count": wrong_turn_count,
        "fail_to_stop_count": fail_to_stop_count,
        "wrong_turn_rate": (wrong_turn_count / num_frames) if num_frames else None,
        "fail_to_stop_rate": (fail_to_stop_count / num_frames) if num_frames else None,
        "mean_abs_pred_omega_near_zero": near_zero.get("mean_abs_pred_omega"),
        "median_abs_pred_omega_near_zero": near_zero.get("median_abs_pred_omega"),
        "near_zero_omega_within_005_rate": (
            near_zero["pct_abs_pred_omega_le_0.05"] / 100 if "pct_abs_pred_omega_le_0.05" in near_zero else None
        ),
        "near_zero_diagnostic": near_zero,
        "stop_vs_straight": stop_vs_straight,
        "straight_moving_frame_count_sufficient": straight_count >= STRAIGHT_MOVING_MIN_FRAMES,
        "expert_angular_distribution": dict(Counter(_angular_class(v) for v in expert_omega)),
        "pred_angular_distribution": dict(Counter(_angular_class(v) for v in pred_omega)),
        "expert_motion_distribution": dict(Counter(_motion_category(v) for v in expert_v)),
        "pred_motion_distribution": dict(Counter(_motion_category(v) for v in pred_v)),
    }


def normalize_min_max(value: float, population: list[float]) -> float:
    """Deterministic min-max normalization to [0, 1] across `population` (the full set of
    checkpoints being compared in THIS run -- always the same set for a given comparison, so
    the ranking is reproducible). Returns 0.5 (neutral) if the population has zero spread --
    there is no information to differentiate checkpoints on that metric, so neither rewarding
    nor penalizing is correct."""
    lo, hi = min(population), max(population)
    if hi == lo:
        return 0.5
    return (value - lo) / (hi - lo)


def compute_weighted_score(metrics: dict, all_metrics: list[dict]) -> float:
    """Part 5's explicit scoring rule, verbatim weights from the task spec:

        score = 0.30*turn_agreement + 0.25*stop_accuracy + 0.20*normalized_corr_omega
                + 0.10*motion_agreement - 0.10*normalized_angular_mae - 0.05*wrong_turn_rate

    Normalization: normalized_corr_omega and normalized_angular_mae are each min-max
    normalized (see normalize_min_max) across `all_metrics`' raw corr_omega/angular_mae
    values -- NOT inverted, in either case: corr_omega's raw value is already
    higher-is-better, and the formula's own "-0.10 *" sign already converts
    higher-angular_mae-is-worse into a penalty, so normalizing angular_mae directly (0=lowest
    MAE seen, 1=highest MAE seen) is correct without flipping it a second time.

    Missing data is always treated as the WORST case for its term, never neutral or best:
    a missing corr_omega normalizes to 0.0 (no credit for the +0.20 term), a missing
    angular_mae normalizes to 1.0 (full penalty for the -0.10 term), and missing
    turn_agreement/stop_accuracy/motion_agreement/wrong_turn_rate are treated as 0.0 (no
    credit where positively weighted; no penalty where negatively weighted -- wrong_turn_rate
    missing literally means no wrong-turn data was recorded, which is a neutral-cost default,
    not a reward).
    """
    corr_omega_population = [m["corr_omega"] for m in all_metrics if m["corr_omega"] is not None]
    angular_mae_population = [m["angular_mae"] for m in all_metrics if m["angular_mae"] is not None]

    normalized_corr_omega = (
        normalize_min_max(metrics["corr_omega"], corr_omega_population)
        if metrics["corr_omega"] is not None and corr_omega_population else 0.0
    )
    normalized_angular_mae = (
        normalize_min_max(metrics["angular_mae"], angular_mae_population)
        if metrics["angular_mae"] is not None and angular_mae_population else 1.0
    )
    turn_agreement = metrics["turn_agreement"] or 0.0
    stop_accuracy = metrics["stop_accuracy"] or 0.0
    motion_agreement = metrics["motion_agreement"] or 0.0
    wrong_turn_rate = metrics["wrong_turn_rate"] or 0.0

    return (
        0.30 * turn_agreement
        + 0.25 * stop_accuracy
        + 0.20 * normalized_corr_omega
        + 0.10 * motion_agreement
        - 0.10 * normalized_angular_mae
        - 0.05 * wrong_turn_rate
    )


def select_by_weighted_score(all_metrics: list[dict]) -> tuple[dict, dict[int, float]]:
    if not all_metrics:
        raise ValueError("no checkpoint metrics to select from")
    scores = {m["step"]: compute_weighted_score(m, all_metrics) for m in all_metrics}
    best_step = max(scores, key=lambda step: scores[step])
    best = next(m for m in all_metrics if m["step"] == best_step)
    return best, scores


def engineering_review_recommendation(all_metrics: list[dict]) -> dict:
    """The independent "hard pass-criteria" perspective Part 5 asks for alongside the
    continuous weighted score: count how many of the 4 already-established pass thresholds
    (angular MAE<0.20, corr(omega)>0.95, turn agreement>0.80, stop accuracy>0.70) each
    checkpoint meets, tie-broken by lowest angular MAE -- this is the project's pre-existing
    threshold-count rule (scripts/compare_production_checkpoints.py's score_checkpoint),
    reused here deliberately: a checkpoint can score well on a continuous weighted average
    while still failing a hard operational requirement (e.g. never properly stopping), and
    this check catches that case."""

    def _thresholds_met(m: dict) -> int:
        return sum((
            m["angular_mae"] is not None and m["angular_mae"] < ANGULAR_MAE_TARGET,
            m["corr_omega"] is not None and m["corr_omega"] > OMEGA_CORRELATION_TARGET,
            m["turn_agreement"] is not None and m["turn_agreement"] > TURN_AGREEMENT_TARGET,
            m["stop_accuracy"] is not None and m["stop_accuracy"] > STOP_ACCURACY_TARGET,
        ))

    def _rank_key(m: dict) -> tuple:
        angular_mae = m["angular_mae"] if m["angular_mae"] is not None else float("inf")
        return (_thresholds_met(m), -angular_mae)

    best = max(all_metrics, key=_rank_key)
    return {"checkpoint": best, "thresholds_met": _thresholds_met(best)}


def overtraining_verdict(all_metrics: list[dict], scores: dict[int, float]) -> dict:
    """Part 9's verdict, based on the SAME weighted score used for selection (so "peak" means
    the same thing as "best deployment candidate" throughout this report)."""
    sorted_metrics = sorted(all_metrics, key=lambda m: m["step"])
    final_step = sorted_metrics[-1]["step"]
    final_score = scores[final_step]
    best_step = max(scores, key=lambda step: scores[step])
    best_score = scores[best_step]

    if best_step == final_step:
        return {
            "verdict": "NO OVERTRAINING OBSERVED THROUGH 20K", "peak_step": best_step,
            "final_step": final_step, "peak_score": best_score, "final_score": final_score,
        }

    relative_gap = (best_score - final_score) / abs(best_score) if best_score != 0 else None
    if relative_gap is not None and relative_gap > OVERTRAINING_RELATIVE_MARGIN:
        return {
            "verdict": "FULL-DATA OVERTRAINING OBSERVED", "peak_step": best_step,
            "final_step": final_step, "peak_score": best_score, "final_score": final_score,
            "relative_gap": relative_gap,
        }
    return {
        "verdict": "FULL-DATA OVERTRAINING INCONCLUSIVE", "peak_step": best_step,
        "final_step": final_step, "peak_score": best_score, "final_score": final_score,
        "relative_gap": relative_gap,
    }


def build_plotly_report(all_metrics: list[dict], scores: dict[int, float], verdict: dict, path: Path) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    sorted_metrics = sorted(all_metrics, key=lambda m: m["step"])
    steps = [m["step"] for m in sorted_metrics]
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=(
            "Linear MAE / Angular MAE", "Turn agreement / Stop accuracy",
            "corr(v) / corr(omega)", "Weighted deployment score",
            "Wrong-turn / fail-to-stop rate", "Median |pred omega| near zero",
        ),
    )
    fig.add_trace(go.Scatter(x=steps, y=[m["linear_mae"] for m in sorted_metrics], mode="lines+markers", name="linear_mae"), row=1, col=1)
    fig.add_trace(go.Scatter(x=steps, y=[m["angular_mae"] for m in sorted_metrics], mode="lines+markers", name="angular_mae"), row=1, col=1)
    fig.add_hline(y=ANGULAR_MAE_TARGET, line_dash="dot", row=1, col=1)

    fig.add_trace(go.Scatter(x=steps, y=[m["turn_agreement"] for m in sorted_metrics], mode="lines+markers", name="turn_agreement"), row=1, col=2)
    fig.add_trace(go.Scatter(x=steps, y=[m["stop_accuracy"] for m in sorted_metrics], mode="lines+markers", name="stop_accuracy"), row=1, col=2)
    fig.add_hline(y=TURN_AGREEMENT_TARGET, line_dash="dot", row=1, col=2)
    fig.add_hline(y=STOP_ACCURACY_TARGET, line_dash="dot", row=1, col=2)

    fig.add_trace(go.Scatter(x=steps, y=[m["corr_v"] for m in sorted_metrics], mode="lines+markers", name="corr(v)"), row=2, col=1)
    fig.add_trace(go.Scatter(x=steps, y=[m["corr_omega"] for m in sorted_metrics], mode="lines+markers", name="corr(omega)"), row=2, col=1)
    fig.add_hline(y=OMEGA_CORRELATION_TARGET, line_dash="dot", row=2, col=1)

    fig.add_trace(go.Scatter(x=steps, y=[scores[s] for s in steps], mode="lines+markers", name="weighted_score"), row=2, col=2)
    fig.add_vline(x=verdict["peak_step"], line_dash="dash", row=2, col=2)

    fig.add_trace(go.Scatter(x=steps, y=[m["wrong_turn_rate"] for m in sorted_metrics], mode="lines+markers", name="wrong_turn_rate"), row=3, col=1)
    fig.add_trace(go.Scatter(x=steps, y=[m["fail_to_stop_rate"] for m in sorted_metrics], mode="lines+markers", name="fail_to_stop_rate"), row=3, col=1)

    fig.add_trace(go.Scatter(x=steps, y=[m["median_abs_pred_omega_near_zero"] for m in sorted_metrics], mode="lines+markers", name="median|pred omega|"), row=3, col=2)
    fig.add_hline(y=0.05, line_dash="dot", row=3, col=2)

    fig.update_xaxes(title_text="training step")
    fig.update_layout(height=1000, width=1100, title_text=f"Production checkpoint comparison -- {verdict['verdict']}", showlegend=True)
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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    checkpoints = sorted(args.checkpoints, key=lambda pair: pair[0])
    all_metrics = []
    for step, eval_dir in checkpoints:
        try:
            all_metrics.append(load_checkpoint_eval(step, eval_dir))
        except FileNotFoundError as exc:
            print(f"CONFIGURATION ERROR: {exc}")
            return 2

    score_best, scores = select_by_weighted_score(all_metrics)
    engineering = engineering_review_recommendation(all_metrics)
    verdict = overtraining_verdict(all_metrics, scores)

    output_dir = ensure_dir(args.output)
    comparison_rows = [{**{field: m[field] for field in COMPARISON_CSV_FIELDS if field != "checkpoint_step"},
                         "checkpoint_step": m["step"]} for m in all_metrics]
    write_csv_table(comparison_rows, output_dir / "checkpoint_comparison.csv", fieldnames=list(COMPARISON_CSV_FIELDS))
    build_plotly_report(all_metrics, scores, verdict, output_dir / "checkpoint_trends.html")

    discrepancy = score_best["step"] != engineering["checkpoint"]["step"]
    write_json({
        "checkpoints": all_metrics,
        "weighted_scores": scores,
        "score_selected_checkpoint": score_best,
        "engineering_review_recommended_checkpoint": engineering,
        "selection_discrepancy": discrepancy,
        "overtraining_verdict": verdict,
    }, output_dir / "report.json")

    print("Per-checkpoint metrics:")
    for m in sorted(all_metrics, key=lambda x: x["step"]):
        print(f"  step={m['step']:>6}  score={scores[m['step']]:.4f}  linear_mae={m['linear_mae']:.4f}  "
              f"angular_mae={m['angular_mae']:.4f}  turn_agr={m['turn_agreement']:.3f}  "
              f"stop_acc={m['stop_accuracy']:.3f}  corr_omega={m['corr_omega']:.3f}  "
              f"wrong_turn_rate={m['wrong_turn_rate']:.3f}  fail_to_stop_rate={m['fail_to_stop_rate']:.3f}")
        if not m["straight_moving_frame_count_sufficient"]:
            n = m["stop_vs_straight"]["straight_while_moving"]["count"]
            print(f"    NOTE: only {n} straight-while-moving frames (<{STRAIGHT_MOVING_MIN_FRAMES}) -- "
                  f"too few to support a meaningful stop-vs-straight conclusion at this checkpoint")

    print(f"\nScore-selected checkpoint: step={score_best['step']} (weighted score={scores[score_best['step']]:.4f})")
    print(f"Engineering-review recommended checkpoint: step={engineering['checkpoint']['step']} "
          f"({engineering['thresholds_met']}/4 pass thresholds met)")
    if discrepancy:
        print("DISCREPANCY: the two selection methods disagree -- see report.json for both checkpoints' full metrics.")
    else:
        print("Both selection methods agree.")
    print(f"\n{verdict['verdict']}")
    print(f"Wrote: {output_dir / 'checkpoint_comparison.csv'}")
    print(f"Wrote: {output_dir / 'checkpoint_trends.html'}")
    print(f"Wrote: {output_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
