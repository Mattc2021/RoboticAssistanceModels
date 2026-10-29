"""Tests for scripts/analyze_memorization_convergence.py's pure diagnostic
and decision-rule logic -- no GPU/checkpoint required."""
import importlib.util
import json
import sys
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "analyze_memorization_convergence.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("analyze_memorization_convergence", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


amc = _load_module()


def _row(pred_v, pred_omega, expert_v, expert_omega):
    return {"pred_v": pred_v, "pred_omega": pred_omega, "expert_v": expert_v, "expert_omega": expert_omega}


# --- angular_near_zero_diagnostic ---------------------------------------------------


def test_angular_near_zero_diagnostic_filters_to_expert_zero_omega_frames():
    rows = [
        _row(0.5, 0.3, 0.5, 0.3),       # expert turning -- excluded
        _row(0.0, 0.08, 0.0, 0.0),      # expert zero-omega -- included
        _row(0.0, -0.12, 0.0, 0.02),    # expert zero-omega -- included
    ]
    result = amc.angular_near_zero_diagnostic(rows)
    assert result["count"] == 2
    assert result["mean_abs_pred_omega"] == (0.08 + 0.12) / 2
    assert result["median_abs_pred_omega"] == (0.08 + 0.12) / 2


def test_angular_near_zero_diagnostic_empty_when_no_matching_frames():
    rows = [_row(0.5, 0.3, 0.5, 0.3)]
    result = amc.angular_near_zero_diagnostic(rows)
    assert result == {"count": 0}


def test_angular_near_zero_diagnostic_threshold_percentages():
    rows = [_row(0.0, x, 0.0, 0.0) for x in (0.02, 0.07, 0.12, 0.18, 0.25)]
    result = amc.angular_near_zero_diagnostic(rows)
    assert result["count"] == 5
    assert result["pct_abs_pred_omega_le_0.05"] == 20.0  # only 0.02
    assert result["pct_abs_pred_omega_le_0.10"] == 40.0  # 0.02, 0.07
    assert result["pct_abs_pred_omega_le_0.15"] == 60.0  # +0.12
    assert result["pct_abs_pred_omega_le_0.20"] == 80.0  # +0.18


# --- stop_vs_straight_breakdown ------------------------------------------------------


def test_stop_vs_straight_breakdown_separates_full_stop_from_straight_moving():
    rows = [
        _row(0.0, 0.1, 0.0, 0.0),     # full expert stop
        _row(0.0, 0.2, 0.01, 0.0),    # full expert stop (|v| still <= 0.05)
        _row(0.3, 0.05, 0.4, 0.0),    # straight while moving
        _row(0.6, 0.3, 0.5, 0.3),     # turning -- excluded from both
    ]
    result = amc.stop_vs_straight_breakdown(rows)
    assert result["full_expert_stop"]["count"] == 2
    assert result["straight_while_moving"]["count"] == 1
    assert result["straight_while_moving"]["mean_abs_pred_omega"] == 0.05


def test_stop_vs_straight_breakdown_empty_subsets():
    rows = [_row(0.6, 0.3, 0.5, 0.3)]
    result = amc.stop_vs_straight_breakdown(rows)
    assert result["full_expert_stop"] == {"count": 0}
    assert result["straight_while_moving"] == {"count": 0}


# --- load_checkpoint_metrics ---------------------------------------------------------


def _write_checkpoint_eval(eval_dir: Path, rows: list[dict], failure_counts: dict, eval_summary_extra: dict) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "mae_linear_velocity": 0.04, "mae_angular_velocity": 0.2,
        "turn_direction_agreement": 0.6, "motion_category_agreement": 0.9,
        "stop_accuracy": 0.2, "median_inference_latency_ms": 150.0,
        "failure_counts": failure_counts,
        **eval_summary_extra,
    }
    (eval_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    fieldnames = ["pred_v", "pred_omega", "expert_v", "expert_omega"]
    import csv as csv_mod
    with (eval_dir / "failure_analysis.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv_mod.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_load_checkpoint_metrics_reads_real_files(tmp_path):
    rows = [_row(0.0, 0.1, 0.0, 0.0), _row(0.5, 0.4, 0.5, 0.4)]
    eval_dir = tmp_path / "eval_step_3000"
    _write_checkpoint_eval(eval_dir, rows, {"WRONG_TURN_DIRECTION": 2, "FAIL_TO_STOP": 5}, {})

    metrics = amc.load_checkpoint_metrics(3000, eval_dir)
    assert metrics["step"] == 3000
    assert metrics["linear_mae"] == 0.04
    assert metrics["wrong_turn_count"] == 2
    assert metrics["fail_to_stop_count"] == 5
    assert metrics["mean_abs_pred_omega_on_zero_omega"] == 0.1


def test_load_checkpoint_metrics_missing_file_raises(tmp_path):
    import pytest
    with pytest.raises(FileNotFoundError):
        amc.load_checkpoint_metrics(3000, tmp_path / "nonexistent")


# --- decision_rule --------------------------------------------------------------------


def _metrics(step, angular_mae, omega_correlation, turn_agreement, stop_accuracy, median_abs_pred_omega_on_zero_omega):
    return {
        "step": step, "linear_mae": 0.04, "angular_mae": angular_mae,
        "omega_correlation": omega_correlation, "turn_agreement": turn_agreement,
        "stop_accuracy": stop_accuracy, "linear_correlation": 0.9,
        "median_abs_pred_omega_on_zero_omega": median_abs_pred_omega_on_zero_omega,
        "mean_abs_pred_omega_on_zero_omega": median_abs_pred_omega_on_zero_omega,
        "wrong_turn_count": 1, "fail_to_stop_count": 1,
        "stop_vs_straight_breakdown": {"full_expert_stop": {"count": 0}, "straight_while_moving": {"count": 0}},
        "angular_near_zero_diagnostic": {"count": 0},
    }


def test_decision_rule_passed():
    checkpoints = [
        _metrics(3000, 0.4, 0.8, 0.5, 0.2, 0.3),
        _metrics(10000, 0.15, 0.97, 0.85, 0.75, 0.03),
    ]
    verdict = amc.decision_rule(checkpoints)
    assert verdict["verdict"] == "CONTINUOUS MEMORIZATION PASSED"


def test_decision_rule_plateau_when_strong_fit_but_omega_near_zero_unmoving():
    checkpoints = [
        _metrics(3000, 0.22, 0.97, 0.65, 0.19, 0.127),
        _metrics(10000, 0.21, 0.97, 0.65, 0.19, 0.125),  # barely moved, still above deadband
    ]
    verdict = amc.decision_rule(checkpoints)
    assert verdict["verdict"] == "CONTINUOUS MAGNITUDE CALIBRATION PLATEAU"


def test_decision_rule_overtraining_when_metrics_degrade():
    checkpoints = [
        _metrics(3000, 0.20, 0.97, 0.65, 0.19, 0.10),
        _metrics(7500, 0.18, 0.98, 0.60, 0.19, 0.09),
        _metrics(10000, 0.35, 0.70, 0.55, 0.15, 0.20),  # much worse than the best seen
    ]
    verdict = amc.decision_rule(checkpoints)
    assert verdict["verdict"] == "OVERTRAINING / OPTIMIZATION DEGRADATION"


def test_decision_rule_still_improving_fallback():
    checkpoints = [
        _metrics(3000, 0.40, 0.60, 0.50, 0.10, 0.30),
        _metrics(10000, 0.38, 0.62, 0.55, 0.15, 0.28),  # mild improvement everywhere, no clean category
    ]
    verdict = amc.decision_rule(checkpoints)
    assert verdict["verdict"] == "CONTINUOUS MEMORIZATION STILL IMPROVING"


# --- parse_checkpoint_arg --------------------------------------------------------------


def test_parse_checkpoint_arg_splits_step_and_dir():
    step, path = amc.parse_checkpoint_arg("3000=outputs/vla/evaluation/foo")
    assert step == 3000
    assert path == Path("outputs/vla/evaluation/foo")


def test_parse_checkpoint_arg_rejects_missing_equals():
    import argparse
    import pytest
    with pytest.raises(argparse.ArgumentTypeError):
        amc.parse_checkpoint_arg("3000_outputs/vla/evaluation/foo")
