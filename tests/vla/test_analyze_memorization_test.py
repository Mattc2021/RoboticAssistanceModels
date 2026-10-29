"""Tests for scripts/analyze_memorization_test.py's pure-Python verdict/
trend/breakdown logic -- no GPU/SmolVLA required."""
import importlib.util
import sys
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "analyze_memorization_test.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("analyze_memorization_test", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


amt = _load_module()


# --- memorization_verdict ----------------------------------------------------------


def test_memorization_verdict_passes_when_all_targets_met():
    summary = {
        "mae_linear_velocity": 0.05, "mae_angular_velocity": 0.10,
        "turn_direction_agreement": 0.95, "stop_accuracy": 0.90,
    }
    verdict = amt.memorization_verdict(summary, angular_correlation=0.9)
    assert verdict["passed"] is True
    assert verdict["verdict"] == "MEMORIZATION TEST PASSED"
    assert all(verdict["checks"].values())


def test_memorization_verdict_fails_when_angular_correlation_is_near_zero():
    summary = {
        "mae_linear_velocity": 0.05, "mae_angular_velocity": 0.10,
        "turn_direction_agreement": 0.95, "stop_accuracy": 0.90,
    }
    verdict = amt.memorization_verdict(summary, angular_correlation=0.02)
    assert verdict["passed"] is False
    assert verdict["verdict"] == "MEMORIZATION TEST FAILED"
    assert verdict["checks"]["angular_correlation_strongly_positive"] is False
    # The other four checks still individually pass -- only the correlation check fails.
    assert verdict["checks"]["linear_mae_below_target"] is True


def test_memorization_verdict_fails_when_a_metric_is_missing():
    summary = {"mae_linear_velocity": None, "mae_angular_velocity": 0.10,
               "turn_direction_agreement": 0.95, "stop_accuracy": 0.90}
    verdict = amt.memorization_verdict(summary, angular_correlation=0.9)
    assert verdict["checks"]["linear_mae_below_target"] is False
    assert verdict["passed"] is False


# --- action_dim_loss_trend ----------------------------------------------------------


def test_action_dim_loss_trend_detects_decrease():
    rows = [{"step": i, "total_loss": 1.0 - i * 0.01, "linear_loss": 1.0 - i * 0.02, "angular_loss": 0.5}
            for i in range(100)]
    trend = amt.action_dim_loss_trend(rows)
    assert trend["available"] is True
    assert trend["total_loss_decreased"] is True
    assert trend["linear_loss_decreased"] is True
    assert trend["angular_loss_decreased"] is False  # flat angular loss -> not meaningfully decreased


def test_action_dim_loss_trend_empty_rows():
    assert amt.action_dim_loss_trend([]) == {"available": False}


# --- stop_behavior_breakdown --------------------------------------------------------


def test_stop_behavior_breakdown_classifies_predicted_motion_on_expert_stop_frames():
    rows = [
        {"expert_v": 0.0, "expert_omega": 0.0, "pred_v": 0.0, "pred_omega": 0.0},     # expert stop, pred stop
        {"expert_v": 0.0, "expert_omega": 0.0, "pred_v": -0.5, "pred_omega": 0.0},    # expert stop, pred reverse
        {"expert_v": 0.0, "expert_omega": 0.0, "pred_v": 0.5, "pred_omega": 0.1},     # expert stop, pred forward
        {"expert_v": 1.0, "expert_omega": 0.0, "pred_v": 1.0, "pred_omega": 0.0},     # expert moving -- excluded
    ]
    breakdown = amt.stop_behavior_breakdown(rows)
    assert breakdown["expert_stop_frame_count"] == 3
    assert breakdown["predicted_stop_count"] == 1
    assert breakdown["predicted_reverse_count"] == 1
    assert breakdown["predicted_forward_count"] == 1
    assert breakdown["predicted_abs_linear_velocity_stats"]["count"] == 3


def test_stop_behavior_breakdown_no_expert_stop_frames():
    rows = [{"expert_v": 1.0, "expert_omega": 0.0, "pred_v": 1.0, "pred_omega": 0.0}]
    breakdown = amt.stop_behavior_breakdown(rows)
    assert breakdown == {"expert_stop_frame_count": 0}
