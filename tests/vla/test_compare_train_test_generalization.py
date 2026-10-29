"""Tests for scripts/compare_train_test_generalization.py's pure-Python
comparison/classification logic -- no GPU/SmolVLA required."""
import importlib.util
import sys
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "compare_train_test_generalization.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("compare_train_test_generalization", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ctg = _load_module()


def _rows(*triples):
    """Each triple: (expert_v, expert_omega, pred_v, pred_omega)."""
    return [
        {"expert_v": ev, "expert_omega": eo, "pred_v": pv, "pred_omega": po, "failure_category": ""}
        for ev, eo, pv, po in triples
    ]


# --- load_rows / schema rejection -------------------------------------------------


def test_load_rows_rejects_wheel_velocity_columns(tmp_path):
    path = tmp_path / "failure_analysis.csv"
    path.write_text(
        "frame,episode_index,pred_left_wheel_velocity_mps,pred_right_wheel_velocity_mps,"
        "expert_left_wheel_velocity_mps,expert_right_wheel_velocity_mps,failure_category\n"
        "0,0,0.1,0.2,0.1,0.2,\n",
        encoding="utf-8",
    )
    with pytest.raises(ctg.MissingPredictionColumnsError, match="missing required column"):
        ctg.load_rows(path)


def test_load_rows_parses_body_space_columns(tmp_path):
    path = tmp_path / "failure_analysis.csv"
    path.write_text(
        "frame,episode_index,pred_v,pred_omega,expert_v,expert_omega,failure_category\n"
        "0,0,0.1,0.2,0.15,0.25,\n",
        encoding="utf-8",
    )
    rows = ctg.load_rows(path)
    assert rows == [{"pred_v": 0.1, "pred_omega": 0.2, "expert_v": 0.15, "expert_omega": 0.25, "failure_category": ""}]


# --- distribution_block -----------------------------------------------------------


def test_distribution_block_counts_and_correlation():
    thresholds = ctg.Thresholds()
    rows = _rows((1.0, 1.0, 1.0, 1.0), (-1.0, -1.0, -1.0, -1.0), (0.0, 0.0, 0.0, 0.0))
    block = ctg.distribution_block(rows, thresholds)
    assert block["expert_linear_distribution"]["counts"] == {"reverse": 1, "stop": 1, "forward": 1}
    assert block["expert_angular_distribution"]["counts"] == {ctg.RIGHT_TURN_LABEL: 1, "straight": 1, ctg.LEFT_TURN_LABEL: 1}
    # Perfectly matched expert/pred here -> correlation is +1.
    assert block["correlation"]["linear"] == pytest.approx(1.0)
    assert block["correlation"]["angular"] == pytest.approx(1.0)


# --- comparison_table --------------------------------------------------------------


def test_comparison_table_pulls_summary_fields_and_computes_rates():
    train_summary = {
        "mae_linear_velocity": 0.05, "mae_angular_velocity": 0.10,
        "turn_direction_agreement": 0.9, "motion_category_agreement": 0.85,
        "stop_accuracy": 0.8, "reverse_accuracy": 0.95,
        "failure_counts": {"WRONG_TURN_DIRECTION": 2, "FAIL_TO_STOP": 1},
        "num_frames": 100,
    }
    test_summary = {
        "mae_linear_velocity": 0.15, "mae_angular_velocity": 0.90,
        "turn_direction_agreement": 0.3, "motion_category_agreement": 0.69,
        "stop_accuracy": 0.05, "reverse_accuracy": 0.95,
        "failure_counts": {"WRONG_TURN_DIRECTION": 78, "FAIL_TO_STOP": 40},
        "num_frames": 173,
    }
    table = ctg.comparison_table(train_summary, test_summary)
    by_metric = {row["metric"]: row for row in table}
    assert by_metric["linear_mae"]["train"] == 0.05
    assert by_metric["linear_mae"]["test"] == 0.15
    assert by_metric["wrong_turn_count"]["train"] == 2
    assert by_metric["wrong_turn_count"]["test"] == 78
    assert by_metric["wrong_turn_rate"]["train"] == pytest.approx(2 / 100)
    assert by_metric["wrong_turn_rate"]["test"] == pytest.approx(78 / 173)
    assert by_metric["fail_to_stop_rate"]["test"] == pytest.approx(40 / 173)


def test_comparison_table_handles_missing_failure_counts_without_crashing():
    train_summary = {"num_frames": 0, "failure_counts": {}}
    test_summary = {"num_frames": 0, "failure_counts": {}}
    table = ctg.comparison_table(train_summary, test_summary)
    by_metric = {row["metric"]: row for row in table}
    assert by_metric["wrong_turn_rate"]["train"] is None
    assert by_metric["wrong_turn_rate"]["test"] is None


# --- classify_generalization -------------------------------------------------------


def test_classify_generalization_category_a_train_bad_test_bad():
    bad = {"turn_direction_agreement": 0.2, "motion_category_agreement": 0.4, "stop_accuracy": 0.1}
    result = ctg.classify_generalization(bad, bad)
    assert result["category"] == "A"
    assert result["train_good"] is False
    assert result["test_good"] is False


def test_classify_generalization_category_b_train_good_test_bad():
    good = {"turn_direction_agreement": 0.9, "motion_category_agreement": 0.85, "stop_accuracy": 0.8}
    bad = {"turn_direction_agreement": 0.3, "motion_category_agreement": 0.69, "stop_accuracy": 0.05}
    result = ctg.classify_generalization(good, bad)
    assert result["category"] == "B"


def test_classify_generalization_category_c_train_good_test_good():
    good = {"turn_direction_agreement": 0.9, "motion_category_agreement": 0.85, "stop_accuracy": 0.8}
    result = ctg.classify_generalization(good, good)
    assert result["category"] == "C"


def test_classify_generalization_inconclusive_when_no_metrics_available():
    empty = {}
    result = ctg.classify_generalization(empty, empty)
    assert result["category"] == "INCONCLUSIVE"
    assert result["train_good"] is None
    assert result["test_good"] is None
