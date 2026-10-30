"""Tests for scripts/analyze_best_checkpoint.py's pure confusion-matrix/comparison/
classification logic -- no GPU required."""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "analyze_best_checkpoint.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("analyze_best_checkpoint", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


abc_module = _load_module()


def _write_eval_dir(tmp_path, name, *, rows, failure_counts=None, extra_summary=None):
    eval_dir = tmp_path / name
    eval_dir.mkdir()
    fieldnames = ["frame", "episode_index", "pred_v", "pred_omega", "expert_v", "expert_omega", "failure_category"]
    with (eval_dir / "failure_analysis.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerow({"frame": i, "episode_index": 0, "failure_category": "", **row})

    summary = {
        "num_frames": len(rows),
        "mae_linear_velocity": 0.02, "mae_angular_velocity": 0.05,
        "turn_direction_agreement": 0.9, "motion_category_agreement": 0.95,
        "stop_accuracy": 0.8, "reverse_accuracy": 1.0,
        "median_inference_latency_ms": 100.0,
        "failure_counts": failure_counts or {"WRONG_TURN_DIRECTION": 0, "FAIL_TO_STOP": 0},
    }
    if extra_summary:
        summary.update(extra_summary)
    (eval_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return eval_dir


# --- confusion_matrix --------------------------------------------------------------------

def test_confusion_matrix_perfect_agreement():
    rows = [
        {"expert_omega": 0.2, "pred_omega": 0.2},   # left -> left
        {"expert_omega": -0.2, "pred_omega": -0.2},  # right -> right
        {"expert_omega": 0.0, "pred_omega": 0.0},    # straight -> straight
    ]
    cm = abc_module.confusion_matrix(rows, expert_key="expert_omega", pred_key="pred_omega",
                                      classify_fn=abc_module._angular_class, classes=abc_module.ANGULAR_CLASSES)
    assert cm["counts"]["left"]["left"] == 1
    assert cm["counts"]["right"]["right"] == 1
    assert cm["counts"]["straight"]["straight"] == 1
    assert cm["row_normalized_percentages"]["left"]["left"] == pytest.approx(100.0)


def test_confusion_matrix_disagreement_and_missing_expert_class():
    rows = [
        {"expert_omega": 0.2, "pred_omega": -0.2},  # expert left, predicted right
        {"expert_omega": 0.2, "pred_omega": 0.2},   # expert left, predicted left
    ]
    cm = abc_module.confusion_matrix(rows, expert_key="expert_omega", pred_key="pred_omega",
                                      classify_fn=abc_module._angular_class, classes=abc_module.ANGULAR_CLASSES)
    assert cm["counts"]["left"]["right"] == 1
    assert cm["counts"]["left"]["left"] == 1
    assert cm["row_normalized_percentages"]["left"]["left"] == pytest.approx(50.0)
    # "right" never occurred as an expert class -- row total 0, percentages must be None, not 0/0 crash.
    assert cm["row_normalized_percentages"]["right"]["right"] is None


def test_build_confusion_matrices_reads_real_csv(tmp_path):
    rows = [
        {"pred_v": 0.1, "pred_omega": 0.1, "expert_v": 0.1, "expert_omega": 0.1},
        {"pred_v": 0.0, "pred_omega": 0.0, "expert_v": 0.0, "expert_omega": 0.0},
    ]
    eval_dir = _write_eval_dir(tmp_path, "best_fixed", rows=rows)
    result = abc_module.build_confusion_matrices(eval_dir)
    assert "angular_confusion_matrix" in result
    assert "motion_confusion_matrix" in result


# --- fixed_vs_stochastic_comparison -------------------------------------------------------

def test_fixed_vs_stochastic_comparison_includes_stochastic_only_fields():
    fixed = {"mae_linear_velocity": 0.02, "mae_angular_velocity": 0.05, "turn_direction_agreement": 0.9,
              "stop_accuracy": 0.8, "median_inference_latency_ms": 100.0}
    stochastic = {**fixed, "mean_prediction_std_v": 0.01, "mean_prediction_std_omega": 0.02,
                  "angular_sign_consistency": 0.95, "stop_move_consistency": 0.9}
    rows = abc_module.fixed_vs_stochastic_comparison(fixed, stochastic)
    by_metric = {r["metric"]: r for r in rows}
    assert by_metric["linear_mae"]["fixed_noise"] == 0.02
    assert by_metric["mean_prediction_std_v"]["fixed_noise"] is None
    assert by_metric["mean_prediction_std_v"]["stochastic_mean_prediction"] == 0.01


# --- classify_split_quality / train_vs_test_verdict ---------------------------------------

GOOD_METRICS = {"angular_mae": 0.05, "corr_omega": 0.99, "turn_agreement": 0.95, "stop_accuracy": 0.9}
BAD_METRICS = {"angular_mae": 0.5, "corr_omega": 0.5, "turn_agreement": 0.3, "stop_accuracy": 0.1}


def test_classify_split_quality_good_and_bad():
    assert abc_module.classify_split_quality(GOOD_METRICS) is True
    assert abc_module.classify_split_quality(BAD_METRICS) is False


def test_train_vs_test_verdict_good_good():
    assert abc_module.train_vs_test_verdict(GOOD_METRICS, GOOD_METRICS) == "TRAIN GOOD + TEST GOOD"


def test_train_vs_test_verdict_good_bad():
    assert abc_module.train_vs_test_verdict(GOOD_METRICS, BAD_METRICS) == "TRAIN GOOD + TEST BAD"


def test_train_vs_test_verdict_bad_bad():
    assert abc_module.train_vs_test_verdict(BAD_METRICS, BAD_METRICS) == "TRAIN BAD + TEST BAD"


def test_train_vs_test_verdict_bad_good_is_flagged_unexpected():
    verdict = abc_module.train_vs_test_verdict(BAD_METRICS, GOOD_METRICS)
    assert verdict.startswith("TRAIN BAD + TEST GOOD")
    assert "unexpected" in verdict


# --- train_vs_test_rows (reads real files) ------------------------------------------------

def test_train_vs_test_rows_shape(tmp_path):
    rows = [{"pred_v": 0.1, "pred_omega": 0.1, "expert_v": 0.1, "expert_omega": 0.1}] * 5
    train_dir = _write_eval_dir(tmp_path, "train", rows=rows)
    test_dir = _write_eval_dir(tmp_path, "test", rows=rows)
    result_rows, train_metrics, test_metrics = abc_module.train_vs_test_rows(train_dir, test_dir)
    assert {r["metric"] for r in result_rows} == {
        "linear_mae", "angular_mae", "turn_agreement", "motion_agreement",
        "stop_accuracy", "corr_v", "corr_omega", "wrong_turn_rate", "fail_to_stop_rate",
    }
    assert "turn_agreement" in train_metrics and "turn_agreement" in test_metrics
