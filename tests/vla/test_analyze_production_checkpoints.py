"""Tests for scripts/analyze_production_checkpoints.py's pure aggregation/scoring/
selection/overtraining logic -- no GPU required. Operates entirely on synthetic
summary.json + failure_analysis.csv fixtures, the same files
scripts/evaluate_rover_vla.py writes for real."""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "analyze_production_checkpoints.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("analyze_production_checkpoints", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


apc = _load_module()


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
        "mean_action_magnitude_error": 0.03, "mean_action_smoothness": 0.5,
        "median_inference_latency_ms": 100.0,
        "failure_counts": failure_counts or {"WRONG_TURN_DIRECTION": 0, "FAIL_TO_STOP": 0},
    }
    if extra_summary:
        summary.update(extra_summary)
    (eval_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return eval_dir


def _simple_rows(n=10):
    # Deterministic, varied rows: alternating left/right/straight, forward/stop.
    rows = []
    for i in range(n):
        rows.append({
            "pred_v": 0.1 if i % 3 else 0.0, "pred_omega": 0.1 if i % 2 == 0 else -0.1,
            "expert_v": 0.1 if i % 3 else 0.0, "expert_omega": 0.1 if i % 2 == 0 else -0.1,
        })
    return rows


# --- load_checkpoint_eval --------------------------------------------------------------

def test_load_checkpoint_eval_computes_rates_and_distributions(tmp_path):
    rows = _simple_rows(10)
    eval_dir = _write_eval_dir(tmp_path, "step5000", rows=rows, failure_counts={"WRONG_TURN_DIRECTION": 2, "FAIL_TO_STOP": 1})
    metrics = apc.load_checkpoint_eval(5000, eval_dir)
    assert metrics["step"] == 5000
    assert metrics["num_frames"] == 10
    assert metrics["wrong_turn_count"] == 2
    assert metrics["wrong_turn_rate"] == pytest.approx(0.2)
    assert metrics["fail_to_stop_rate"] == pytest.approx(0.1)
    assert metrics["corr_v"] is not None
    assert metrics["corr_omega"] is not None
    assert "expert_angular_distribution" in metrics
    assert "pred_motion_distribution" in metrics


def test_load_checkpoint_eval_missing_files_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        apc.load_checkpoint_eval(5000, tmp_path / "does_not_exist")


def test_straight_moving_frame_count_flagged_insufficient(tmp_path):
    # All rows are full-stop (v=0, omega=0) -- zero straight-while-moving frames.
    rows = [{"pred_v": 0.0, "pred_omega": 0.0, "expert_v": 0.0, "expert_omega": 0.0} for _ in range(5)]
    eval_dir = _write_eval_dir(tmp_path, "step5000", rows=rows)
    metrics = apc.load_checkpoint_eval(5000, eval_dir)
    assert metrics["straight_moving_frame_count_sufficient"] is False


# --- normalize_min_max -----------------------------------------------------------------

def test_normalize_min_max_basic():
    assert apc.normalize_min_max(5, [0, 10]) == pytest.approx(0.5)
    assert apc.normalize_min_max(0, [0, 10]) == pytest.approx(0.0)
    assert apc.normalize_min_max(10, [0, 10]) == pytest.approx(1.0)


def test_normalize_min_max_zero_spread_is_neutral():
    assert apc.normalize_min_max(7, [7, 7, 7]) == pytest.approx(0.5)


# --- compute_weighted_score --------------------------------------------------------------

def _metrics(step, *, angular_mae, corr_omega, turn_agreement, stop_accuracy, motion_agreement=0.9, wrong_turn_rate=0.0):
    return {
        "step": step, "angular_mae": angular_mae, "corr_omega": corr_omega,
        "turn_agreement": turn_agreement, "stop_accuracy": stop_accuracy,
        "motion_agreement": motion_agreement, "wrong_turn_rate": wrong_turn_rate,
    }


def test_compute_weighted_score_matches_formula_by_hand():
    population = [
        _metrics(1, angular_mae=0.10, corr_omega=0.90, turn_agreement=0.5, stop_accuracy=0.5),
        _metrics(2, angular_mae=0.30, corr_omega=0.99, turn_agreement=0.9, stop_accuracy=0.9, wrong_turn_rate=0.1),
    ]
    # checkpoint 2: normalized_corr_omega = (0.99-0.90)/(0.99-0.90) = 1.0
    #               normalized_angular_mae = (0.30-0.10)/(0.30-0.10) = 1.0
    expected = 0.30 * 0.9 + 0.25 * 0.9 + 0.20 * 1.0 + 0.10 * 0.9 - 0.10 * 1.0 - 0.05 * 0.1
    score = apc.compute_weighted_score(population[1], population)
    assert score == pytest.approx(expected)


def test_compute_weighted_score_missing_data_treated_as_worst_case():
    population = [
        _metrics(1, angular_mae=None, corr_omega=None, turn_agreement=None, stop_accuracy=None, motion_agreement=None, wrong_turn_rate=None),
    ]
    score = apc.compute_weighted_score(population[0], population)
    # No positive credit anywhere, and the angular_mae penalty term is maxed (1.0 since no
    # population to normalize against) -- score should be exactly -0.10.
    assert score == pytest.approx(-0.10)


# --- select_by_weighted_score / engineering_review_recommendation -----------------------

def test_select_by_weighted_score_prefers_strong_turn_and_stop_over_lower_mae():
    all_metrics = [
        _metrics(5000, angular_mae=0.01, corr_omega=0.90, turn_agreement=0.3, stop_accuracy=0.2),
        _metrics(17500, angular_mae=0.05, corr_omega=0.99, turn_agreement=0.98, stop_accuracy=0.95),
    ]
    best, scores = apc.select_by_weighted_score(all_metrics)
    assert best["step"] == 17500
    assert set(scores.keys()) == {5000, 17500}


def test_select_by_weighted_score_empty_raises():
    with pytest.raises(ValueError):
        apc.select_by_weighted_score([])


def test_engineering_review_recommendation_counts_thresholds():
    all_metrics = [
        _metrics(5000, angular_mae=0.30, corr_omega=0.90, turn_agreement=0.60, stop_accuracy=0.40),
        _metrics(17500, angular_mae=0.05, corr_omega=0.998, turn_agreement=0.98, stop_accuracy=0.95),
    ]
    result = apc.engineering_review_recommendation(all_metrics)
    assert result["checkpoint"]["step"] == 17500
    assert result["thresholds_met"] == 4


# --- overtraining_verdict ----------------------------------------------------------------

def test_overtraining_verdict_no_overtraining_when_final_is_best():
    all_metrics = [_metrics(5000, angular_mae=0.3, corr_omega=0.9, turn_agreement=0.5, stop_accuracy=0.4),
                    _metrics(20000, angular_mae=0.05, corr_omega=0.99, turn_agreement=0.95, stop_accuracy=0.9)]
    scores = {m["step"]: apc.compute_weighted_score(m, all_metrics) for m in all_metrics}
    verdict = apc.overtraining_verdict(all_metrics, scores)
    assert verdict["verdict"] == "NO OVERTRAINING OBSERVED THROUGH 20K"


def test_overtraining_verdict_observed_when_final_much_worse_than_peak():
    all_metrics = [
        _metrics(5000, angular_mae=0.3, corr_omega=0.9, turn_agreement=0.5, stop_accuracy=0.3),
        _metrics(17500, angular_mae=0.05, corr_omega=0.998, turn_agreement=0.98, stop_accuracy=0.95),
        _metrics(20000, angular_mae=0.3, corr_omega=0.9, turn_agreement=0.5, stop_accuracy=0.3),
    ]
    scores = {m["step"]: apc.compute_weighted_score(m, all_metrics) for m in all_metrics}
    verdict = apc.overtraining_verdict(all_metrics, scores)
    assert verdict["verdict"] == "FULL-DATA OVERTRAINING OBSERVED"
    assert verdict["peak_step"] == 17500


def test_overtraining_verdict_inconclusive_when_gap_small():
    all_metrics = [
        _metrics(5000, angular_mae=0.3, corr_omega=0.9, turn_agreement=0.5, stop_accuracy=0.3),
        _metrics(17500, angular_mae=0.10, corr_omega=0.97, turn_agreement=0.85, stop_accuracy=0.75),
        _metrics(20000, angular_mae=0.11, corr_omega=0.965, turn_agreement=0.84, stop_accuracy=0.74),
    ]
    scores = {m["step"]: apc.compute_weighted_score(m, all_metrics) for m in all_metrics}
    verdict = apc.overtraining_verdict(all_metrics, scores)
    assert verdict["verdict"] == "FULL-DATA OVERTRAINING INCONCLUSIVE"


# --- parse_checkpoint_arg ----------------------------------------------------------------

def test_parse_checkpoint_arg_splits_step_and_dir():
    step, path = apc.parse_checkpoint_arg("17500=outputs/eval/step17500")
    assert step == 17500
    assert path == Path("outputs/eval/step17500")


def test_parse_checkpoint_arg_rejects_missing_equals():
    import argparse
    with pytest.raises(argparse.ArgumentTypeError):
        apc.parse_checkpoint_arg("17500_outputs/eval")


# --- main() end-to-end (catches key-name mismatches between load_checkpoint_eval's dict and
# COMPARISON_CSV_FIELDS that per-function unit tests above cannot see) ----------------------

def test_main_writes_comparison_csv_with_declared_fields(tmp_path, monkeypatch):
    rows = _simple_rows(10)
    dirs = {step: _write_eval_dir(tmp_path, f"step{step}", rows=rows) for step in (5000, 20000)}
    output_dir = tmp_path / "comparison"
    argv = ["analyze_production_checkpoints.py", "--output", str(output_dir)]
    for step, d in dirs.items():
        argv += ["--checkpoint", f"{step}={d}"]
    monkeypatch.setattr(sys, "argv", argv)
    assert apc.main() == 0

    with (output_dir / "checkpoint_comparison.csv").open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == list(apc.COMPARISON_CSV_FIELDS)
        written_rows = list(reader)
    assert {int(r["checkpoint_step"]) for r in written_rows} == {5000, 20000}
    assert (output_dir / "checkpoint_trends.html").is_file()
    assert (output_dir / "report.json").is_file()
