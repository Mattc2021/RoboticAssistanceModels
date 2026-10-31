"""Tests for scripts/analyze_loss_weighting_ablation.py's pure aggregation/selection logic --
no GPU required. Operates on synthetic summary.json + failure_analysis.csv fixtures, the
same files scripts/evaluate_rover_vla.py writes for real."""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "analyze_loss_weighting_ablation.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("analyze_loss_weighting_ablation", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


alwa = _load_module()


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
        "num_frames": len(rows), "mae_linear_velocity": 0.02, "mae_angular_velocity": 0.05,
        "turn_direction_agreement": 0.9, "stop_accuracy": 0.8,
        "failure_counts": failure_counts or {"WRONG_TURN_DIRECTION": 0, "FAIL_TO_STOP": 0},
    }
    if extra_summary:
        summary.update(extra_summary)
    (eval_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return eval_dir


def _row(pred_v, pred_omega, expert_v, expert_omega):
    return {"pred_v": pred_v, "pred_omega": pred_omega, "expert_v": expert_v, "expert_omega": expert_omega}


# --- direction_breakdown -----------------------------------------------------------------

def test_direction_breakdown_splits_by_raw_expert_omega_sign_and_magnitude():
    rows = [
        _row(0.1, -0.3, 0.1, -0.3),   # right turn
        _row(0.1, 0.02, 0.1, 0.02),   # near-zero
        _row(0.1, 0.3, 0.1, 0.3),     # left turn
    ]
    result = alwa.direction_breakdown(rows)
    assert result["expert_omega_lt_neg0.05"]["count"] == 1
    assert result["expert_omega_near_zero"]["count"] == 1
    assert result["expert_omega_gt_pos0.05"]["count"] == 1


def test_direction_breakdown_class_agreement_rate():
    # Both frames are left turns by expert, but one is mispredicted as right.
    rows = [_row(0.1, 0.3, 0.1, 0.3), _row(0.1, -0.3, 0.1, 0.3)]
    result = alwa.direction_breakdown(rows)
    assert result["expert_omega_gt_pos0.05"]["count"] == 2
    assert result["expert_omega_gt_pos0.05"]["class_agreement_rate"] == pytest.approx(0.5)


def test_direction_breakdown_empty_group_reports_zero_count():
    rows = [_row(0.1, 0.3, 0.1, 0.3)]  # only a left turn
    result = alwa.direction_breakdown(rows)
    assert result["expert_omega_lt_neg0.05"] == {"count": 0}
    assert result["expert_omega_near_zero"] == {"count": 0}


# --- load_variant_metrics -----------------------------------------------------------------

def test_load_variant_metrics_assembles_from_real_files(tmp_path):
    rows = [_row(0.1, 0.3, 0.1, 0.3), _row(0.0, 0.0, 0.0, 0.0)] * 5
    eval_dir = _write_eval_dir(tmp_path, "A", rows=rows, failure_counts={"WRONG_TURN_DIRECTION": 1, "FAIL_TO_STOP": 2})
    metrics = alwa.load_variant_metrics("A", eval_dir)
    assert metrics["variant"] == "A"
    assert metrics["num_frames"] == 10
    assert metrics["wrong_turn_count"] == 1
    assert metrics["fail_to_stop_count"] == 2
    assert metrics["corr_v"] is not None
    assert metrics["corr_omega"] is not None
    assert "near_zero_omega_diagnostic" in metrics
    assert "direction_breakdown" in metrics


# --- select_weighting_recipe ---------------------------------------------------------------

def _variant(name, *, linear_mae, angular_mae, turn_agreement, stop_accuracy, corr_omega, median_abs_pred_omega_near_zero):
    return {
        "variant": name, "linear_mae": linear_mae, "angular_mae": angular_mae,
        "turn_agreement": turn_agreement, "stop_accuracy": stop_accuracy, "corr_omega": corr_omega,
        "near_zero_omega_diagnostic": {"count": 10, "median_abs_pred_omega": median_abs_pred_omega_near_zero},
    }


def test_select_weighting_recipe_picks_lowest_near_zero_median_among_eligible():
    variants = [
        _variant("A", linear_mae=0.02, angular_mae=0.10, turn_agreement=0.80, stop_accuracy=0.40, corr_omega=0.97, median_abs_pred_omega_near_zero=0.12),
        _variant("B", linear_mae=0.02, angular_mae=0.09, turn_agreement=0.81, stop_accuracy=0.50, corr_omega=0.98, median_abs_pred_omega_near_zero=0.10),
        _variant("C", linear_mae=0.02, angular_mae=0.08, turn_agreement=0.82, stop_accuracy=0.60, corr_omega=0.98, median_abs_pred_omega_near_zero=0.05),
    ]
    result = alwa.select_weighting_recipe(variants)
    assert result["verdict"] == "LOSS WEIGHTING SELECTED"
    assert result["selected_variant"] == "C"


def test_select_weighting_recipe_rejects_candidate_that_breaks_turning():
    variants = [
        _variant("A", linear_mae=0.02, angular_mae=0.10, turn_agreement=0.80, stop_accuracy=0.40, corr_omega=0.97, median_abs_pred_omega_near_zero=0.12),
        _variant("B", linear_mae=0.02, angular_mae=0.08, turn_agreement=0.50, stop_accuracy=0.60, corr_omega=0.97, median_abs_pred_omega_near_zero=0.02),  # turning regressed badly
    ]
    result = alwa.select_weighting_recipe(variants)
    assert result["verdict"] == "LOSS WEIGHTING REJECTED"
    assert result["selected_variant"] == "A"
    assert "B" in result["rejected"]


def test_select_weighting_recipe_rejects_candidate_with_low_corr_omega():
    variants = [
        _variant("A", linear_mae=0.02, angular_mae=0.10, turn_agreement=0.80, stop_accuracy=0.40, corr_omega=0.97, median_abs_pred_omega_near_zero=0.12),
        _variant("B", linear_mae=0.02, angular_mae=0.08, turn_agreement=0.81, stop_accuracy=0.60, corr_omega=0.80, median_abs_pred_omega_near_zero=0.02),
    ]
    result = alwa.select_weighting_recipe(variants)
    assert result["verdict"] == "LOSS WEIGHTING REJECTED"


def test_select_weighting_recipe_rejects_candidate_that_worsens_linear_mae():
    variants = [
        _variant("A", linear_mae=0.02, angular_mae=0.10, turn_agreement=0.80, stop_accuracy=0.40, corr_omega=0.97, median_abs_pred_omega_near_zero=0.12),
        _variant("B", linear_mae=0.10, angular_mae=0.08, turn_agreement=0.81, stop_accuracy=0.60, corr_omega=0.98, median_abs_pred_omega_near_zero=0.02),
    ]
    result = alwa.select_weighting_recipe(variants)
    assert result["verdict"] == "LOSS WEIGHTING REJECTED"


def test_select_weighting_recipe_tie_break_by_stop_accuracy():
    variants = [
        _variant("A", linear_mae=0.02, angular_mae=0.10, turn_agreement=0.80, stop_accuracy=0.40, corr_omega=0.97, median_abs_pred_omega_near_zero=0.12),
        _variant("B", linear_mae=0.02, angular_mae=0.08, turn_agreement=0.81, stop_accuracy=0.50, corr_omega=0.98, median_abs_pred_omega_near_zero=0.05),
        _variant("C", linear_mae=0.02, angular_mae=0.08, turn_agreement=0.81, stop_accuracy=0.90, corr_omega=0.98, median_abs_pred_omega_near_zero=0.05),
    ]
    result = alwa.select_weighting_recipe(variants)
    assert result["selected_variant"] == "C"  # same median, C wins on higher stop_accuracy


def test_select_weighting_recipe_missing_control_raises():
    variants = [_variant("B", linear_mae=0.02, angular_mae=0.08, turn_agreement=0.81, stop_accuracy=0.60, corr_omega=0.98, median_abs_pred_omega_near_zero=0.02)]
    with pytest.raises(ValueError, match="control"):
        alwa.select_weighting_recipe(variants)


# --- main() end-to-end ----------------------------------------------------------------------

def test_main_writes_comparison_csv_with_declared_fields(tmp_path, monkeypatch):
    rows = [_row(0.1, 0.3, 0.1, 0.3), _row(0.0, 0.02, 0.0, 0.02)] * 5
    dirs = {name: _write_eval_dir(tmp_path, name, rows=rows) for name in ("A", "B")}
    output_dir = tmp_path / "comparison"
    argv = ["analyze_loss_weighting_ablation.py", "--output", str(output_dir)]
    for name, d in dirs.items():
        argv += ["--variant", f"{name}={d}"]
    monkeypatch.setattr(sys, "argv", argv)
    assert alwa.main() == 0

    with (output_dir / "ablation_comparison.csv").open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == list(alwa.COMPARISON_CSV_FIELDS)
        written_rows = list(reader)
    assert {r["variant"] for r in written_rows} == {"A", "B"}
    assert (output_dir / "report.json").is_file()


def test_parse_variant_arg_splits_name_and_dir():
    name, path = alwa.parse_variant_arg("B=outputs/eval/b")
    assert name == "B"
    assert path == Path("outputs/eval/b")


def test_parse_variant_arg_rejects_missing_equals():
    import argparse
    with pytest.raises(argparse.ArgumentTypeError):
        alwa.parse_variant_arg("B_outputs/eval")
