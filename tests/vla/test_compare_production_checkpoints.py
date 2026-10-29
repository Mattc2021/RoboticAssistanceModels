"""Tests for scripts/compare_production_checkpoints.py's pure scoring/
selection logic -- no GPU/checkpoint required."""
import importlib.util
import sys
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "compare_production_checkpoints.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("compare_production_checkpoints", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


cpc = _load_module()


def _metrics(step, angular_mae, corr_omega, turn_agreement, stop_accuracy):
    return {
        "checkpoint_step": step, "checkpoint_dir": f"dir_{step}",
        "linear_mae": 0.03, "angular_mae": angular_mae, "turn_agreement": turn_agreement,
        "motion_agreement": 0.9, "stop_accuracy": stop_accuracy, "reverse_accuracy": 0.9,
        "corr_v": 0.9, "corr_omega": corr_omega, "wrong_turn_count": 1, "fail_to_stop_count": 1,
    }


def test_score_checkpoint_counts_thresholds_met():
    all_pass = _metrics(1, 0.1, 0.99, 0.9, 0.9)
    none_pass = _metrics(2, 0.5, 0.5, 0.3, 0.1)
    assert cpc.score_checkpoint(all_pass)[0] == 4
    assert cpc.score_checkpoint(none_pass)[0] == 0


def test_select_best_checkpoint_prefers_more_thresholds_met():
    checkpoints = [
        _metrics(5000, 0.30, 0.90, 0.60, 0.40),   # meets 0 thresholds
        _metrics(10000, 0.15, 0.97, 0.85, 0.75),  # meets all 4
    ]
    best = cpc.select_best_checkpoint(checkpoints)
    assert best["checkpoint_step"] == 10000


def test_select_best_checkpoint_tiebreaks_by_lowest_angular_mae():
    checkpoints = [
        _metrics(5000, 0.19, 0.97, 0.85, 0.75),   # meets all 4, higher angular_mae
        _metrics(10000, 0.10, 0.97, 0.85, 0.75),  # meets all 4, lower angular_mae -- wins
    ]
    best = cpc.select_best_checkpoint(checkpoints)
    assert best["checkpoint_step"] == 10000


def test_select_best_checkpoint_handles_none_values_without_crashing():
    checkpoints = [
        _metrics(5000, None, None, None, None),
        _metrics(10000, 0.15, 0.97, 0.85, 0.75),
    ]
    best = cpc.select_best_checkpoint(checkpoints)
    assert best["checkpoint_step"] == 10000


def test_select_best_checkpoint_empty_raises():
    with pytest.raises(ValueError):
        cpc.select_best_checkpoint([])


def test_parse_checkpoint_arg_splits_step_and_dir():
    step, path = cpc.parse_checkpoint_arg("5000=outputs/vla/training/run/checkpoint_step_5000")
    assert step == 5000
    assert path == Path("outputs/vla/training/run/checkpoint_step_5000")


def test_parse_checkpoint_arg_rejects_missing_equals():
    import argparse
    with pytest.raises(argparse.ArgumentTypeError):
        cpc.parse_checkpoint_arg("5000_outputs/foo")
