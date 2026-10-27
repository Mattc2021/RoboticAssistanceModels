"""scripts/analyze_vla_predictions.py: classification, confusion matrices,
stop classification, correlation/bias calculation, per-episode
aggregation, malformed-CSV handling, normalization-metadata inspection,
and report generation. No GPU needed -- this reads a plain CSV, never a
model or checkpoint weights (except the normalizer's own small safetensors
buffers, read read-only).
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "analyze_vla_predictions.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("analyze_vla_predictions", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod():
    return _load_module()


def _row(frame, episode_index, pred_v, pred_omega, expert_v, expert_omega, failure_category=""):
    return {"frame": frame, "episode_index": episode_index, "pred_v": pred_v, "pred_omega": pred_omega,
           "expert_v": expert_v, "expert_omega": expert_omega, "failure_category": failure_category}


def _write_failure_analysis_csv(path: Path, rows: list[dict], columns=None):
    columns = columns or ["frame", "episode_index", "pred_v", "pred_omega", "expert_v", "expert_omega", "failure_category"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in columns})


# --- loading / malformed CSV handling --------------------------------------------------


def test_load_predictions_reads_valid_csv(mod, tmp_path):
    path = tmp_path / "failure_analysis.csv"
    _write_failure_analysis_csv(path, [_row(0, 0, 0.1, 0.2, 0.1, 0.2)])
    rows = mod.load_predictions(path)
    assert len(rows) == 1
    assert rows[0]["pred_v"] == 0.1


def test_load_predictions_rejects_wheel_velocity_columns(mod, tmp_path):
    path = tmp_path / "failure_analysis.csv"
    columns = ["frame", "episode_index", "pred_left_wheel_velocity_mps", "pred_right_wheel_velocity_mps",
              "expert_left_wheel_velocity_mps", "expert_right_wheel_velocity_mps", "failure_category"]
    _write_failure_analysis_csv(path, [{"frame": 0, "episode_index": 0, "pred_left_wheel_velocity_mps": 0.1,
                                        "pred_right_wheel_velocity_mps": 0.1, "expert_left_wheel_velocity_mps": 0.1,
                                        "expert_right_wheel_velocity_mps": 0.1, "failure_category": ""}], columns=columns)
    with pytest.raises(mod.MissingPredictionColumnsError, match="missing required column"):
        mod.load_predictions(path)


def test_load_predictions_handles_missing_episode_index_gracefully(mod, tmp_path):
    path = tmp_path / "failure_analysis.csv"
    _write_failure_analysis_csv(path, [_row(0, None, 0.1, 0.2, 0.1, 0.2)],
                               columns=["frame", "pred_v", "pred_omega", "expert_v", "expert_omega", "failure_category"])
    rows = mod.load_predictions(path)
    assert rows[0]["episode_index"] is None


# --- angular/linear classification + confusion matrix -----------------------------------


def test_build_confusion_matrix_counts_correctly(mod):
    matrix = mod.build_confusion_matrix(["right_turn", "right_turn", "left_turn"], ["right_turn", "left_turn", "left_turn"],
                                        mod.ANGULAR_LABELS)
    assert matrix["right_turn"]["right_turn"] == 1
    assert matrix["right_turn"]["left_turn"] == 1
    assert matrix["left_turn"]["left_turn"] == 1
    assert matrix["straight"]["straight"] == 0


def test_classification_metrics_perfect_predictions(mod):
    matrix = mod.build_confusion_matrix(["right_turn", "straight", "left_turn"], ["right_turn", "straight", "left_turn"],
                                        mod.ANGULAR_LABELS)
    metrics = mod.classification_metrics(matrix, mod.ANGULAR_LABELS)
    assert metrics["accuracy"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0


def test_classification_metrics_handles_zero_support_category(mod):
    """A label with zero support anywhere must report None, never crash
    or fabricate a 0.0 precision/recall."""
    matrix = mod.build_confusion_matrix(["right_turn", "right_turn"], ["right_turn", "right_turn"], mod.ANGULAR_LABELS)
    metrics = mod.classification_metrics(matrix, mod.ANGULAR_LABELS)
    assert metrics["per_class"]["straight"]["precision"] is None
    assert metrics["per_class"]["straight"]["recall"] is None
    assert metrics["per_class"]["straight"]["support"] == 0
    assert metrics["accuracy"] == 1.0  # the two real predictions were both correct


def test_angular_classification_uses_established_convention(mod):
    summary = mod.build_summary([
        {"expert_v": 0.0, "pred_v": 0.0, "expert_omega": 0.3, "pred_omega": 0.3, "failure_category": "", "episode_index": 0, "frame": 0},
    ])
    # positive omega -> left_turn, per src/vla/schemas.py's documented sign convention.
    assert summary["expert_angular_distribution"]["counts"][mod.LEFT_TURN_LABEL] == 1


# --- stop/motion confusion (Requirement 8) ----------------------------------------------


def test_stop_motion_confusion_counts(mod):
    rows = [
        {"expert_v": 0.0, "expert_omega": 0.0, "pred_v": 0.0, "pred_omega": 0.0, "failure_category": "", "episode_index": 0, "frame": 0},  # stop->stop
        {"expert_v": 0.0, "expert_omega": 0.0, "pred_v": 0.6, "pred_omega": 0.0, "failure_category": "", "episode_index": 0, "frame": 1},  # stop->moving
        {"expert_v": 0.6, "expert_omega": 0.0, "pred_v": 0.0, "pred_omega": 0.0, "failure_category": "", "episode_index": 0, "frame": 2},  # moving->stop
        {"expert_v": 0.6, "expert_omega": 0.0, "pred_v": 0.6, "pred_omega": 0.0, "failure_category": "", "episode_index": 0, "frame": 3},  # moving->moving
    ]
    summary = mod.build_summary(rows)
    stop = summary["stop_motion_confusion"]
    assert stop["expert_stop_predicted_stop"] == 1
    assert stop["expert_stop_predicted_moving"] == 1
    assert stop["expert_moving_predicted_stop"] == 1
    assert stop["expert_moving_predicted_moving"] == 1
    assert stop["precision"] == pytest.approx(0.5)
    assert stop["recall"] == pytest.approx(0.5)


def test_stop_motion_confusion_zero_count_handling(mod):
    rows = [{"expert_v": 0.6, "expert_omega": 0.0, "pred_v": 0.6, "pred_omega": 0.0, "failure_category": "", "episode_index": 0, "frame": 0}]
    summary = mod.build_summary(rows)
    stop = summary["stop_motion_confusion"]
    assert stop["expert_stop_predicted_stop"] == 0
    assert stop["precision"] is None  # no predicted-stop frames at all
    assert stop["recall"] is None     # no expert-stop frames at all


# --- correlation / bias / magnitude -------------------------------------------------------


def test_correlation_or_none_basic(mod):
    assert mod.correlation_or_none([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert mod.correlation_or_none([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == pytest.approx(-1.0)


def test_correlation_or_none_returns_none_for_constant_input(mod):
    assert mod.correlation_or_none([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
    assert mod.correlation_or_none([], []) is None
    assert mod.correlation_or_none([1.0], [1.0]) is None


def test_mae_and_rmse(mod):
    expert = [0.0, 0.0, 0.0]
    pred = [1.0, -1.0, 2.0]
    assert mod.mae(expert, pred) == pytest.approx((1 + 1 + 2) / 3)
    assert mod.rmse(expert, pred) == pytest.approx(((1 + 1 + 4) / 3) ** 0.5)


def test_bias_detects_signed_offset(mod):
    expert = [0.0, 0.0]
    pred = [0.5, 0.5]
    assert mod.bias(expert, pred) == pytest.approx(0.5)


def test_magnitude_calibration_ratio(mod):
    result = mod.magnitude_calibration([0.5, -0.5], [1.0, -1.0])
    assert result["expert_abs_mean"] == pytest.approx(0.5)
    assert result["pred_abs_mean"] == pytest.approx(1.0)
    assert result["pred_over_expert_ratio"] == pytest.approx(2.0)


def test_magnitude_calibration_handles_zero_expert_magnitude(mod):
    result = mod.magnitude_calibration([0.0, 0.0], [0.5, 0.5])
    assert result["pred_over_expert_ratio"] is None  # division by zero avoided, not fabricated


# --- per-episode aggregation (Requirement 13) ---------------------------------------------


def test_per_episode_analysis_groups_correctly(mod):
    rows = [
        {"frame": 0, "episode_index": 0, "expert_v": 0.0, "expert_omega": 0.0, "pred_v": 0.0, "pred_omega": 0.0, "failure_category": ""},
        {"frame": 1, "episode_index": 0, "expert_v": 0.6, "expert_omega": 0.3, "pred_v": 0.6, "pred_omega": 0.3, "failure_category": ""},
        {"frame": 2, "episode_index": 1, "expert_v": -0.6, "expert_omega": -0.3, "pred_v": 0.6, "pred_omega": 0.3, "failure_category": ""},
    ]
    results = mod.per_episode_analysis(rows)
    assert len(results) == 2
    by_idx = {r["episode_index"]: r for r in results}
    assert by_idx[0]["frame_count"] == 2
    assert by_idx[0]["angular_accuracy"] == 1.0  # both frames matched perfectly
    assert by_idx[1]["angular_accuracy"] == 0.0  # expert right_turn, predicted left_turn


def test_per_episode_analysis_empty_when_no_episode_index(mod):
    rows = [{"frame": 0, "episode_index": None, "expert_v": 0.0, "expert_omega": 0.0, "pred_v": 0.0, "pred_omega": 0.0, "failure_category": ""}]
    assert mod.per_episode_analysis(rows) == []


# --- normalization metadata inspection (Requirements 17/18) -------------------------------


def test_inspect_normalization_metadata_reports_not_found_cleanly(mod, tmp_path):
    result = mod.inspect_normalization_metadata(None)
    assert result["found"] is False
    result2 = mod.inspect_normalization_metadata(tmp_path / "does_not_exist")
    assert result2["found"] is False


def test_find_processor_state_file_returns_none_without_guessing(mod, tmp_path):
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    assert mod.find_processor_state_file(checkpoint_dir, "policy_preprocessor.json", "normalizer_processor") is None

    (checkpoint_dir / "policy_preprocessor.json").write_text(json.dumps({"steps": [{"registry_name": "device_processor", "config": {}}]}), encoding="utf-8")
    assert mod.find_processor_state_file(checkpoint_dir, "policy_preprocessor.json", "normalizer_processor") is None


def test_find_processor_state_file_finds_the_matching_step(mod, tmp_path):
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "policy_preprocessor.json").write_text(json.dumps({
        "steps": [{"registry_name": "normalizer_processor", "config": {}, "state_file": "norm.safetensors"}],
    }), encoding="utf-8")
    found = mod.find_processor_state_file(checkpoint_dir, "policy_preprocessor.json", "normalizer_processor")
    assert found == checkpoint_dir / "norm.safetensors"


# --- diagnostic conclusions ---------------------------------------------------------------


def test_diagnostic_conclusions_fires_stop_collapse(mod):
    rows = [{"frame": i, "episode_index": 0, "expert_v": 0.0, "expert_omega": 0.0, "pred_v": 0.6, "pred_omega": 0.0, "failure_category": ""}
           for i in range(10)]
    summary = mod.build_summary(rows)
    conclusions = mod.diagnostic_conclusions(summary)
    assert any("STOP COLLAPSE" in c for c in conclusions)


def test_diagnostic_conclusions_fires_angular_sign_failure(mod):
    rows = [
        {"frame": i, "episode_index": 0, "expert_v": 0.0, "pred_v": 0.0,
         "expert_omega": float(i - 5), "pred_omega": -float(i - 5), "failure_category": ""}
        for i in range(10)
    ]
    summary = mod.build_summary(rows)
    conclusions = mod.diagnostic_conclusions(summary)
    assert any("ANGULAR SIGN FAILURE" in c for c in conclusions)


def test_diagnostic_conclusions_empty_for_well_calibrated_predictions(mod):
    rows = [
        {"frame": i, "episode_index": 0, "expert_v": 0.2 * ((-1) ** i), "pred_v": 0.2 * ((-1) ** i),
         "expert_omega": 0.3 * ((-1) ** (i // 2)), "pred_omega": 0.3 * ((-1) ** (i // 2)), "failure_category": ""}
        for i in range(20)
    ]
    summary = mod.build_summary(rows)
    conclusions = mod.diagnostic_conclusions(summary)
    assert conclusions == []


# --- full CLI pipeline / report generation -------------------------------------------------


def test_cli_generates_all_outputs(mod, tmp_path):
    evaluation_dir = tmp_path / "eval_run"
    evaluation_dir.mkdir()
    rows = [_row(i, i % 2, 0.1 * (i % 3 - 1), 0.2 * (i % 3 - 1), 0.1 * (i % 3 - 1), 0.2 * (i % 3 - 1),
                failure_category="WRONG_TURN_DIRECTION" if i == 0 else "") for i in range(10)]
    _write_failure_analysis_csv(evaluation_dir / "failure_analysis.csv", rows)
    (evaluation_dir / "summary.json").write_text(json.dumps({"errors": []}), encoding="utf-8")

    old_argv = sys.argv
    try:
        sys.argv = ["analyze_vla_predictions.py", "--evaluation-dir", str(evaluation_dir)]
        exit_code = mod.main()
    finally:
        sys.argv = old_argv

    assert exit_code == 0
    output_dir = evaluation_dir / "prediction_analysis"
    for name in ("prediction_analysis_summary.json", "prediction_analysis_by_episode.csv",
                "angular_confusion_matrix.csv", "motion_confusion_matrix.csv", "prediction_analysis_report.html"):
        assert (output_dir / name).is_file()
    for name, _ in mod.PLOT_BUILDERS_FRAMES:
        assert (output_dir / f"prediction_analysis_{name}.html").is_file()

    summary = json.loads((output_dir / "prediction_analysis_summary.json").read_text(encoding="utf-8"))
    assert summary["num_frames"] == 10
    assert "diagnostic_conclusions" in summary
    assert "normalization_metadata" in summary


def test_cli_rejects_missing_failure_analysis_file(mod, tmp_path, capsys):
    evaluation_dir = tmp_path / "eval_run_missing"
    evaluation_dir.mkdir()
    old_argv = sys.argv
    try:
        sys.argv = ["analyze_vla_predictions.py", "--evaluation-dir", str(evaluation_dir)]
        exit_code = mod.main()
    finally:
        sys.argv = old_argv
    assert exit_code == 2
    assert "CONFIGURATION ERROR" in capsys.readouterr().out


def test_cli_rejects_malformed_csv_missing_columns(mod, tmp_path, capsys):
    evaluation_dir = tmp_path / "eval_run_bad"
    evaluation_dir.mkdir()
    (evaluation_dir / "failure_analysis.csv").write_text("frame,episode_index\n0,0\n", encoding="utf-8")

    old_argv = sys.argv
    try:
        sys.argv = ["analyze_vla_predictions.py", "--evaluation-dir", str(evaluation_dir)]
        exit_code = mod.main()
    finally:
        sys.argv = old_argv
    assert exit_code == 2
    assert "CONFIGURATION ERROR" in capsys.readouterr().out


def test_cli_never_modifies_failure_analysis_csv(mod, tmp_path):
    evaluation_dir = tmp_path / "eval_run_untouched"
    evaluation_dir.mkdir()
    rows = [_row(i, 0, 0.1, 0.1, 0.1, 0.1) for i in range(5)]
    csv_path = evaluation_dir / "failure_analysis.csv"
    _write_failure_analysis_csv(csv_path, rows)
    before = csv_path.read_bytes()

    old_argv = sys.argv
    try:
        sys.argv = ["analyze_vla_predictions.py", "--evaluation-dir", str(evaluation_dir)]
        mod.main()
    finally:
        sys.argv = old_argv

    assert csv_path.read_bytes() == before


# --- real repo artifact, only if present ---------------------------------------------------


def test_real_evaluation_run_analyzes_cleanly_if_present(mod):
    evaluation_dir = ROOT / "outputs" / "vla" / "evaluation" / "full_episode_v1_stratified_2500"
    if not (evaluation_dir / "failure_analysis.csv").is_file():
        pytest.skip("no outputs/vla/evaluation/full_episode_v1_stratified_2500 in this environment")
    rows = mod.load_predictions(evaluation_dir / "failure_analysis.csv")
    summary = mod.build_summary(rows)
    assert summary["num_frames"] == len(rows)
