"""scripts/plot_vla_history.py: discovery, association, CSV table, and
report generation, against synthetic temporary run directories. No GPU
needed -- this script only reads summary.json/training_log.csv files that
training/evaluation already wrote, so none of this requires SmolVLA or
real training/evaluation to run.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "plot_vla_history.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("plot_vla_history", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    # Must be registered in sys.modules before exec: the module defines dataclasses under
    # `from __future__ import annotations`, and dataclasses resolves string annotations via
    # sys.modules.get(cls.__module__) -- without this it raises AttributeError on a None module.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod():
    return _load_module()


def _write_training_run(root: Path, name: str, *, steps=10, with_new_timing_fields=True, loss_rows=None):
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "steps": steps, "train_episode_count": 3, "train_frame_count": 90,
        "initial_loss": 0.5, "final_loss": 0.1, "median_loss_last_10pct": 0.12,
        "median_step_latency_ms": 200.0, "duration_s": 60.0,
        "checkpoint_dir": str(run_dir / "checkpoint"), "dataset_repo_id": f"rover/{name}",
        "dataset_metadata": {"schema_version": "3.0"}, "seed": 42, "errors": [],
    }
    if with_new_timing_fields:
        summary["median_batch_latency_ms"] = 5.0
        summary["median_total_step_latency_ms"] = 205.0
        summary["peak_gpu_memory_mb"] = 1000.0
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    rows = loss_rows if loss_rows is not None else [(i, 0.5 - i * 0.01) for i in range(steps)]
    header = "step,loss,batch_latency_ms,train_latency_ms,total_latency_ms" if with_new_timing_fields else "step,loss,latency_ms"
    with (run_dir / "training_log.csv").open("w", encoding="utf-8") as f:
        f.write(header + "\n")
        for step, loss in rows:
            if with_new_timing_fields:
                f.write(f"{step},{loss},5.0,200.0,205.0\n")
            else:
                f.write(f"{step},{loss},200.0\n")
    return run_dir


def _write_evaluation_run(root: Path, name: str, *, checkpoint_dir=None, minimal=False):
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {"num_frames": 40, "errors": []} if minimal else {
        "num_frames": 40, "mae_linear_velocity": 0.1, "mae_angular_velocity": 0.2,
        "turn_direction_agreement": 0.7, "motion_category_agreement": 0.8, "stop_accuracy": 0.3,
        "reverse_accuracy": 0.6, "mean_action_magnitude_error": 0.05, "mean_action_smoothness": 0.02,
        "median_inference_latency_ms": 40.0, "finite_action_rate": 1.0,
        "failure_counts": {"WRONG_TURN_DIRECTION": 5, "OVERSHOOT": 2, "FAIL_TO_STOP": 1},
        "errors": [],
    }
    if checkpoint_dir is not None:
        summary["checkpoint_dir"] = str(checkpoint_dir)
        summary["dataset_root"] = "datasets/custom/vla/lerobot/x"
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return run_dir


# --- discovery -------------------------------------------------------------------


def test_discovers_multiple_historical_training_and_evaluation_runs(mod, tmp_path):
    training_root = tmp_path / "training"
    evaluation_root = tmp_path / "evaluation"
    _write_training_run(training_root, "run_a")
    _write_training_run(training_root, "run_b")
    _write_evaluation_run(evaluation_root, "run_a")

    training_runs = mod.discover_training_runs(training_root)
    evaluation_runs = mod.discover_evaluation_runs(evaluation_root)
    assert set(training_runs) == {"run_a", "run_b"}
    assert set(evaluation_runs) == {"run_a"}


def test_discover_returns_empty_for_nonexistent_root(mod, tmp_path):
    assert mod.discover_training_runs(tmp_path / "does_not_exist") == {}
    assert mod.discover_evaluation_runs(tmp_path / "does_not_exist") == {}


def test_malformed_run_is_skipped_with_a_warning_not_a_crash(mod, tmp_path, capsys):
    training_root = tmp_path / "training"
    good_dir = training_root / "good_run"
    bad_dir = training_root / "bad_run"
    good_dir.mkdir(parents=True)
    bad_dir.mkdir(parents=True)
    (good_dir / "summary.json").write_text(json.dumps({"steps": 5, "errors": []}), encoding="utf-8")
    (bad_dir / "summary.json").write_text("{not valid json", encoding="utf-8")

    runs = mod.discover_training_runs(training_root)
    assert set(runs) == {"good_run"}
    assert "WARNING" in capsys.readouterr().out


def test_non_dict_json_is_skipped_with_a_warning(mod, tmp_path, capsys):
    training_root = tmp_path / "training"
    run_dir = training_root / "listy_run"
    run_dir.mkdir(parents=True)
    (run_dir / "summary.json").write_text(json.dumps([1, 2, 3]), encoding="utf-8")

    runs = mod.discover_training_runs(training_root)
    assert runs == {}
    assert "WARNING" in capsys.readouterr().out


def test_historical_discovery_never_modifies_source_files(mod, tmp_path):
    training_root = tmp_path / "training"
    run_dir = _write_training_run(training_root, "run_a")
    before = (run_dir / "summary.json").read_bytes()
    mod.build_history(training_root, tmp_path / "evaluation")
    after = (run_dir / "summary.json").read_bytes()
    assert before == after


# --- missing metrics -------------------------------------------------------------


def test_missing_metrics_become_none_not_fabricated(mod, tmp_path):
    training_root = tmp_path / "training"
    evaluation_root = tmp_path / "evaluation"
    _write_training_run(training_root, "old_run", with_new_timing_fields=False)
    records = mod.build_history(training_root, evaluation_root)
    row = mod.record_to_row(records[0])
    # This run predates median_batch_latency_ms/median_total_step_latency_ms/peak_gpu_memory_mb.
    assert row["median_batch_latency_ms"] is None
    assert row["median_total_step_latency_ms"] is None
    assert row["peak_gpu_memory_mb"] is None
    # What IS present must still be correct.
    assert row["median_step_latency_ms"] == 200.0


def test_evaluation_only_record_has_none_training_fields(mod, tmp_path):
    evaluation_root = tmp_path / "evaluation"
    _write_evaluation_run(evaluation_root, "eval_only")
    records = mod.build_history(tmp_path / "training", evaluation_root)
    row = mod.record_to_row(records[0])
    assert row["training_steps"] is None
    assert row["mae_linear_velocity"] == 0.1


# --- association -------------------------------------------------------------------


def test_exact_name_match_merges_training_and_evaluation(mod, tmp_path):
    training_root = tmp_path / "training"
    evaluation_root = tmp_path / "evaluation"
    _write_training_run(training_root, "shared_name")
    _write_evaluation_run(evaluation_root, "shared_name")

    records = mod.build_history(training_root, evaluation_root)
    assert len(records) == 1
    assert records[0].association == "exact_name_match"
    assert records[0].has_training and records[0].has_evaluation


def test_checkpoint_dir_match_takes_priority_over_name_mismatch(mod, tmp_path):
    training_root = tmp_path / "training"
    evaluation_root = tmp_path / "evaluation"
    train_dir = _write_training_run(training_root, "train_name")
    checkpoint_dir = train_dir / "checkpoint"
    # Eval run has a totally different name, but records the real checkpoint path used.
    _write_evaluation_run(evaluation_root, "totally_different_eval_name", checkpoint_dir=checkpoint_dir)

    records = mod.build_history(training_root, evaluation_root)
    assert len(records) == 1
    assert records[0].run_name == "train_name"
    assert records[0].association == "checkpoint_dir_match"


def test_unrelated_runs_are_never_merged_without_proof(mod, tmp_path):
    """Mirrors the real repo's approach_v1_run1 (training) vs.
    approach_v1_run1_test (evaluation): similar names, no exact match, no
    checkpoint_dir on the eval side -- must stay two separate records."""
    training_root = tmp_path / "training"
    evaluation_root = tmp_path / "evaluation"
    _write_training_run(training_root, "approach_v1_run1")
    _write_evaluation_run(evaluation_root, "approach_v1_run1_test")

    records = mod.build_history(training_root, evaluation_root)
    assert len(records) == 2
    by_name = {r.run_name: r for r in records}
    assert by_name["approach_v1_run1"].has_evaluation is False
    assert by_name["approach_v1_run1_test"].has_training is False
    assert all(r.association == "none" for r in records)


# --- current-run selection -------------------------------------------------------


def test_explicit_current_run_is_used_verbatim_not_inferred(mod, tmp_path):
    training_root = tmp_path / "training"
    _write_training_run(training_root, "run_a")
    _write_training_run(training_root, "run_b")
    records = mod.build_history(training_root, tmp_path / "evaluation")

    run_name, inferred = mod.select_current_run(records, "run_a")
    assert run_name == "run_a"
    assert inferred is False


def test_current_run_is_inferred_as_newest_by_mtime_when_omitted(mod, tmp_path):
    import os
    import time

    training_root = tmp_path / "training"
    _write_training_run(training_root, "older_run")
    time.sleep(0.05)
    _write_training_run(training_root, "newer_run")
    # Make the mtime difference unambiguous regardless of filesystem timestamp resolution.
    older_summary = training_root / "older_run" / "summary.json"
    newer_summary = training_root / "newer_run" / "summary.json"
    os.utime(older_summary, (1000, 1000))
    os.utime(newer_summary, (2000, 2000))

    records = mod.build_history(training_root, tmp_path / "evaluation")
    run_name, inferred = mod.select_current_run(records, None)
    assert run_name == "newer_run"
    assert inferred is True


def test_current_run_selection_with_no_records_returns_none(mod):
    run_name, inferred = mod.select_current_run([], None)
    assert run_name is None
    assert inferred is False


# --- history CSV -------------------------------------------------------------------


def test_history_csv_contains_expected_metrics(mod, tmp_path):
    training_root = tmp_path / "training"
    evaluation_root = tmp_path / "evaluation"
    _write_training_run(training_root, "run_a")
    _write_evaluation_run(evaluation_root, "run_a")
    records = mod.build_history(training_root, evaluation_root)

    csv_path = tmp_path / "history.csv"
    mod.write_history_csv(records, csv_path)
    assert csv_path.is_file()

    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    row = rows[0]
    for expected_field in ("run_name", "median_batch_latency_ms", "median_step_latency_ms",
                           "median_total_step_latency_ms", "mae_linear_velocity", "mae_angular_velocity",
                           "turn_direction_agreement", "stop_accuracy", "failure_wrong_turn_direction",
                           "failure_overshoot", "failure_fail_to_stop", "finite_action_rate"):
        assert expected_field in row
    assert row["run_name"] == "run_a"
    assert float(row["mae_linear_velocity"]) == 0.1


# --- plot/report file creation ------------------------------------------------------


def test_report_and_individual_plot_files_are_created(mod, tmp_path):
    training_root = tmp_path / "training"
    evaluation_root = tmp_path / "evaluation"
    _write_training_run(training_root, "run_a")
    _write_evaluation_run(evaluation_root, "run_a")
    records = mod.build_history(training_root, evaluation_root)

    output_dir = tmp_path / "analysis"
    report_path = mod.build_report_html(records, "run_a", output_dir)

    assert report_path.is_file()
    assert report_path.name == "vla_history.html"
    for name, _ in mod.PLOT_BUILDERS:
        assert (output_dir / f"vla_history_{name}.html").is_file()
    assert "run_a" in report_path.read_text(encoding="utf-8")


def test_training_loss_plot_tolerates_old_three_column_csv_format(mod, tmp_path):
    training_root = tmp_path / "training"
    _write_training_run(training_root, "old_format_run", with_new_timing_fields=False)
    records = mod.build_history(training_root, tmp_path / "evaluation")
    fig = mod.plot_training_loss(records, current_run=None)
    assert len(fig.data) == 1  # the one training run's loss curve, despite the old header


def test_training_loss_plot_highlights_current_run_distinctly(mod, tmp_path):
    training_root = tmp_path / "training"
    _write_training_run(training_root, "run_a")
    _write_training_run(training_root, "run_b")
    records = mod.build_history(training_root, tmp_path / "evaluation")

    fig = mod.plot_training_loss(records, current_run="run_a")
    widths = {trace.name: trace.line.width for trace in fig.data}
    assert widths["run_a"] > widths["run_b"]


# --- real repo artifacts, only if present (Requirement 11) --------------------------


def test_real_repo_outputs_discover_cleanly_if_present(mod):
    """Must never depend on these existing -- skips cleanly if this dev
    environment has no outputs/vla/{training,evaluation} runs yet."""
    if not mod.DEFAULT_TRAINING_ROOT.is_dir() and not mod.DEFAULT_EVALUATION_ROOT.is_dir():
        pytest.skip("no outputs/vla/{training,evaluation} present in this environment")
    records = mod.build_history(mod.DEFAULT_TRAINING_ROOT, mod.DEFAULT_EVALUATION_ROOT)
    assert isinstance(records, list)  # discovery completes without raising either way
