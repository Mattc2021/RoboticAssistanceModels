import csv
import math

import matplotlib.pyplot as plt
import pytest

from analysis.common import (
    DataQualityIssue,
    descriptive_stats,
    pearson_correlation,
    save_fig,
    temporal_stats,
    write_csv_table,
    write_data_quality_csv,
    write_json,
)


# --- descriptive_stats ---------------------------------------------------------


def test_descriptive_stats_empty_dataset_returns_none_not_fabricated():
    stats = descriptive_stats([])
    assert stats["count"] == 0
    assert stats["mean"] is None
    assert stats["p95"] is None


def test_descriptive_stats_real_values():
    stats = descriptive_stats([1, 2, 3, 4, 5])
    assert stats["count"] == 5
    assert stats["mean"] == 3
    assert stats["median"] == 3
    assert stats["min"] == 1
    assert stats["max"] == 5


def test_descriptive_stats_single_value():
    stats = descriptive_stats([7.0])
    assert stats["count"] == 1
    assert stats["mean"] == 7.0
    assert stats["std"] == 0.0


# --- temporal_stats (timestamp statistics) --------------------------------------


def test_temporal_stats_regular_cadence():
    stats = temporal_stats([0.0, 0.1, 0.2, 0.3])
    assert stats["mean_hz"] == pytest.approx(10.0)
    assert stats["median_dt_s"] == pytest.approx(0.1)
    assert stats["max_dt_s"] == pytest.approx(0.1)


def test_temporal_stats_empty_dataset():
    stats = temporal_stats([])
    assert stats["num_samples"] == 0
    assert stats["mean_hz"] is None


def test_temporal_stats_single_timestamp_insufficient_for_rate():
    stats = temporal_stats([5.0])
    assert stats["num_samples"] == 1
    assert stats["mean_hz"] is None


def test_temporal_stats_gap_threshold_counts_large_gaps():
    stats = temporal_stats([0.0, 1.0, 1.1, 5.0], gap_threshold_s=2.0)
    assert stats["num_gaps_above_threshold"] == 1


def test_temporal_stats_unsorted_input_is_sorted_first():
    stats = temporal_stats([0.3, 0.0, 0.1, 0.2])
    assert stats["max_dt_s"] == pytest.approx(0.1)


# --- pearson_correlation --------------------------------------------------------


def test_pearson_correlation_perfect_positive():
    r = pearson_correlation([1, 2, 3, 4], [2, 4, 6, 8])
    assert r == pytest.approx(1.0)


def test_pearson_correlation_constant_input_returns_none():
    assert pearson_correlation([1, 1, 1], [1, 2, 3]) is None


def test_pearson_correlation_mismatched_lengths_returns_none():
    assert pearson_correlation([1, 2, 3], [1, 2]) is None


# --- table/JSON writers (summary table generation) ------------------------------


def test_write_csv_table_empty_dataset_writes_header_only(tmp_path):
    path = tmp_path / "t.csv"
    write_csv_table([], path, fieldnames=["a", "b"])
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert rows == []
    assert path.read_text(encoding="utf-8").strip() == "a,b"


def test_write_csv_table_real_rows(tmp_path):
    path = tmp_path / "t.csv"
    write_csv_table([{"a": 1, "b": 2}, {"a": 3, "b": 4}], path)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert len(rows) == 2
    assert rows[0]["a"] == "1"


def test_write_data_quality_csv(tmp_path):
    issues = [DataQualityIssue("ds", "check_x", 3, "ERROR", "detail")]
    path = tmp_path / "dq.csv"
    write_data_quality_csv(issues, path)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert rows[0]["dataset"] == "ds"
    assert rows[0]["severity"] == "ERROR"
    assert rows[0]["count"] == "3"


def test_write_json(tmp_path):
    path = tmp_path / "s.json"
    write_json({"a": 1, "nested": {"b": 2}}, path)
    import json
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1, "nested": {"b": 2}}


# --- plot generation from a tiny fixture ----------------------------------------


def test_save_fig_writes_a_real_png(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [1, 4, 9])
    path = tmp_path / "plot.png"
    save_fig(fig, path)
    assert path.is_file()
    assert path.stat().st_size > 0
    # A real PNG file signature, not an empty/corrupt stub.
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
