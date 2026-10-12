"""Unit tests for src/vla/benchmark.py. None of these need a GPU, a
checkpoint, or nvidia-smi -- every hardware call is either pure parsing or
driven through an injected fake. The real-GPU benchmark run itself is
tested separately in test_benchmark_integration.py, marked vla_integration."""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from vla.benchmark import (
    GPU_SAMPLE_FIELDS,
    SYSTEM_SAMPLE_FIELDS,
    HardwareMonitor,
    build_mode_summary,
    classify_spikes,
    default_spike_threshold_ms,
    ensure_output_dir,
    format_terminal_report,
    latency_stats,
    mean_peak,
    parse_nvidia_smi_values,
    percentile,
    query_nvidia_smi,
    samples_for_phase,
    samples_for_phases,
    summarize_cpu_phase,
    summarize_gpu_phase,
    validate_counts,
    write_csv_rows,
)

# --- percentile / latency statistics ----------------------------------------


def test_percentile_of_empty_list_is_zero():
    assert percentile([], 95) == 0.0


def test_percentile_median_of_odd_length():
    assert percentile([1.0, 2.0, 3.0], 50) == pytest.approx(2.0)


def test_percentile_p99_is_close_to_max_for_small_samples():
    values = list(range(1, 101))  # 1..100
    assert percentile([float(v) for v in values], 99) == pytest.approx(99.0, abs=1.0)


def test_latency_stats_empty_returns_all_none():
    stats = latency_stats([])
    assert all(v is None for v in stats.values())


def test_latency_stats_basic():
    stats = latency_stats([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats["mean"] == pytest.approx(3.0)
    assert stats["median"] == pytest.approx(3.0)
    assert stats["min"] == 1.0
    assert stats["max"] == 5.0
    assert stats["stdev"] > 0


def test_latency_stats_single_value_has_zero_stdev():
    stats = latency_stats([5.0])
    assert stats["stdev"] == 0.0
    assert stats["mean"] == 5.0


# --- spike classification ----------------------------------------------------


def test_classify_spikes_empty_list():
    result = classify_spikes([])
    assert result.probable_chunk_generation_events == 0
    assert result.threshold_method == "no_data"


def test_classify_spikes_with_explicit_threshold():
    latencies = [2.0, 2.1, 2.0, 50.0, 2.2, 55.0]
    result = classify_spikes(latencies, threshold_ms=10.0)
    assert result.threshold_ms == 10.0
    assert result.threshold_method == "explicit_cli_threshold"
    assert result.probable_chunk_generation_events == 2
    assert result.spike_iteration_indices == [3, 5]
    assert result.mean_spike_latency_ms == pytest.approx(52.5)
    assert result.mean_non_spike_latency_ms == pytest.approx((2.0 + 2.1 + 2.0 + 2.2) / 4)


def test_classify_spikes_heuristic_detects_real_outliers():
    # 20 cheap queued calls with real jitter clustered near 2.5ms, 2 expensive
    # chunk-generation calls near 60ms -- the distribution shape the task described.
    jittered = [2.5, 2.3, 2.7, 2.4, 2.6, 2.5, 2.2, 2.8, 2.5, 2.4,
                2.6, 2.5, 2.3, 2.7, 2.5, 2.4, 2.6, 2.5, 2.3, 2.7]
    latencies = jittered + [60.0, 58.0]
    result = classify_spikes(latencies, threshold_ms=None)
    assert result.threshold_method.startswith("median + 10*MAD")
    assert result.probable_chunk_generation_events == 2
    assert result.estimated_calls_between_spikes == pytest.approx(22 / 2)


def test_classify_spikes_heuristic_falls_back_when_mad_is_zero():
    # every call identical -- MAD is 0, so the heuristic must not flag normal jitter.
    latencies = [3.0] * 10
    result = classify_spikes(latencies, threshold_ms=None)
    assert result.threshold_method.startswith("median*5 fallback")
    assert result.probable_chunk_generation_events == 0


def test_classify_spikes_never_claims_confirmed_chunk_generation():
    # the field name itself is the contract this test pins down.
    result = classify_spikes([1.0, 100.0], threshold_ms=10.0)
    assert hasattr(result, "probable_chunk_generation_events")
    assert not hasattr(result, "confirmed_chunk_generation_events")


def test_default_spike_threshold_ms_empty():
    threshold, method = default_spike_threshold_ms([])
    assert threshold == 0.0
    assert method == "no_data"


# --- nvidia-smi parsing (no subprocess calls) --------------------------------


def test_parse_nvidia_smi_values_none_input_returns_all_none():
    result = parse_nvidia_smi_values(None, has_optional_fields=True)
    assert result["gpu_util_percent"] is None
    assert result["gpu_clock_graphics_mhz"] is None


def test_parse_nvidia_smi_values_required_fields_only():
    values = ["19", "3675", "24564", "50", "129.02"]
    result = parse_nvidia_smi_values(values, has_optional_fields=False)
    assert result["gpu_util_percent"] == 19.0
    assert result["gpu_memory_used_mb"] == 3675.0
    assert result["gpu_power_w"] == 129.02
    assert result["gpu_clock_graphics_mhz"] is None  # not requested -- never fabricated


def test_parse_nvidia_smi_values_with_optional_clock_fields():
    values = ["19", "3675", "24564", "50", "129.02", "1800", "9500"]
    result = parse_nvidia_smi_values(values, has_optional_fields=True)
    assert result["gpu_clock_graphics_mhz"] == 1800.0
    assert result["gpu_clock_memory_mhz"] == 9500.0


def test_parse_nvidia_smi_values_malformed_field_is_none_not_a_crash():
    values = ["N/A", "3675", "24564", "50", "129.02"]
    result = parse_nvidia_smi_values(values, has_optional_fields=False)
    assert result["gpu_util_percent"] is None
    assert result["gpu_memory_used_mb"] == 3675.0


def test_query_nvidia_smi_retries_without_optional_fields_when_unsupported():
    calls = []

    def fake_runner(command, **kwargs):
        calls.append(command)
        query = command[1]
        if "clocks.current" in query:
            raise RuntimeError("unsupported field on this driver")

        class _Result:
            stdout = "19, 3675, 24564, 50, 129.02\n"

        return _Result()

    result = query_nvidia_smi(include_optional=True, runner=fake_runner)
    assert len(calls) == 2  # first attempt (with optional fields) failed, retried without
    assert result["gpu_util_percent"] == 19.0
    assert result["gpu_clock_graphics_mhz"] is None


def test_query_nvidia_smi_handles_nvidia_smi_entirely_unavailable():
    def fake_runner(command, **kwargs):
        raise FileNotFoundError("nvidia-smi not found")

    result = query_nvidia_smi(include_optional=False, runner=fake_runner)
    assert result["gpu_util_percent"] is None


# --- hardware monitor (fake runner/process, no real sampling loop needed) ---


class _FakeProcess:
    def __init__(self):
        self._cpu_calls = 0

    def cpu_percent(self, interval=None):
        self._cpu_calls += 1
        return 12.5

    def memory_info(self):
        class _Mem:
            rss = 500 * 1024 * 1024

        return _Mem()


def _fake_nvidia_smi_runner(command, **kwargs):
    class _Result:
        stdout = "20, 3700, 24564, 51, 130.0\n"

    return _Result()


def test_hardware_monitor_rejects_non_positive_interval():
    with pytest.raises(ValueError):
        HardwareMonitor(_FakeProcess(), interval_ms=0)


def test_hardware_monitor_sample_once_records_phase_and_values():
    monitor = HardwareMonitor(_FakeProcess(), interval_ms=500, nvidia_smi_runner=_fake_nvidia_smi_runner)
    monitor.set_phase("select_action")
    monitor.sample_once()
    assert len(monitor.gpu_samples) == 1
    assert len(monitor.system_samples) == 1
    assert monitor.gpu_samples[0]["benchmark_phase"] == "select_action"
    assert monitor.gpu_samples[0]["gpu_util_percent"] == 20.0
    assert monitor.system_samples[0]["process_cpu_percent"] == 12.5
    assert monitor.system_samples[0]["process_rss_mb"] == pytest.approx(500.0)


def test_hardware_monitor_background_thread_produces_samples_and_stops_cleanly():
    monitor = HardwareMonitor(_FakeProcess(), interval_ms=50, nvidia_smi_runner=_fake_nvidia_smi_runner)
    monitor.start()
    time.sleep(0.3)
    monitor.set_phase("predict_action_chunk")
    time.sleep(0.2)
    monitor.stop()
    assert len(monitor.gpu_samples) >= 2
    assert any(s["benchmark_phase"] == "predict_action_chunk" for s in monitor.gpu_samples)


def test_hardware_monitor_double_start_raises():
    monitor = HardwareMonitor(_FakeProcess(), interval_ms=500, nvidia_smi_runner=_fake_nvidia_smi_runner)
    monitor.start()
    try:
        with pytest.raises(RuntimeError):
            monitor.start()
    finally:
        monitor.stop()


# --- phase summaries ----------------------------------------------------------


def test_samples_for_phase_and_phases():
    samples = [{"benchmark_phase": "a", "v": 1}, {"benchmark_phase": "b", "v": 2}, {"benchmark_phase": "a", "v": 3}]
    assert len(samples_for_phase(samples, "a")) == 2
    assert len(samples_for_phases(samples, ("a", "b"))) == 3
    assert len(samples_for_phases(samples, ("b",))) == 1


def test_mean_peak_ignores_none_values():
    rows = [{"x": 1.0}, {"x": None}, {"x": 3.0}]
    result = mean_peak(rows, "x")
    assert result["mean"] == pytest.approx(2.0)
    assert result["peak"] == 3.0


def test_mean_peak_all_none_returns_none():
    rows = [{"x": None}, {"x": None}]
    result = mean_peak(rows, "x")
    assert result["mean"] is None
    assert result["peak"] is None


def test_summarize_gpu_phase_filters_by_phase():
    gpu_samples = [
        {"benchmark_phase": "select_action", "gpu_util_percent": 10.0, "gpu_power_w": 90.0, "gpu_temperature_c": 50.0, "gpu_memory_used_mb": 3000.0},
        {"benchmark_phase": "select_action", "gpu_util_percent": 20.0, "gpu_power_w": 95.0, "gpu_temperature_c": 51.0, "gpu_memory_used_mb": 3100.0},
        {"benchmark_phase": "predict_action_chunk", "gpu_util_percent": 90.0, "gpu_power_w": 130.0, "gpu_temperature_c": 53.0, "gpu_memory_used_mb": 3600.0},
    ]
    sa = summarize_gpu_phase(gpu_samples, "select_action")
    assert sa["util_percent"]["mean"] == pytest.approx(15.0)
    assert sa["util_percent"]["peak"] == 20.0
    assert sa["sample_count"] == 2

    pac = summarize_gpu_phase(gpu_samples, "predict_action_chunk")
    assert pac["util_percent"]["peak"] == 90.0


def test_summarize_cpu_phase_filters_by_phase():
    system_samples = [
        {"benchmark_phase": "baseline", "process_cpu_percent": 1.0, "total_cpu_percent": 5.0, "process_rss_mb": 500.0},
        {"benchmark_phase": "select_action", "process_cpu_percent": 10.0, "total_cpu_percent": 20.0, "process_rss_mb": 600.0},
    ]
    result = summarize_cpu_phase(system_samples, "select_action")
    assert result["process_cpu_percent"]["mean"] == 10.0
    assert result["sample_count"] == 1


# --- CSV writing --------------------------------------------------------------


def test_write_csv_rows_writes_header_and_rows(tmp_path):
    rows = [{"iteration": 0, "latency_ms": 1.5}, {"iteration": 1, "latency_ms": 2.5}]
    path = tmp_path / "nested" / "out.csv"
    write_csv_rows(rows, path, ("iteration", "latency_ms"))
    text = path.read_text(encoding="utf-8")
    assert "iteration,latency_ms" in text
    assert "0,1.5" in text
    assert "1,2.5" in text


def test_write_csv_rows_writes_header_only_file_when_empty(tmp_path):
    path = tmp_path / "empty.csv"
    write_csv_rows([], path, GPU_SAMPLE_FIELDS)
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert lines[0] == ",".join(GPU_SAMPLE_FIELDS)


def test_write_csv_rows_matches_declared_system_sample_fields(tmp_path):
    row = {f: 1.0 for f in SYSTEM_SAMPLE_FIELDS}
    row["benchmark_phase"] = "select_action"
    write_csv_rows([row], tmp_path / "s.csv", SYSTEM_SAMPLE_FIELDS)
    header = (tmp_path / "s.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == ",".join(SYSTEM_SAMPLE_FIELDS)


# --- output directory creation ------------------------------------------------


def test_ensure_output_dir_creates_nested_directories(tmp_path):
    target = tmp_path / "a" / "b" / "c"
    result = ensure_output_dir(target)
    assert result == target
    assert target.is_dir()


def test_ensure_output_dir_is_idempotent(tmp_path):
    target = tmp_path / "a"
    ensure_output_dir(target)
    ensure_output_dir(target)  # must not raise on an existing directory
    assert target.is_dir()


# --- invalid iteration counts -------------------------------------------------


def test_validate_counts_rejects_zero_iterations():
    with pytest.raises(ValueError):
        validate_counts(0, 10)


def test_validate_counts_rejects_negative_iterations():
    with pytest.raises(ValueError):
        validate_counts(-5, 10)


def test_validate_counts_rejects_negative_warmup():
    with pytest.raises(ValueError):
        validate_counts(100, -1)


def test_validate_counts_accepts_zero_warmup():
    validate_counts(1, 0)  # must not raise


# --- summary generation -------------------------------------------------------


def test_build_mode_summary_basic():
    latencies = [2.0, 2.1, 2.2]
    spikes = classify_spikes(latencies, threshold_ms=100.0)
    summary = build_mode_summary(latencies, spikes, [(1, 6)] * 3, [True, True, False])
    assert summary["output_shape"] == [1, 6]
    assert summary["finite_output_rate"] == pytest.approx(2 / 3)
    assert summary["num_calls"] == 3
    assert "spike_classification" in summary


def test_build_mode_summary_without_spike_classification():
    summary = build_mode_summary([1.0, 2.0], None, [(1, 50, 6)] * 2, [True, True])
    assert "spike_classification" not in summary
    assert summary["output_shape"] == [1, 50, 6]


def test_format_terminal_report_includes_both_sections():
    summary = {
        "select_action": build_mode_summary([2.0, 3.0, 60.0], classify_spikes([2.0, 3.0, 60.0], 10.0), [(1, 6)] * 3, [True] * 3),
        "predict_action_chunk": build_mode_summary([50.0, 55.0], None, [(1, 50, 6)] * 2, [True, True]),
        "memory": {"process_ram_after_load_mb": 1800.0, "peak_process_ram_mb": 2600.0, "vram_after_load_mb": 3400.0,
                   "peak_vram_mb": 3700.0, "torch_peak_allocated_mb": 1200.0},
        "compute": {
            "select_action_gpu": {"mean": 5.0, "peak": 20.0}, "predict_action_chunk_gpu": {"mean": 80.0, "peak": 96.0},
            "process_cpu": {"mean": 15.0, "peak": 90.0}, "gpu_power_w": {"mean": 100.0, "peak": 132.0},
            "gpu_temperature_c": {"mean": 50.0, "peak": 53.0},
        },
    }
    report = format_terminal_report(summary)
    assert "SELECT_ACTION" in report
    assert "FULL ACTION-CHUNK INFERENCE" in report
    assert "Probable chunk events:" in report
    assert "Torch peak allocated:" in report
    assert "GPU temperature mean/peak:" in report


def test_format_terminal_report_handles_missing_sections_gracefully():
    report = format_terminal_report({})
    assert "SmolVLA BENCHMARK" in report
    assert "SELECT_ACTION" not in report
