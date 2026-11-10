"""Unit tests for src/vla/benchmark.py. None of these need a GPU, a
checkpoint, or nvidia-smi -- every hardware call is either pure parsing or
driven through an injected fake. The real-GPU benchmark run itself is
tested separately in test_benchmark_integration.py, marked vla_integration."""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from vla.benchmark import (
    BENCHMARK_PHASES,
    GPU_SAMPLE_FIELDS,
    JETSON_SAMPLE_FIELDS,
    SYSTEM_SAMPLE_FIELDS,
    HardwareMonitor,
    TegrastatsMonitor,
    TegrastatsNotFoundError,
    build_mode_summary,
    classify_spikes,
    compare_benchmark_summaries,
    cudnn_version_string,
    default_spike_threshold_ms,
    ensure_output_dir,
    extract_comparable_metrics,
    format_jetson_terminal_report,
    format_terminal_report,
    jetpack_l4t_version,
    jetson_clocks_status,
    latency_stats,
    mean_peak,
    parse_nvidia_smi_values,
    parse_tegrastats_line,
    percentile,
    query_nvidia_smi,
    read_nvpmodel_mode,
    require_tegrastats_binary,
    run_timed_calls,
    time_single_call,
    samples_for_phase,
    samples_for_phases,
    summarize_cpu_phase,
    summarize_gpu_phase,
    summarize_jetson_cpu_phase,
    summarize_jetson_gpu_phase,
    summarize_jetson_power_phase,
    summarize_jetson_ram_phase,
    summarize_jetson_temperature_phase,
    validate_checkpoint_sample_compatibility,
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


def test_benchmark_phases_separate_baseline_from_model_loading():
    # Task 16: a multi-second model load must never be silently counted as
    # baseline idle time -- "model_loading" has to be its own, distinct phase.
    assert "baseline" in BENCHMARK_PHASES
    assert "model_loading" in BENCHMARK_PHASES
    assert "model_loaded" in BENCHMARK_PHASES
    assert BENCHMARK_PHASES.index("baseline") < BENCHMARK_PHASES.index("model_loading") < BENCHMARK_PHASES.index("model_loaded")


def test_hardware_monitor_keeps_baseline_and_model_loading_samples_separate():
    monitor = HardwareMonitor(_FakeProcess(), interval_ms=500, nvidia_smi_runner=_fake_nvidia_smi_runner)
    monitor.set_phase("baseline")
    monitor.sample_once()
    monitor.set_phase("model_loading")
    monitor.sample_once()
    monitor.set_phase("model_loaded")
    monitor.sample_once()
    phases = [s["benchmark_phase"] for s in monitor.gpu_samples]
    assert phases == ["baseline", "model_loading", "model_loaded"]
    assert summarize_gpu_phase(monitor.gpu_samples, "baseline")["sample_count"] == 1
    assert summarize_gpu_phase(monitor.gpu_samples, "model_loading")["sample_count"] == 1


def test_hardware_monitor_sample_gpu_false_skips_nvidia_smi_entirely():
    calls = []

    def tracking_runner(command, **kwargs):
        calls.append(command)
        raise AssertionError("nvidia-smi must not be called when sample_gpu=False")

    monitor = HardwareMonitor(_FakeProcess(), interval_ms=500, nvidia_smi_runner=tracking_runner, sample_gpu=False)
    monitor.sample_once()
    assert calls == []
    assert monitor.gpu_samples == []
    assert len(monitor.system_samples) == 1  # psutil sampling still happens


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


# =============================================================================
# Jetson / tegrastats -- none of this needs a real Jetson or tegrastats binary
# =============================================================================

REALISTIC_TEGRASTATS_LINE = (
    "10-12-2026 02:22:00 RAM 3200/7620MB (lfb 12x4MB) SWAP 120/3810MB (cached 10MB) "
    "CPU [15%@1600,10%@1600,5%@1600,8%@1600,0%@1600,off] EMC_FREQ 20% GR3D_FREQ 45% "
    "APE 174 cpu@45.5C soc0@44C soc1@44.5C soc2@44C tj@45.5C "
    "VDD_IN 4532mW/4321mW VDD_CPU_GPU_CV 1200mW/1150mW VDD_SOC 1000mW/980mW"
)


def test_parse_tegrastats_line_realistic_full_line():
    sample = parse_tegrastats_line(REALISTIC_TEGRASTATS_LINE)
    assert sample.ram_used_mb == 3200.0
    assert sample.ram_total_mb == 7620.0
    assert sample.ram_percent == pytest.approx(3200 / 7620 * 100)
    assert sample.swap_used_mb == 120.0
    assert sample.swap_total_mb == 3810.0
    assert sample.gpu_util_percent == 45.0
    assert sample.emc_util_percent == 20.0
    assert sample.cpu_core_util_percent == (15.0, 10.0, 5.0, 8.0, 0.0)  # "off" core contributes nothing
    assert sample.cpu_mean_util_percent == pytest.approx(7.6)
    assert sample.cpu_peak_core_util_percent == 15.0
    assert sample.cpu_temp_c == 45.5
    assert sample.soc_temp_c == 44.0
    assert sample.gpu_temp_c is None  # this line has no "gpu@...C" field -- never fabricated
    assert sample.other_temps_c == {"soc1": 44.5, "soc2": 44.0, "tj": 45.5}
    assert sample.power_vdd_in_mw == 4532.0
    assert sample.power_vdd_in_average_mw == 4321.0
    assert sample.other_power_mw == {"VDD_CPU_GPU_CV": (1200.0, 1150.0), "VDD_SOC": (1000.0, 980.0)}


def test_parse_tegrastats_line_with_explicit_gpu_temp_field():
    line = "RAM 100/200MB CPU [10%@1000] GR3D_FREQ 5% cpu@40C gpu@42C soc@39C VDD_IN 1000mW/900mW"
    sample = parse_tegrastats_line(line)
    assert sample.gpu_temp_c == 42.0
    assert sample.cpu_temp_c == 40.0
    assert sample.soc_temp_c == 39.0


def test_parse_tegrastats_line_missing_optional_fields_are_none_not_zero():
    # No SWAP, no EMC_FREQ, no power fields at all -- an older/minimal JetPack line.
    line = "RAM 500/4096MB CPU [20%@1000,30%@1000] GR3D_FREQ 10% cpu@35C"
    sample = parse_tegrastats_line(line)
    assert sample.swap_used_mb is None
    assert sample.swap_total_mb is None
    assert sample.emc_util_percent is None
    assert sample.power_vdd_in_mw is None
    assert sample.power_vdd_in_average_mw is None
    assert sample.other_power_mw == {}
    assert sample.ram_used_mb == 500.0  # the fields that ARE present still parse correctly


def test_parse_tegrastats_line_empty_string_does_not_crash():
    sample = parse_tegrastats_line("")
    assert sample.ram_used_mb is None
    assert sample.cpu_core_util_percent == ()
    assert sample.raw_line == ""


def test_parse_tegrastats_line_none_does_not_crash():
    sample = parse_tegrastats_line(None)
    assert sample.ram_used_mb is None


def test_parse_tegrastats_line_malformed_garbage_does_not_crash():
    sample = parse_tegrastats_line("this is not a tegrastats line at all !! @@ ##")
    assert sample.ram_used_mb is None
    assert sample.gpu_util_percent is None
    assert sample.power_vdd_in_mw is None


def test_parse_tegrastats_line_cpu_array_all_cores_off():
    line = "RAM 100/200MB CPU [off,off,off,off] GR3D_FREQ 0%"
    sample = parse_tegrastats_line(line)
    assert sample.cpu_core_util_percent == ()
    assert sample.cpu_mean_util_percent is None
    assert sample.cpu_peak_core_util_percent is None


def test_parse_tegrastats_line_ram_percent_computed_correctly():
    sample = parse_tegrastats_line("RAM 1000/4000MB CPU [5%@1000]")
    assert sample.ram_percent == pytest.approx(25.0)


# --- tegrastats binary discovery ---------------------------------------------


def test_require_tegrastats_binary_explicit_path_missing_raises():
    with pytest.raises(TegrastatsNotFoundError):
        require_tegrastats_binary("/definitely/not/a/real/path/tegrastats")


def test_require_tegrastats_binary_explicit_path_present(tmp_path):
    fake = tmp_path / "tegrastats"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    assert require_tegrastats_binary(str(fake)) == str(fake)


def test_require_tegrastats_binary_raises_clear_message_when_not_discoverable(monkeypatch):
    import vla.benchmark as benchmark_module

    monkeypatch.setattr(benchmark_module, "find_tegrastats_binary", lambda: None)
    with pytest.raises(TegrastatsNotFoundError, match="tegrastats"):
        require_tegrastats_binary(None)


# --- TegrastatsMonitor (fake process launcher, no real subprocess) ----------


class _FakeStdout:
    """Mimics Popen(...).stdout: iterating yields each line, then stops --
    like a process that exited after printing its samples."""

    def __init__(self, lines):
        self._lines = list(lines)

    def __iter__(self):
        return iter(self._lines)


class _FakeTegraProcess:
    def __init__(self, lines):
        self.stdout = _FakeStdout(lines)
        self.terminated = False
        self.killed = False

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.killed = True


def test_tegrastats_monitor_rejects_non_positive_interval():
    with pytest.raises(ValueError):
        TegrastatsMonitor("tegrastats", interval_ms=0)


def test_tegrastats_monitor_handle_line_records_phase_and_parses():
    monitor = TegrastatsMonitor("tegrastats", interval_ms=500)
    monitor.set_phase("predict_action_chunk")
    monitor.handle_line(REALISTIC_TEGRASTATS_LINE)
    assert len(monitor.samples) == 1
    assert monitor.samples[0]["benchmark_phase"] == "predict_action_chunk"
    assert monitor.samples[0]["gpu_util_percent"] == 45.0


def test_tegrastats_monitor_handle_line_ignores_blank_lines():
    monitor = TegrastatsMonitor("tegrastats", interval_ms=500)
    monitor.handle_line("")
    monitor.handle_line("   \n")
    assert monitor.samples == []


def test_tegrastats_monitor_start_reads_fake_process_output_and_stops_cleanly():
    lines = [REALISTIC_TEGRASTATS_LINE + "\n", REALISTIC_TEGRASTATS_LINE + "\n"]
    fake_process = _FakeTegraProcess(lines)

    def fake_launcher(command, **kwargs):
        assert command[0] == "tegrastats"
        assert "--interval" in command
        return fake_process

    monitor = TegrastatsMonitor("tegrastats", interval_ms=100, process_launcher=fake_launcher)
    monitor.start()
    time.sleep(0.2)
    monitor.stop()
    assert len(monitor.samples) == 2
    assert fake_process.terminated is True


def test_tegrastats_monitor_double_start_raises():
    fake_process = _FakeTegraProcess([])

    def fake_launcher(command, **kwargs):
        return fake_process

    monitor = TegrastatsMonitor("tegrastats", interval_ms=500, process_launcher=fake_launcher)
    monitor.start()
    try:
        with pytest.raises(RuntimeError):
            monitor.start()
    finally:
        monitor.stop()


def test_tegrastats_monitor_stop_cleans_up_even_if_wait_raises():
    class _StubbornProcess(_FakeTegraProcess):
        def wait(self, timeout=None):
            raise Exception("process would not exit")

    fake_process = _StubbornProcess([])

    def fake_launcher(command, **kwargs):
        return fake_process

    monitor = TegrastatsMonitor("tegrastats", interval_ms=500, process_launcher=fake_launcher)
    monitor.start()
    monitor.stop()  # must not raise -- falls back to kill()
    assert fake_process.killed is True


# --- nvpmodel / jetson_clocks / platform metadata (fake runners) -----------


def test_read_nvpmodel_mode_parses_stdout():
    def fake_runner(command, **kwargs):
        class _R:
            stdout = "NV Power Mode: 15W\n"

        return _R()

    assert read_nvpmodel_mode(runner=fake_runner) == "NV Power Mode: 15W"


def test_read_nvpmodel_mode_returns_none_when_unavailable():
    def fake_runner(command, **kwargs):
        raise FileNotFoundError("nvpmodel not found")

    assert read_nvpmodel_mode(runner=fake_runner) is None


def test_jetson_clocks_status_returns_none_when_unavailable():
    def fake_runner(command, **kwargs):
        raise FileNotFoundError("jetson_clocks not found")

    assert jetson_clocks_status(runner=fake_runner) is None


def test_jetson_clocks_status_parses_stdout():
    def fake_runner(command, **kwargs):
        class _R:
            stdout = "jetson_clocks is not active\n"

        return _R()

    assert jetson_clocks_status(runner=fake_runner) == "jetson_clocks is not active"


def test_jetpack_l4t_version_returns_none_when_file_absent(tmp_path):
    assert jetpack_l4t_version(release_file=tmp_path / "does_not_exist") is None


def test_jetpack_l4t_version_reads_real_file(tmp_path):
    release_file = tmp_path / "nv_tegra_release"
    release_file.write_text("# R36 (release), REVISION: 3.0\n", encoding="utf-8")
    assert "R36" in jetpack_l4t_version(release_file=release_file)


def test_cudnn_version_string_does_not_raise():
    # Either a real version string (if torch/cudnn are present) or None --
    # must never raise on a dev machine without Jetson's own cuDNN build.
    result = cudnn_version_string()
    assert result is None or isinstance(result, str)


# --- Jetson phase summaries ---------------------------------------------------

_JETSON_SAMPLE_ROWS = [
    {"benchmark_phase": "select_action", "gpu_util_percent": 20.0, "emc_util_percent": 10.0,
     "cpu_mean_util_percent": 15.0, "cpu_peak_core_util_percent": 30.0,
     "cpu_temp_c": 45.0, "gpu_temp_c": 44.0, "soc_temp_c": 43.0,
     "power_vdd_in_mw": 4500.0, "power_vdd_in_average_mw": 4400.0,
     "ram_used_mb": 3000.0, "ram_percent": 40.0, "swap_used_mb": 100.0},
    {"benchmark_phase": "select_action", "gpu_util_percent": 40.0, "emc_util_percent": 20.0,
     "cpu_mean_util_percent": 25.0, "cpu_peak_core_util_percent": 50.0,
     "cpu_temp_c": 47.0, "gpu_temp_c": 46.0, "soc_temp_c": 45.0,
     "power_vdd_in_mw": 5000.0, "power_vdd_in_average_mw": 4800.0,
     "ram_used_mb": 3200.0, "ram_percent": 42.0, "swap_used_mb": 120.0},
]
_SYSTEM_SAMPLE_ROWS = [
    {"benchmark_phase": "select_action", "process_cpu_percent": 90.0, "total_cpu_percent": 20.0},
]


def test_summarize_jetson_gpu_phase():
    result = summarize_jetson_gpu_phase(_JETSON_SAMPLE_ROWS, "select_action")
    assert result["util_percent"]["mean"] == pytest.approx(30.0)
    assert result["util_percent"]["peak"] == 40.0
    assert result["sample_count"] == 2


def test_summarize_jetson_power_phase():
    result = summarize_jetson_power_phase(_JETSON_SAMPLE_ROWS, "select_action")
    assert result["vdd_in_mw"]["mean"] == pytest.approx(4750.0)
    assert result["vdd_in_mw"]["peak"] == 5000.0


def test_summarize_jetson_temperature_phase():
    result = summarize_jetson_temperature_phase(_JETSON_SAMPLE_ROWS, "select_action")
    assert result["cpu_temp_c"]["mean"] == pytest.approx(46.0)
    assert result["gpu_temp_c"]["peak"] == 46.0
    assert result["soc_temp_c"]["mean"] == pytest.approx(44.0)


def test_summarize_jetson_ram_phase():
    result = summarize_jetson_ram_phase(_JETSON_SAMPLE_ROWS, "select_action")
    assert result["ram_used_mb"]["mean"] == pytest.approx(3100.0)
    assert result["swap_used_mb"]["peak"] == 120.0


def test_summarize_jetson_cpu_phase_combines_tegrastats_and_psutil():
    result = summarize_jetson_cpu_phase(_JETSON_SAMPLE_ROWS, _SYSTEM_SAMPLE_ROWS, "select_action")
    assert result["tegrastats_mean_util_percent"]["mean"] == pytest.approx(20.0)
    assert result["process_cpu_percent"]["mean"] == 90.0


def test_jetson_phase_summaries_empty_for_unseen_phase():
    result = summarize_jetson_gpu_phase(_JETSON_SAMPLE_ROWS, "predict_action_chunk")
    assert result["sample_count"] == 0
    assert result["util_percent"]["mean"] is None


# --- Jetson terminal report ----------------------------------------------------


def _jetson_summary_fixture() -> dict:
    return {
        "platform": {"gpu_name": "Orin", "jetpack_l4t_version": "R36", "nvpmodel_mode": "15W", "total_ram_mb": 7620.0},
        "select_action": build_mode_summary([2.5, 3.0, 60.0], classify_spikes([2.5, 3.0, 60.0], 10.0), [(1, 6)] * 3, [True] * 3),
        "predict_action_chunk": build_mode_summary([400.0, 420.0], None, [(1, 50, 6)] * 2, [True, True]),
        "memory": {"baseline_system_ram_mb": 2000.0, "system_ram_after_model_load_mb": 3000.0, "peak_system_ram_mb": 3500.0,
                   "process_rss_after_model_load_mb": 1800.0, "peak_process_rss_mb": 2600.0,
                   "cuda_predict_action_chunk_peak": {"cuda_peak_allocated_mb": 1200.0, "cuda_peak_reserved_mb": 1250.0}},
        "cpu": {"total_cpu_percent": {"mean": 20.0, "peak": 60.0}, "process_cpu_percent": {"mean": 90.0, "peak": 110.0}},
        "gpu": {"util_percent": {"mean": 30.0, "peak": 64.0}},
        "power": {"vdd_in_mw": {"mean": 4500.0, "peak": 5500.0}},
        "temperatures": {"cpu_temp_c": {"mean": 46.0, "peak": 50.0}, "gpu_temp_c": {"mean": 44.0, "peak": 48.0}},
    }


def test_format_jetson_terminal_report_includes_all_sections():
    report = format_jetson_terminal_report(_jetson_summary_fixture())
    assert "SmolVLA JETSON BENCHMARK" in report
    assert "PLATFORM" in report
    assert "SELECT_ACTION" in report
    assert "FULL ACTION-CHUNK INFERENCE" in report
    assert "MEMORY" in report
    assert "COMPUTE" in report
    assert "POWER" in report
    assert "TEMPERATURE" in report


def test_format_jetson_terminal_report_converts_power_mw_to_w_for_display():
    report = format_jetson_terminal_report(_jetson_summary_fixture())
    # 4500mW mean -> 4.50W, 5500mW peak -> 5.50W
    assert "4.50 / 5.50 W" in report


def test_format_jetson_terminal_report_handles_missing_sections_gracefully():
    report = format_jetson_terminal_report({})
    assert "SmolVLA JETSON BENCHMARK" in report
    assert "SELECT_ACTION" not in report


def test_format_jetson_terminal_report_includes_compile_status_when_compiled():
    summary = _jetson_summary_fixture()
    summary["inference"] = {
        "precision": "fp16", "compiled": True, "compile_mode": "reduce-overhead",
        "first_compiled_call_ms": 812.5,
    }
    report = format_jetson_terminal_report(summary)
    assert "torch.compile:" in report
    assert "enabled" in report
    assert "reduce-overhead" in report


def test_format_jetson_terminal_report_omits_compile_status_when_not_requested():
    report = format_jetson_terminal_report(_jetson_summary_fixture())
    assert "torch.compile:" not in report


def test_format_jetson_terminal_report_includes_compile_comparison_section():
    summary = _jetson_summary_fixture()
    summary["compile_comparison"] = {
        "num_comparisons": 3, "mean_abs_action_diff": 0.001, "max_abs_action_diff": 0.002,
        "mean_abs_linear_diff": 0.0005, "max_abs_linear_diff": 0.001,
        "mean_abs_angular_diff": 0.0005, "max_abs_angular_diff": 0.001,
        "finite_output_agreement_rate": 1.0, "linear_sign_agreement_rate": 1.0,
        "angular_sign_agreement_rate": 1.0, "stop_move_agreement_rate": 1.0,
    }
    report = format_jetson_terminal_report(summary)
    assert "FP16-EAGER-vs-FP16-COMPILED COMPARISON" in report


# --- cross-platform comparison (Task 20) -------------------------------------


def _windows_summary_fixture() -> dict:
    return {
        "select_action": build_mode_summary([2.5, 400.0], classify_spikes([2.5, 400.0], 10.0), [(1, 6)] * 2, [True, True]),
        "predict_action_chunk": build_mode_summary([398.0], None, [(1, 50, 6)], [True]),
        "memory": {"peak_process_ram_mb": 3248.0, "torch_peak_allocated_mb": 1220.0},
        "compute": {
            "process_cpu": {"mean": 98.6, "peak": 105.7}, "total_cpu": {"mean": 19.5, "peak": 57.7},
            "predict_action_chunk_gpu": {"mean": 33.2, "peak": 64.0},
            "gpu_power_w": {"mean": 157.8, "peak": 173.5}, "gpu_temperature_c": {"mean": 54.1, "peak": 58.0},
        },
    }


def test_extract_comparable_metrics_windows_shape():
    metrics = extract_comparable_metrics(_windows_summary_fixture())
    assert metrics["predict_action_chunk_median_ms"] == 398.0
    assert metrics["power_w_mean"] == pytest.approx(157.8)
    assert metrics["process_ram_peak_mb"] == 3248.0


def test_extract_comparable_metrics_jetson_shape_converts_mw_to_w():
    metrics = extract_comparable_metrics(_jetson_summary_fixture())
    assert metrics["power_w_mean"] == pytest.approx(4.5)  # 4500mW -> 4.5W
    assert metrics["process_ram_peak_mb"] == 2600.0
    assert metrics["torch_peak_allocated_mb"] == 1200.0


def test_extract_comparable_metrics_never_invents_vram_field():
    windows_metrics = extract_comparable_metrics(_windows_summary_fixture())
    jetson_metrics = extract_comparable_metrics(_jetson_summary_fixture())
    assert "vram" not in "".join(windows_metrics.keys()).lower()
    assert "vram" not in "".join(jetson_metrics.keys()).lower()


def test_compare_benchmark_summaries_produces_one_row_per_metric_with_both_labels():
    comparison = compare_benchmark_summaries({
        "rtx_3090ti": _windows_summary_fixture(),
        "orin_nano": _jetson_summary_fixture(),
    })
    assert "predict_action_chunk_median_ms" in comparison
    row = comparison["predict_action_chunk_median_ms"]
    assert set(row.keys()) == {"rtx_3090ti", "orin_nano"}
    assert row["rtx_3090ti"] == 398.0
    assert row["orin_nano"] == 410.0


# --- CSV field declarations match what the Jetson script actually writes ----


def test_jetson_sample_fields_cover_the_required_task6_columns():
    required = {
        "timestamp", "elapsed_s", "benchmark_phase", "ram_used_mb", "ram_total_mb", "ram_percent",
        "swap_used_mb", "swap_total_mb", "gpu_util_percent", "cpu_mean_util_percent",
        "cpu_peak_core_util_percent", "cpu_temp_c", "gpu_temp_c", "soc_temp_c",
        "power_vdd_in_mw", "power_vdd_in_average_mw", "emc_util_percent",
    }
    assert required.issubset(set(JETSON_SAMPLE_FIELDS))


# =============================================================================
# FP16 benchmark support: run_timed_calls precision wiring + checkpoint/sample
# compatibility check (required test 11, 12-ish: no CUDA/Jetson/checkpoint needed)
# =============================================================================


class _FakePolicyConfigForCompat:
    def __init__(self, input_features):
        self.input_features = input_features


class _FakeFeature:
    def __init__(self, shape):
        self.shape = shape


def test_validate_checkpoint_sample_compatibility_accepts_matching_state_width():
    config = _FakePolicyConfigForCompat({"observation.state": _FakeFeature((2,))})
    validate_checkpoint_sample_compatibility(config, {"observation.state": [0.1, -0.2]})


def test_validate_checkpoint_sample_compatibility_rejects_mismatched_state_width():
    # The real previously-hit bug: a 6-DOF SO100 arm sample against a 2-D rover checkpoint.
    config = _FakePolicyConfigForCompat({"observation.state": _FakeFeature((2,))})
    sample = {"observation.state": [0.0] * 6}
    with pytest.raises(ValueError) as excinfo:
        validate_checkpoint_sample_compatibility(config, sample)
    message = str(excinfo.value)
    assert "width 2" in message
    assert "width 6" in message
    assert "Refusing incompatible benchmark input" in message


def test_validate_checkpoint_sample_compatibility_rejects_missing_image_key():
    config = _FakePolicyConfigForCompat({
        "observation.state": _FakeFeature((2,)),
        "observation.images.front": _FakeFeature((3, 128, 128)),
    })
    sample = {"observation.state": [0.1, -0.2]}  # no "observation.images.front" at all
    with pytest.raises(ValueError, match="Refusing incompatible benchmark input"):
        validate_checkpoint_sample_compatibility(config, sample)


def test_validate_checkpoint_sample_compatibility_with_tensor_like_state():
    # A real torch tensor (or anything with .shape) must be read via .shape, not len().
    class _FakeTensor:
        def __init__(self, shape):
            self.shape = shape

    config = _FakePolicyConfigForCompat({"observation.state": _FakeFeature((2,))})
    with pytest.raises(ValueError, match="width 2"):
        validate_checkpoint_sample_compatibility(config, {"observation.state": _FakeTensor((6,))})


def test_run_timed_calls_default_precision_is_fp32_and_unchanged_behavior():
    import torch

    latencies, shapes, finite = run_timed_calls(
        lambda: torch.zeros((1, 2)), 3, torch.device("cpu"), "predict_action_chunk",
        monitor=_NullMonitor(),
    )
    assert len(latencies) == 3
    assert shapes == [(1, 2)] * 3
    assert finite == [True, True, True]


def test_run_timed_calls_fp16_on_cpu_raises_clearly():
    import torch

    with pytest.raises(ValueError, match="fp16 requires a CUDA device"):
        run_timed_calls(
            lambda: torch.zeros((1, 2)), 2, torch.device("cpu"), "predict_action_chunk",
            monitor=_NullMonitor(), precision="fp16",
        )


class _NullMonitor:
    def set_phase(self, phase: str) -> None:
        pass


# =============================================================================
# torch.compile support: time_single_call (used to isolate the first
# compiled call's latency from steady-state run_timed_calls measurements).
# =============================================================================


def test_time_single_call_returns_output_and_elapsed_ms_on_cpu():
    import torch

    output, elapsed_ms = time_single_call(lambda: torch.zeros((1, 2)), torch.device("cpu"))
    assert torch.equal(output, torch.zeros((1, 2)))
    assert isinstance(elapsed_ms, float)
    assert elapsed_ms >= 0.0


def test_time_single_call_propagates_exceptions_from_the_call():
    import torch

    def _boom():
        raise RuntimeError("compile failure")

    with pytest.raises(RuntimeError, match="compile failure"):
        time_single_call(_boom, torch.device("cpu"))
