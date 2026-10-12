"""Hardware-benchmark helpers for SmolVLA inference (scripts/benchmark_smolvla_windows.py).

Everything in this module is importable and unit-testable without a GPU or a
real checkpoint: percentile/latency statistics, nvidia-smi output parsing
(including graceful handling of unsupported optional fields), spike
classification, the background hardware-sampling thread, and summary/report
assembly. The script itself owns the GPU-only parts (loading SmolVLA,
calling select_action/predict_action_chunk) and is not imported here, so this
module never needs torch.cuda to be available just to be tested.

This is benchmarking tooling only -- it never changes model architecture,
action-chunk length, or the rover's own schemas (src/vla/schemas.py).
"""
from __future__ import annotations

import csv
import statistics
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# --- percentile / latency statistics ----------------------------------------

LATENCY_STAT_KEYS = ("mean", "median", "p50", "p90", "p95", "p99", "min", "max", "stdev")


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    low = int(k)
    high = min(low + 1, len(ordered) - 1)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (k - low)


def latency_stats(values_ms: list[float]) -> dict:
    """mean/median/p50/p90/p95/p99/min/max/stdev. All None (never a
    fabricated zero) if `values_ms` is empty."""
    if not values_ms:
        return {k: None for k in LATENCY_STAT_KEYS}
    return {
        "mean": statistics.mean(values_ms),
        "median": statistics.median(values_ms),
        "p50": percentile(values_ms, 50),
        "p90": percentile(values_ms, 90),
        "p95": percentile(values_ms, 95),
        "p99": percentile(values_ms, 99),
        "min": min(values_ms),
        "max": max(values_ms),
        "stdev": statistics.pstdev(values_ms) if len(values_ms) > 1 else 0.0,
    }


# --- spike classification (Task 2) ------------------------------------------


@dataclass(frozen=True)
class SpikeClassification:
    threshold_ms: float
    threshold_method: str
    total_calls: int
    probable_chunk_generation_events: int
    fraction_of_calls_that_are_spikes: float
    mean_spike_latency_ms: Optional[float]
    median_spike_latency_ms: Optional[float]
    max_spike_latency_ms: Optional[float]
    mean_non_spike_latency_ms: Optional[float]
    median_non_spike_latency_ms: Optional[float]
    estimated_calls_between_spikes: Optional[float]
    spike_iteration_indices: list[int] = field(default_factory=list)


def default_spike_threshold_ms(latencies_ms: list[float]) -> tuple[float, str]:
    """Derives a threshold from the distribution itself -- never a fixed
    100ms constant. Uses a robust (median + k*MAD) cutoff, matching the
    heuristic that a cheap queued select_action() call clusters tightly
    around its own median while an expensive chunk-generation call is a
    many-MAD outlier above it. Falls back to a fixed multiple of the
    median only when MAD is exactly zero (every call identical so far,
    which would otherwise flag normal jitter as a spike)."""
    if not latencies_ms:
        return 0.0, "no_data"
    med = statistics.median(latencies_ms)
    mad = statistics.median([abs(v - med) for v in latencies_ms])
    if mad > 0:
        threshold = med + 10 * mad
        return threshold, f"median + 10*MAD (median={med:.3f}ms, mad={mad:.3f}ms)"
    threshold = med * 5 if med > 0 else 1.0
    return threshold, f"median*5 fallback (MAD was 0; median={med:.3f}ms)"


def classify_spikes(latencies_ms: list[float], threshold_ms: Optional[float] = None) -> SpikeClassification:
    """Labels high-latency calls `probable_chunk_generation_events` --
    never asserted as confirmed chunk generations unless SmolVLA internals
    are directly instrumented, which this benchmark does not do."""
    if not latencies_ms:
        return SpikeClassification(
            threshold_ms=0.0, threshold_method="no_data", total_calls=0,
            probable_chunk_generation_events=0, fraction_of_calls_that_are_spikes=0.0,
            mean_spike_latency_ms=None, median_spike_latency_ms=None, max_spike_latency_ms=None,
            mean_non_spike_latency_ms=None, median_non_spike_latency_ms=None,
            estimated_calls_between_spikes=None, spike_iteration_indices=[],
        )
    method = "explicit_cli_threshold"
    if threshold_ms is None:
        threshold_ms, method = default_spike_threshold_ms(latencies_ms)

    spike_indices = [i for i, v in enumerate(latencies_ms) if v >= threshold_ms]
    spike_set = set(spike_indices)
    spike_values = [latencies_ms[i] for i in spike_indices]
    non_spike_values = [v for i, v in enumerate(latencies_ms) if i not in spike_set]
    n = len(latencies_ms)

    return SpikeClassification(
        threshold_ms=threshold_ms,
        threshold_method=method,
        total_calls=n,
        probable_chunk_generation_events=len(spike_indices),
        fraction_of_calls_that_are_spikes=len(spike_indices) / n,
        mean_spike_latency_ms=statistics.mean(spike_values) if spike_values else None,
        median_spike_latency_ms=statistics.median(spike_values) if spike_values else None,
        max_spike_latency_ms=max(spike_values) if spike_values else None,
        mean_non_spike_latency_ms=statistics.mean(non_spike_values) if non_spike_values else None,
        median_non_spike_latency_ms=statistics.median(non_spike_values) if non_spike_values else None,
        estimated_calls_between_spikes=(n / len(spike_indices)) if spike_indices else None,
        spike_iteration_indices=spike_indices,
    )


# --- nvidia-smi (Task 4/5) ---------------------------------------------------

REQUIRED_GPU_FIELDS = ("utilization.gpu", "memory.used", "memory.total", "temperature.gpu", "power.draw")
OPTIONAL_GPU_FIELDS = ("clocks.current.graphics", "clocks.current.memory")
_EMPTY_GPU_SAMPLE = {
    "gpu_util_percent": None, "gpu_memory_used_mb": None, "gpu_memory_total_mb": None,
    "gpu_temperature_c": None, "gpu_power_w": None, "gpu_clock_graphics_mhz": None,
    "gpu_clock_memory_mhz": None,
}


def _to_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _run_nvidia_smi(fields: tuple[str, ...], runner=subprocess.run) -> Optional[list[str]]:
    command = ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"]
    try:
        result = runner(command, capture_output=True, text=True, check=True, timeout=5)
        lines = result.stdout.strip().splitlines()
        if not lines:
            return None
        return [v.strip() for v in lines[0].split(",")]
    except Exception:
        return None


def parse_nvidia_smi_values(values: Optional[list[str]], *, has_optional_fields: bool) -> dict:
    """Pure parsing step, split out from the subprocess call so it can be
    unit-tested with hand-built `values` lists, including the
    unsupported-optional-field case."""
    if values is None:
        return dict(_EMPTY_GPU_SAMPLE)
    result = dict(_EMPTY_GPU_SAMPLE)
    required_names = ("gpu_util_percent", "gpu_memory_used_mb", "gpu_memory_total_mb", "gpu_temperature_c", "gpu_power_w")
    for name, raw in zip(required_names, values):
        result[name] = _to_float(raw)
    if has_optional_fields and len(values) >= len(required_names) + 2:
        result["gpu_clock_graphics_mhz"] = _to_float(values[len(required_names)])
        result["gpu_clock_memory_mhz"] = _to_float(values[len(required_names) + 1])
    return result


def query_nvidia_smi(include_optional: bool = True, runner=subprocess.run) -> dict:
    """One GPU hardware sample. A single unsupported optional field (e.g.
    clocks.current.* on an older driver) retries with only the required
    fields rather than failing the whole sample -- see Task 5."""
    fields = REQUIRED_GPU_FIELDS + (OPTIONAL_GPU_FIELDS if include_optional else ())
    values = _run_nvidia_smi(fields, runner=runner)
    has_optional = include_optional
    if values is None and include_optional:
        values = _run_nvidia_smi(REQUIRED_GPU_FIELDS, runner=runner)
        has_optional = False
    return parse_nvidia_smi_values(values, has_optional_fields=has_optional)


# --- background hardware-sampling thread (Task 4/5/6) -----------------------

GPU_SAMPLE_FIELDS = (
    "timestamp", "elapsed_s", "benchmark_phase", "gpu_util_percent", "gpu_memory_used_mb",
    "gpu_memory_total_mb", "gpu_temperature_c", "gpu_power_w", "gpu_clock_graphics_mhz", "gpu_clock_memory_mhz",
)
SYSTEM_SAMPLE_FIELDS = (
    "timestamp", "elapsed_s", "benchmark_phase", "process_cpu_percent", "total_cpu_percent",
    "process_rss_mb", "system_ram_used_mb", "system_ram_available_mb", "system_ram_percent",
)


class HardwareMonitor:
    """Samples GPU (nvidia-smi) and process/system (psutil) state on its own
    background thread, independent of the inference loop it watches. The
    inference loop never calls psutil.Process.cpu_percent() itself -- only
    this thread does, so the two never race on the same stateful counter.
    """

    def __init__(self, process, interval_ms: float = 500.0, include_optional_gpu_fields: bool = True,
                nvidia_smi_runner=subprocess.run):
        if interval_ms <= 0:
            raise ValueError("interval_ms must be > 0")
        self.process = process
        self.interval_s = interval_ms / 1000.0
        self.include_optional_gpu_fields = include_optional_gpu_fields
        self._nvidia_smi_runner = nvidia_smi_runner
        self._phase = "baseline"
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.gpu_samples: list[dict] = []
        self.system_samples: list[dict] = []
        self._start_time = time.monotonic()

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase

    def _current_phase(self) -> str:
        with self._lock:
            return self._phase

    def sample_once(self) -> None:
        """One sample of both CSVs. Public and synchronous so tests (and
        one-off baseline/model-loaded captures) can call it without a
        thread."""
        now = datetime.now(timezone.utc).isoformat()
        elapsed = time.monotonic() - self._start_time
        phase = self._current_phase()

        gpu = query_nvidia_smi(self.include_optional_gpu_fields, runner=self._nvidia_smi_runner)
        self.gpu_samples.append({"timestamp": now, "elapsed_s": elapsed, "benchmark_phase": phase, **gpu})

        import psutil

        try:
            process_cpu = self.process.cpu_percent(interval=None)
            process_rss_mb = self.process.memory_info().rss / (1024 ** 2)
        except Exception:
            process_cpu, process_rss_mb = None, None
        total_cpu = psutil.cpu_percent(interval=None)
        vm = psutil.virtual_memory()
        self.system_samples.append({
            "timestamp": now, "elapsed_s": elapsed, "benchmark_phase": phase,
            "process_cpu_percent": process_cpu, "total_cpu_percent": total_cpu,
            "process_rss_mb": process_rss_mb, "system_ram_used_mb": vm.used / (1024 ** 2),
            "system_ram_available_mb": vm.available / (1024 ** 2), "system_ram_percent": vm.percent,
        })

    def _loop(self) -> None:
        import psutil

        # Prime both stateful counters before the first real reading (Task 6).
        self.process.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None)
        while not self._stop_event.is_set():
            self.sample_once()
            self._stop_event.wait(self.interval_s)

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("HardwareMonitor already started")
        self._thread = threading.Thread(target=self._loop, name="hardware-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


def samples_for_phase(samples: list[dict], phase: str) -> list[dict]:
    return [s for s in samples if s.get("benchmark_phase") == phase]


def samples_for_phases(samples: list[dict], phases: tuple[str, ...]) -> list[dict]:
    return [s for s in samples if s.get("benchmark_phase") in phases]


def mean_peak(rows: list[dict], key: str) -> dict:
    values = [r[key] for r in rows if r.get(key) is not None]
    return {"mean": statistics.mean(values) if values else None, "peak": max(values) if values else None}


def summarize_gpu_phase(gpu_samples: list[dict], phase: str) -> dict:
    rows = samples_for_phase(gpu_samples, phase)
    return {
        "util_percent": mean_peak(rows, "gpu_util_percent"),
        "power_w": mean_peak(rows, "gpu_power_w"),
        "temperature_c": mean_peak(rows, "gpu_temperature_c"),
        "memory_used_mb": mean_peak(rows, "gpu_memory_used_mb"),
        "sample_count": len(rows),
    }


def summarize_cpu_phase(system_samples: list[dict], phase: str) -> dict:
    rows = samples_for_phase(system_samples, phase)
    return {
        "process_cpu_percent": mean_peak(rows, "process_cpu_percent"),
        "total_cpu_percent": mean_peak(rows, "total_cpu_percent"),
        "process_rss_mb": mean_peak(rows, "process_rss_mb"),
        "sample_count": len(rows),
    }


# --- torch CUDA memory (Task 7) ---------------------------------------------


def reset_cuda_peak_stats(device) -> None:
    import torch

    if getattr(device, "type", None) == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def capture_cuda_memory(device) -> dict:
    import torch

    if getattr(device, "type", None) != "cuda":
        return {"cuda_memory_allocated_mb": None, "cuda_memory_reserved_mb": None,
                "cuda_peak_allocated_mb": None, "cuda_peak_reserved_mb": None}
    return {
        "cuda_memory_allocated_mb": torch.cuda.memory_allocated(device) / (1024 ** 2),
        "cuda_memory_reserved_mb": torch.cuda.memory_reserved(device) / (1024 ** 2),
        "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
        "cuda_peak_reserved_mb": torch.cuda.max_memory_reserved(device) / (1024 ** 2),
    }


# --- CSV writing --------------------------------------------------------------


def write_csv_rows(rows: list[dict], path: Path, fieldnames: tuple[str, ...]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})


def ensure_output_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


# --- argument validation (Task 14) -------------------------------------------


def validate_counts(iterations: int, warmup: int) -> None:
    if iterations < 1:
        raise ValueError(f"--iterations must be >= 1, got {iterations}")
    if warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {warmup}")


# --- summary assembly (Task 10) ----------------------------------------------


def build_mode_summary(latencies_ms: list[float], spike_classification: Optional[SpikeClassification],
                       shape_samples: list[tuple], finite_flags: list[bool], extra: Optional[dict] = None) -> dict:
    """Shared shape for the SELECT_ACTION and PREDICT_ACTION_CHUNK summary
    sections. `shape_samples` is a list of the per-call output shapes
    (tuples); only the first is reported as representative (they are
    expected to be constant for a fixed input)."""
    summary = {
        "latency_ms": latency_stats(latencies_ms),
        "output_shape": list(shape_samples[0]) if shape_samples else None,
        "finite_output_rate": (sum(finite_flags) / len(finite_flags)) if finite_flags else None,
        "num_calls": len(latencies_ms),
    }
    if spike_classification is not None:
        summary["spike_classification"] = asdict(spike_classification)
    if extra:
        summary.update(extra)
    return summary


def format_terminal_report(summary: dict) -> str:
    """The Task 11 human-readable terminal block. Pulls only from
    `summary` (never re-derives numbers), so what's printed always matches
    what's written to summary.json."""
    lines = []
    lines.append("=" * 60)
    lines.append("SmolVLA BENCHMARK")
    lines.append("=" * 60)

    sa = summary.get("select_action")
    if sa:
        lat = sa["latency_ms"]
        spike = sa.get("spike_classification") or {}
        lines.append("")
        lines.append("SELECT_ACTION")
        lines.append(f"Median:                 {_fmt(lat.get('median'))} ms")
        lines.append(f"P95:                    {_fmt(lat.get('p95'))} ms")
        lines.append(f"P99:                    {_fmt(lat.get('p99'))} ms")
        lines.append(f"Max:                    {_fmt(lat.get('max'))} ms")
        lines.append(f"Probable chunk events:  {spike.get('probable_chunk_generation_events')} / {spike.get('total_calls')}")
        lines.append(f"Median spike latency:   {_fmt(spike.get('median_spike_latency_ms'))} ms")

    pac = summary.get("predict_action_chunk")
    if pac:
        lat = pac["latency_ms"]
        lines.append("")
        lines.append("FULL ACTION-CHUNK INFERENCE")
        lines.append(f"Median:                 {_fmt(lat.get('median'))} ms")
        lines.append(f"P95:                    {_fmt(lat.get('p95'))} ms")
        lines.append(f"P99:                    {_fmt(lat.get('p99'))} ms")
        lines.append(f"Max:                    {_fmt(lat.get('max'))} ms")
        lines.append(f"Chunk shape:            {pac.get('output_shape')}")

    mem = summary.get("memory") or {}
    lines.append("")
    lines.append("MEMORY")
    lines.append(f"Process RAM after load: {_fmt(mem.get('process_ram_after_load_mb'))} MB")
    lines.append(f"Peak process RAM:       {_fmt(mem.get('peak_process_ram_mb'))} MB")
    lines.append(f"VRAM after load:        {_fmt(mem.get('vram_after_load_mb'))} MB")
    lines.append(f"Peak VRAM:              {_fmt(mem.get('peak_vram_mb'))} MB")
    lines.append(f"Torch peak allocated:   {_fmt(mem.get('torch_peak_allocated_mb'))} MB")

    compute = summary.get("compute") or {}
    lines.append("")
    lines.append("COMPUTE")
    sa_gpu = compute.get("select_action_gpu") or {}
    pac_gpu = compute.get("predict_action_chunk_gpu") or {}
    cpu = compute.get("process_cpu") or {}
    power = compute.get("gpu_power_w") or {}
    temp = compute.get("gpu_temperature_c") or {}
    lines.append(f"Select-action GPU mean/peak:       {_fmt(sa_gpu.get('mean'))} / {_fmt(sa_gpu.get('peak'))} %")
    lines.append(f"Full-inference GPU mean/peak:      {_fmt(pac_gpu.get('mean'))} / {_fmt(pac_gpu.get('peak'))} %")
    lines.append(f"Process CPU mean/peak:             {_fmt(cpu.get('mean'))} / {_fmt(cpu.get('peak'))} %")
    lines.append(f"GPU power mean/peak:               {_fmt(power.get('mean'))} / {_fmt(power.get('peak'))} W")
    lines.append(f"GPU temperature mean/peak:         {_fmt(temp.get('mean'))} / {_fmt(temp.get('peak'))} C")
    lines.append("")
    return "\n".join(lines)


def _fmt(value) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, (int, float)):
        return f"{value:.2f}"
    return str(value)
