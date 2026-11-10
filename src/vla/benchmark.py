"""Hardware-benchmark helpers shared by scripts/benchmark_smolvla_windows.py
(nvidia-smi) and scripts/benchmark_smolvla_jetson.py (tegrastats).

Everything in this module is importable and unit-testable without a GPU, a
real checkpoint, or the platform-specific hardware tool it talks to:
percentile/latency statistics, nvidia-smi *and* tegrastats output parsing
(including graceful handling of unsupported/missing optional fields), spike
classification, both platforms' background hardware-sampling
threads/processes, phase-scoped summaries, and summary/terminal-report
assembly. The two CLI scripts own only what's genuinely platform-specific
(which binary to shell out to, which hardware concepts exist at all) plus
loading SmolVLA and calling select_action/predict_action_chunk; neither
script is imported here, so this module never needs torch.cuda, nvidia-smi,
or tegrastats to be available just to be tested.

This is benchmarking tooling only -- it never changes model architecture,
action-chunk length, or the rover's own schemas (src/vla/schemas.py), and
never alters hardware configuration (power mode, clocks, fans, governors).
"""
from __future__ import annotations

import csv
import re
import shutil
import statistics
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from vla.inference import inference_context
from vla.lerobot_adapter import STATE_KEY

# --- shared benchmark phases --------------------------------------------------

# "model_loading" is its own phase, distinct from "baseline" (idle, before
# anything starts) and "model_loaded" (idle, after loading finishes) -- a
# multi-second model load must never be silently counted as baseline idle
# time in either platform's hardware samples.
BENCHMARK_PHASES = (
    "baseline", "model_loading", "model_loaded", "select_action_warmup", "select_action",
    "predict_action_chunk_warmup", "predict_action_chunk",
)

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

    `sample_gpu=False` (used on Jetson, where GPU/power/temperature come
    from the separate TegrastatsMonitor instead) skips the nvidia-smi call
    entirely and leaves `gpu_samples` empty -- the default (`True`) is
    exactly the original Windows-only behavior, unchanged.
    """

    def __init__(self, process, interval_ms: float = 500.0, include_optional_gpu_fields: bool = True,
                nvidia_smi_runner=subprocess.run, sample_gpu: bool = True):
        if interval_ms <= 0:
            raise ValueError("interval_ms must be > 0")
        self.process = process
        self.interval_s = interval_ms / 1000.0
        self.include_optional_gpu_fields = include_optional_gpu_fields
        self._nvidia_smi_runner = nvidia_smi_runner
        self.sample_gpu = sample_gpu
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

        if self.sample_gpu:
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


# --- shared inference-timing helpers (platform-independent) ------------------


def _feature_width(feature) -> Optional[int]:
    shape = getattr(feature, "shape", None)
    if shape is None:
        return None
    try:
        return int(shape[0])
    except (IndexError, TypeError, ValueError):
        return None


def validate_checkpoint_sample_compatibility(policy_config, sample: dict) -> None:
    """Fails clearly BEFORE any preprocessing/normalization, rather than
    letting a mismatch surface later as a confusing tensor-size exception
    deep inside the policy's own normalization step. This is a real,
    previously-hit problem: the Jetson benchmark's default dataset
    (lerobot/svla_so100_pickplace, a 6-DOF arm) provides a 6-D
    observation.state, but the rover checkpoint expects 2-D -- and must
    never silently fall back to treating an incompatible sample as if it
    were the rover's own.

    Checks the checkpoint's own declared `input_features` (real,
    introspectable config.json metadata, never an assumption) against the
    sample actually being benchmarked: state feature width, and (if
    possible) that every image feature key the checkpoint expects is
    present in the sample."""
    input_features = getattr(policy_config, "input_features", {}) or {}

    state_feature = input_features.get(STATE_KEY)
    if state_feature is not None and STATE_KEY in sample:
        expected_width = _feature_width(state_feature)
        actual_width = _feature_width(sample[STATE_KEY]) if hasattr(sample[STATE_KEY], "shape") else (
            len(sample[STATE_KEY]) if hasattr(sample[STATE_KEY], "__len__") else None
        )
        if expected_width is not None and actual_width is not None and expected_width != actual_width:
            raise ValueError(
                f"Checkpoint expects {STATE_KEY} width {expected_width}\n"
                f"Benchmark sample provides width {actual_width}\n"
                "Refusing incompatible benchmark input"
            )

    expected_image_keys = [k for k in input_features if k.startswith("observation.images.")]
    missing_image_keys = [k for k in expected_image_keys if k not in sample]
    if missing_image_keys:
        raise ValueError(
            f"Checkpoint expects image feature(s) {missing_image_keys}, not present in the benchmark "
            f"sample (sample keys: {sorted(sample)}).\n"
            "Refusing incompatible benchmark input"
        )


def prepare_batch(sample: dict, device, preprocessor) -> dict:
    """Builds the one fixed batch reused for every timed call, identically
    on both platforms. Runs once, outside any timed section (Task 9/10) --
    no disk/image loading is ever inside an inference loop."""
    batch = {}
    for key, value in sample.items():
        if hasattr(value, "to"):
            batch[key] = value.unsqueeze(0).to(device)
        else:
            batch[key] = [value]
    return preprocessor(batch)


def is_finite_tensor(tensor) -> bool:
    import torch

    return bool(torch.isfinite(tensor).all().item())


def run_timed_calls(
    call_fn: Callable[[], object], iterations: int, device, phase: str, monitor,
    precision: str = "fp32",
) -> tuple[list[float], list[tuple], list[bool]]:
    """`iterations` timed calls to call_fn(), CUDA-synchronized immediately
    before and after each one (Task 9/12). Returns (latencies_ms, shapes,
    finite_flags); never includes warmup calls, which the caller must run
    separately before calling this.

    `precision` ("fp32" default, or "fp16") wraps each timed call in
    vla.inference.inference_context -- fp32 is a true no-op, so every
    pre-existing caller (scripts/benchmark_smolvla_windows.py) is
    byte-for-byte unaffected by this parameter's addition."""
    import torch

    monitor.set_phase(phase)
    latencies_ms: list[float] = []
    shapes: list[tuple] = []
    finite_flags: list[bool] = []
    for _ in range(iterations):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.inference_mode():
            with inference_context(device, precision):
                output = call_fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
        shapes.append(tuple(output.shape))
        finite_flags.append(is_finite_tensor(output))
    return latencies_ms, shapes, finite_flags


def time_single_call(call_fn: Callable[[], object], device) -> tuple[object, float]:
    """Times exactly ONE call, CUDA-synchronized immediately before and
    after -- the same synchronization discipline as run_timed_calls, split
    out so a single call can be measured on its own without an iteration
    loop. Added for torch.compile support: the FIRST call to a
    torch.compile-wrapped function may include real graph compilation, and
    that cost must be measured separately from (and excluded from) the
    steady-state latencies run_timed_calls collects -- see
    vla.inference.compile_policy_for_inference."""
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
        output = call_fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return output, elapsed_ms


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


# =============================================================================
# Jetson / tegrastats (scripts/benchmark_smolvla_jetson.py)
# =============================================================================
#
# Jetson has no nvidia-smi and no discrete VRAM -- it uses tegrastats and a
# single unified system-memory pool. Nothing below fabricates a fake VRAM
# number or a fake GPU metric: every optional field tegrastats does not
# report comes back None, and tegrastats not being found is a hard,
# clearly-reported configuration error (Task 3), never a silent fallback.

JETSON_SAMPLE_FIELDS = (
    "timestamp", "elapsed_s", "benchmark_phase",
    "ram_used_mb", "ram_total_mb", "ram_percent",
    "swap_used_mb", "swap_total_mb",
    "gpu_util_percent",
    "cpu_mean_util_percent", "cpu_peak_core_util_percent",
    "cpu_temp_c", "gpu_temp_c", "soc_temp_c",
    "power_vdd_in_mw", "power_vdd_in_average_mw",
    "emc_util_percent",
    "other_temps_c", "other_power_mw",  # preserved extras (Task 5/6), JSON-stringified in the CSV
)


class TegrastatsNotFoundError(RuntimeError):
    """Raised when the real tegrastats binary cannot be located. Never
    caught silently -- the benchmark must fail with a clear message rather
    than fabricate GPU metrics (Task 3)."""


def find_tegrastats_binary() -> Optional[str]:
    for candidate in ("/usr/bin/tegrastats", "/usr/local/bin/tegrastats"):
        if Path(candidate).is_file():
            return candidate
    return shutil.which("tegrastats")


def require_tegrastats_binary(explicit_path: Optional[str] = None) -> str:
    """Raises TegrastatsNotFoundError with a clear configuration message
    rather than ever returning a fake path."""
    if explicit_path:
        if Path(explicit_path).is_file():
            return explicit_path
        raise TegrastatsNotFoundError(f"--tegrastats-path {explicit_path} does not exist")
    found = find_tegrastats_binary()
    if found is None:
        raise TegrastatsNotFoundError(
            "tegrastats was not found at /usr/bin/tegrastats, /usr/local/bin/tegrastats, or on PATH. "
            "This benchmark requires the real JetPack tegrastats binary and will not fabricate GPU/power/"
            "temperature metrics. Install/verify the JetPack tools, or pass --tegrastats-path explicitly."
        )
    return found


@dataclass(frozen=True)
class TegrastatsSample:
    ram_used_mb: Optional[float] = None
    ram_total_mb: Optional[float] = None
    ram_percent: Optional[float] = None
    swap_used_mb: Optional[float] = None
    swap_total_mb: Optional[float] = None
    gpu_util_percent: Optional[float] = None
    emc_util_percent: Optional[float] = None
    cpu_core_util_percent: tuple = ()
    cpu_mean_util_percent: Optional[float] = None
    cpu_peak_core_util_percent: Optional[float] = None
    cpu_temp_c: Optional[float] = None
    gpu_temp_c: Optional[float] = None
    soc_temp_c: Optional[float] = None
    other_temps_c: dict = field(default_factory=dict)
    power_vdd_in_mw: Optional[float] = None
    power_vdd_in_average_mw: Optional[float] = None
    other_power_mw: dict = field(default_factory=dict)
    raw_line: str = ""


_RAM_RE = re.compile(r"\bRAM (\d+)/(\d+)MB")
_SWAP_RE = re.compile(r"\bSWAP (\d+)/(\d+)MB")
_CPU_CORES_RE = re.compile(r"\bCPU \[([^\]]*)\]")
_CPU_CORE_PCT_RE = re.compile(r"(\d+)%")
_GR3D_RE = re.compile(r"\bGR3D_FREQ (\d+)%")
_EMC_RE = re.compile(r"\bEMC_FREQ (\d+)%")
_TEMP_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]*)@(-?\d+(?:\.\d+)?)C")
_POWER_RE = re.compile(r"\b([A-Z][A-Z0-9_]*)\s+(\d+)mW(?:/(\d+)mW)?")

_KNOWN_CPU_TEMP_NAMES = ("cpu", "CPU")
_KNOWN_GPU_TEMP_NAMES = ("gpu", "GPU")
_KNOWN_SOC_TEMP_NAMES = ("soc0", "soc", "SOC", "SOC0")


def parse_tegrastats_line(line: str) -> TegrastatsSample:
    """Tolerant, regex-based tegrastats parser: every field is searched
    for independently, so a JetPack version that renames or omits one
    field never breaks the rest of the line, and a field tegrastats did
    not print comes back None, never a fabricated 0 (Task 5)."""
    line = line or ""

    ram_used = ram_total = ram_pct = None
    m = _RAM_RE.search(line)
    if m:
        ram_used, ram_total = float(m.group(1)), float(m.group(2))
        ram_pct = (ram_used / ram_total * 100.0) if ram_total else None

    swap_used = swap_total = None
    m = _SWAP_RE.search(line)
    if m:
        swap_used, swap_total = float(m.group(1)), float(m.group(2))

    cpu_cores: list[float] = []
    m = _CPU_CORES_RE.search(line)
    if m:
        for item in m.group(1).split(","):
            core_m = _CPU_CORE_PCT_RE.search(item)
            if core_m:
                cpu_cores.append(float(core_m.group(1)))
            # a core reported "off" contributes nothing -- never fabricated as 0% load.
    cpu_mean = statistics.mean(cpu_cores) if cpu_cores else None
    cpu_peak = max(cpu_cores) if cpu_cores else None

    gpu_util = None
    m = _GR3D_RE.search(line)
    if m:
        gpu_util = float(m.group(1))

    emc_util = None
    m = _EMC_RE.search(line)
    if m:
        emc_util = float(m.group(1))

    temps = {name: float(value) for name, value in _TEMP_RE.findall(line)}
    cpu_temp = next((temps[n] for n in _KNOWN_CPU_TEMP_NAMES if n in temps), None)
    gpu_temp = next((temps[n] for n in _KNOWN_GPU_TEMP_NAMES if n in temps), None)
    soc_temp = next((temps[n] for n in _KNOWN_SOC_TEMP_NAMES if n in temps), None)
    known_names = set(_KNOWN_CPU_TEMP_NAMES) | set(_KNOWN_GPU_TEMP_NAMES) | set(_KNOWN_SOC_TEMP_NAMES)
    other_temps = {k: v for k, v in temps.items() if k not in known_names}

    power: dict = {}
    for name, inst, avg in _POWER_RE.findall(line):
        power[name] = (float(inst), float(avg) if avg else None)
    vdd_in = power.get("VDD_IN")
    power_vdd_in_mw = vdd_in[0] if vdd_in else None
    power_vdd_in_average_mw = vdd_in[1] if vdd_in else None
    other_power = {k: v for k, v in power.items() if k != "VDD_IN"}

    return TegrastatsSample(
        ram_used_mb=ram_used, ram_total_mb=ram_total, ram_percent=ram_pct,
        swap_used_mb=swap_used, swap_total_mb=swap_total,
        gpu_util_percent=gpu_util, emc_util_percent=emc_util,
        cpu_core_util_percent=tuple(cpu_cores), cpu_mean_util_percent=cpu_mean, cpu_peak_core_util_percent=cpu_peak,
        cpu_temp_c=cpu_temp, gpu_temp_c=gpu_temp, soc_temp_c=soc_temp, other_temps_c=other_temps,
        power_vdd_in_mw=power_vdd_in_mw, power_vdd_in_average_mw=power_vdd_in_average_mw, other_power_mw=other_power,
        raw_line=line,
    )


def tegrastats_sample_to_row(sample: TegrastatsSample, *, timestamp: str, elapsed_s: float, phase: str) -> dict:
    row = {"timestamp": timestamp, "elapsed_s": elapsed_s, "benchmark_phase": phase}
    for f in JETSON_SAMPLE_FIELDS[3:-2]:
        row[f] = getattr(sample, f)
    row["other_temps_c"] = str(sample.other_temps_c) if sample.other_temps_c else ""
    row["other_power_mw"] = str(sample.other_power_mw) if sample.other_power_mw else ""
    return row


class TegrastatsMonitor:
    """Launches ONE long-running `tegrastats --interval <ms>` process
    (never one per inference call -- Task 4) and reads its stdout on a
    background thread, tagging each parsed line with whichever
    benchmark_phase was active when it arrived. `stop()` terminates the
    subprocess and is safe to call from a `finally` block, so cleanup
    happens even if the benchmark raises."""

    def __init__(self, binary_path: str, interval_ms: float = 500.0, process_launcher=subprocess.Popen):
        if interval_ms <= 0:
            raise ValueError("interval_ms must be > 0")
        self.binary_path = binary_path
        self.interval_ms = interval_ms
        self._process_launcher = process_launcher
        self._phase = "baseline"
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._proc = None
        self._reader_thread: Optional[threading.Thread] = None
        self.samples: list[dict] = []
        self._start_time = time.monotonic()

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase

    def _current_phase(self) -> str:
        with self._lock:
            return self._phase

    def handle_line(self, line: str) -> None:
        """Parses and records one tegrastats line. Public so tests can
        feed hand-built lines without a real subprocess."""
        line = (line or "").rstrip("\n")
        if not line.strip():
            return
        sample = parse_tegrastats_line(line)
        now = datetime.now(timezone.utc).isoformat()
        elapsed = time.monotonic() - self._start_time
        self.samples.append(tegrastats_sample_to_row(sample, timestamp=now, elapsed_s=elapsed, phase=self._current_phase()))

    def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                if self._stop_event.is_set():
                    break
                self.handle_line(line)
        except Exception:
            # The reader thread must never crash the benchmark -- a dead
            # tegrastats process just means no more samples arrive.
            return

    def start(self) -> None:
        if self._proc is not None:
            raise RuntimeError("TegrastatsMonitor already started")
        self._proc = self._process_launcher(
            [self.binary_path, "--interval", str(int(self.interval_ms))],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self._reader_thread = threading.Thread(target=self._read_loop, name="tegrastats-reader", daemon=True)
        self._reader_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=5)


# --- nvpmodel / jetson_clocks / platform metadata (Task 11/12, read-only) ---


def read_nvpmodel_mode(runner=subprocess.run) -> Optional[str]:
    """Read-only (`nvpmodel -q`). Never calls `nvpmodel -m ...` -- this
    benchmark must never change the power mode. None (not a fabricated
    default) if nvpmodel is not available, e.g. when developing off-Jetson."""
    try:
        result = runner(["nvpmodel", "-q"], capture_output=True, text=True, timeout=5, check=True)
        return result.stdout.strip() or None
    except Exception:
        return None


def jetson_clocks_status(runner=subprocess.run) -> Optional[str]:
    """Read-only (`jetson_clocks --show`). Never enables or disables
    jetson_clocks. None if not determinable."""
    try:
        result = runner(["jetson_clocks", "--show"], capture_output=True, text=True, timeout=5, check=True)
        return result.stdout.strip() or None
    except Exception:
        return None


def jetpack_l4t_version(release_file: Path = Path("/etc/nv_tegra_release")) -> Optional[str]:
    """Read-only. The standard L4T/JetPack version file. None if absent or
    unreadable -- never guessed."""
    try:
        if not release_file.is_file():
            return None
        return release_file.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def cudnn_version_string() -> Optional[str]:
    try:
        import torch

        version = torch.backends.cudnn.version()
        return str(version) if version is not None else None
    except Exception:
        return None


# --- Jetson phase summaries (reuses mean_peak/samples_for_phase) ------------


def summarize_jetson_ram_phase(jetson_samples: list[dict], phase: str) -> dict:
    rows = samples_for_phase(jetson_samples, phase)
    return {
        "ram_used_mb": mean_peak(rows, "ram_used_mb"),
        "ram_percent": mean_peak(rows, "ram_percent"),
        "swap_used_mb": mean_peak(rows, "swap_used_mb"),
        "sample_count": len(rows),
    }


def summarize_jetson_gpu_phase(jetson_samples: list[dict], phase: str) -> dict:
    rows = samples_for_phase(jetson_samples, phase)
    return {
        "util_percent": mean_peak(rows, "gpu_util_percent"),
        "emc_util_percent": mean_peak(rows, "emc_util_percent"),
        "sample_count": len(rows),
    }


def summarize_jetson_power_phase(jetson_samples: list[dict], phase: str) -> dict:
    rows = samples_for_phase(jetson_samples, phase)
    return {
        "vdd_in_mw": mean_peak(rows, "power_vdd_in_mw"),
        "vdd_in_average_mw": mean_peak(rows, "power_vdd_in_average_mw"),
        "sample_count": len(rows),
    }


def summarize_jetson_temperature_phase(jetson_samples: list[dict], phase: str) -> dict:
    rows = samples_for_phase(jetson_samples, phase)
    return {
        "cpu_temp_c": mean_peak(rows, "cpu_temp_c"),
        "gpu_temp_c": mean_peak(rows, "gpu_temp_c"),
        "soc_temp_c": mean_peak(rows, "soc_temp_c"),
        "sample_count": len(rows),
    }


def summarize_jetson_cpu_phase(jetson_samples: list[dict], system_samples: list[dict], phase: str) -> dict:
    """Combines tegrastats' own per-core CPU view with psutil's
    process/total view for the same phase -- Task 7's point of keeping
    psutil independent of tegrastats."""
    jrows = samples_for_phase(jetson_samples, phase)
    srows = samples_for_phase(system_samples, phase)
    return {
        "tegrastats_mean_util_percent": mean_peak(jrows, "cpu_mean_util_percent"),
        "tegrastats_peak_core_util_percent": mean_peak(jrows, "cpu_peak_core_util_percent"),
        "process_cpu_percent": mean_peak(srows, "process_cpu_percent"),
        "total_cpu_percent": mean_peak(srows, "total_cpu_percent"),
    }


def format_jetson_terminal_report(summary: dict) -> str:
    """The Task 15 human-readable terminal block. Pulls only from
    `summary`, like format_terminal_report, so the printout always matches
    summary.json. Power is converted mW -> W for display only; the raw
    mW values (tegrastats' native unit) are what is actually stored."""
    def _mw_to_w(value):
        return None if value is None else value / 1000.0

    lines = []
    lines.append("=" * 60)
    lines.append("SmolVLA JETSON BENCHMARK")
    lines.append("=" * 60)

    platform_info = summary.get("platform") or {}
    inference_info = summary.get("inference") or {}
    lines.append("")
    lines.append("PLATFORM")
    lines.append(f"Device:                  {_fmt(platform_info.get('gpu_name'))}")
    lines.append(f"JetPack/L4T:             {_fmt(platform_info.get('jetpack_l4t_version'))}")
    lines.append(f"Power mode:              {_fmt(platform_info.get('nvpmodel_mode'))}")
    lines.append(f"Total RAM:               {_fmt(platform_info.get('total_ram_mb'))} MB")
    lines.append(f"Precision:               {_fmt(inference_info.get('precision'))}")
    if inference_info.get("compile_mode") is not None or inference_info.get("compiled"):
        lines.append(f"torch.compile:           {'enabled' if inference_info.get('compiled') else 'FAILED'}")
        lines.append(f"compile mode:            {_fmt(inference_info.get('compile_mode'))}")
        lines.append(f"first compiled call:     {_fmt(inference_info.get('first_compiled_call_ms'))} ms")

    sa = summary.get("select_action")
    if sa:
        lat = sa["latency_ms"]
        spike = sa.get("spike_classification") or {}
        lines.append("")
        lines.append("SELECT_ACTION")
        lines.append(f"Median:                  {_fmt(lat.get('median'))} ms")
        lines.append(f"P95:                     {_fmt(lat.get('p95'))} ms")
        lines.append(f"P99:                     {_fmt(lat.get('p99'))} ms")
        lines.append(f"Max:                     {_fmt(lat.get('max'))} ms")
        lines.append(f"Probable chunk events:   {spike.get('probable_chunk_generation_events')} / {spike.get('total_calls')}")

    pac = summary.get("predict_action_chunk")
    if pac:
        lat = pac["latency_ms"]
        lines.append("")
        lines.append("FULL ACTION-CHUNK INFERENCE")
        lines.append(f"Median:                  {_fmt(lat.get('median'))} ms")
        lines.append(f"P95:                     {_fmt(lat.get('p95'))} ms")
        lines.append(f"P99:                     {_fmt(lat.get('p99'))} ms")
        lines.append(f"Max:                     {_fmt(lat.get('max'))} ms")
        lines.append(f"Chunk shape:             {pac.get('output_shape')}")

    mem = summary.get("memory") or {}
    lines.append("")
    lines.append("MEMORY")
    lines.append(f"System RAM baseline:     {_fmt(mem.get('baseline_system_ram_mb'))} MB")
    lines.append(f"System RAM model loaded: {_fmt(mem.get('system_ram_after_model_load_mb'))} MB")
    lines.append(f"Peak system RAM:         {_fmt(mem.get('peak_system_ram_mb'))} MB")
    lines.append(f"Process RSS loaded:      {_fmt(mem.get('process_rss_after_model_load_mb'))} MB")
    lines.append(f"Process RSS peak:        {_fmt(mem.get('peak_process_rss_mb'))} MB")
    cuda_peak = mem.get("cuda_predict_action_chunk_peak") or mem.get("cuda_select_action_peak") or {}
    lines.append(f"Torch peak allocated:    {_fmt(cuda_peak.get('cuda_peak_allocated_mb'))} MB")
    lines.append(f"Torch peak reserved:     {_fmt(cuda_peak.get('cuda_peak_reserved_mb'))} MB")

    gpu = summary.get("gpu") or {}
    cpu = summary.get("cpu") or {}
    lines.append("")
    lines.append("COMPUTE")
    gpu_util = gpu.get("util_percent") or {}
    total_cpu = cpu.get("total_cpu_percent") or {}
    process_cpu = cpu.get("process_cpu_percent") or {}
    lines.append(f"GPU mean/peak:           {_fmt(gpu_util.get('mean'))} / {_fmt(gpu_util.get('peak'))} %")
    lines.append(f"Total CPU mean/peak:     {_fmt(total_cpu.get('mean'))} / {_fmt(total_cpu.get('peak'))} %")
    lines.append(f"Process CPU mean/peak:   {_fmt(process_cpu.get('mean'))} / {_fmt(process_cpu.get('peak'))} %")

    power = (summary.get("power") or {}).get("vdd_in_mw") or {}
    lines.append("")
    lines.append("POWER")
    lines.append(f"VDD_IN mean/peak:        {_fmt(_mw_to_w(power.get('mean')))} / {_fmt(_mw_to_w(power.get('peak')))} W")

    temps = summary.get("temperatures") or {}
    cpu_temp = temps.get("cpu_temp_c") or {}
    gpu_temp = temps.get("gpu_temp_c") or {}
    lines.append("")
    lines.append("TEMPERATURE")
    lines.append(f"CPU mean/peak:           {_fmt(cpu_temp.get('mean'))} / {_fmt(cpu_temp.get('peak'))} C")
    lines.append(f"GPU mean/peak:           {_fmt(gpu_temp.get('mean'))} / {_fmt(gpu_temp.get('peak'))} C")

    comparison = summary.get("precision_comparison")
    if comparison:
        lines.append("")
        lines.append("FP32-vs-FP16 COMPARISON (differences only -- no pass/fail threshold)")
        lines.append(f"Comparisons:             {comparison.get('num_comparisons')}")
        lines.append(f"Mean/max abs action diff:  {_fmt(comparison.get('mean_abs_action_diff'))} / {_fmt(comparison.get('max_abs_action_diff'))}")
        lines.append(f"Mean/max abs linear diff:  {_fmt(comparison.get('mean_abs_linear_diff'))} / {_fmt(comparison.get('max_abs_linear_diff'))}")
        lines.append(f"Mean/max abs angular diff: {_fmt(comparison.get('mean_abs_angular_diff'))} / {_fmt(comparison.get('max_abs_angular_diff'))}")
        lines.append(f"Finite output agreement:   {_fmt(comparison.get('finite_output_agreement_rate'))}")
        lines.append(f"Linear sign agreement:     {_fmt(comparison.get('linear_sign_agreement_rate'))}")
        lines.append(f"Angular sign agreement:    {_fmt(comparison.get('angular_sign_agreement_rate'))}")
        lines.append(f"Stop/move agreement:       {_fmt(comparison.get('stop_move_agreement_rate'))}")

    compile_comparison = summary.get("compile_comparison")
    if compile_comparison:
        lines.append("")
        lines.append("FP16-EAGER-vs-FP16-COMPILED COMPARISON (differences only -- no pass/fail threshold)")
        lines.append(f"Comparisons:             {compile_comparison.get('num_comparisons')}")
        lines.append(f"Mean/max abs action diff:  {_fmt(compile_comparison.get('mean_abs_action_diff'))} / {_fmt(compile_comparison.get('max_abs_action_diff'))}")
        lines.append(f"Mean/max abs linear diff:  {_fmt(compile_comparison.get('mean_abs_linear_diff'))} / {_fmt(compile_comparison.get('max_abs_linear_diff'))}")
        lines.append(f"Mean/max abs angular diff: {_fmt(compile_comparison.get('mean_abs_angular_diff'))} / {_fmt(compile_comparison.get('max_abs_angular_diff'))}")
        lines.append(f"Finite output agreement:   {_fmt(compile_comparison.get('finite_output_agreement_rate'))}")
        lines.append(f"Linear sign agreement:     {_fmt(compile_comparison.get('linear_sign_agreement_rate'))}")
        lines.append(f"Angular sign agreement:    {_fmt(compile_comparison.get('angular_sign_agreement_rate'))}")
        lines.append(f"Stop/move agreement:       {_fmt(compile_comparison.get('stop_move_agreement_rate'))}")

    lines.append("")
    return "\n".join(lines)


# --- cross-platform comparison (Task 20) -------------------------------------


def extract_comparable_metrics(summary: dict) -> dict:
    """Normalizes either platform's summary.json into one small dict of
    metrics that genuinely mean the same thing on both: latency, finite-
    output rate, process/total CPU, GPU utilization, power (always
    converted to watts), and peak process RAM. Anything not present on a
    given platform stays None -- never fabricated to force a match.
    Platform-specific memory concepts (VRAM vs. unified RAM) are
    deliberately left out of this function; see docs/vla.md's Jetson
    unified-memory note."""
    is_windows_shape = "compute" in summary
    sa = summary.get("select_action") or {}
    pac = summary.get("predict_action_chunk") or {}

    def _lat(section, key):
        return (section.get("latency_ms") or {}).get(key)

    metrics = {
        "select_action_median_ms": _lat(sa, "median"),
        "select_action_p99_ms": _lat(sa, "p99"),
        "select_action_finite_output_rate": sa.get("finite_output_rate"),
        "predict_action_chunk_median_ms": _lat(pac, "median"),
        "predict_action_chunk_p99_ms": _lat(pac, "p99"),
        "predict_action_chunk_finite_output_rate": pac.get("finite_output_rate"),
        "predict_action_chunk_output_shape": pac.get("output_shape"),
    }

    if is_windows_shape:
        compute = summary.get("compute") or {}
        mem = summary.get("memory") or {}
        metrics.update({
            "process_cpu_percent_mean": (compute.get("process_cpu") or {}).get("mean"),
            "total_cpu_percent_mean": (compute.get("total_cpu") or {}).get("mean"),
            "gpu_util_percent_mean": (compute.get("predict_action_chunk_gpu") or {}).get("mean"),
            "power_w_mean": (compute.get("gpu_power_w") or {}).get("mean"),
            "gpu_temp_c_mean": (compute.get("gpu_temperature_c") or {}).get("mean"),
            "process_ram_peak_mb": mem.get("peak_process_ram_mb"),
            "torch_peak_allocated_mb": mem.get("torch_peak_allocated_mb"),
        })
    else:
        cpu = summary.get("cpu") or {}
        gpu = summary.get("gpu") or {}
        power = summary.get("power") or {}
        temps = summary.get("temperatures") or {}
        mem = summary.get("memory") or {}
        cuda_peak = mem.get("cuda_predict_action_chunk_peak") or mem.get("cuda_select_action_peak") or {}
        vdd_in_mean_mw = (power.get("vdd_in_mw") or {}).get("mean")
        metrics.update({
            "process_cpu_percent_mean": (cpu.get("process_cpu_percent") or {}).get("mean"),
            "total_cpu_percent_mean": (cpu.get("total_cpu_percent") or {}).get("mean"),
            "gpu_util_percent_mean": (gpu.get("util_percent") or {}).get("mean"),
            "power_w_mean": (vdd_in_mean_mw / 1000.0) if vdd_in_mean_mw is not None else None,
            "gpu_temp_c_mean": (temps.get("gpu_temp_c") or {}).get("mean"),
            "process_ram_peak_mb": mem.get("peak_process_rss_mb"),
            "torch_peak_allocated_mb": cuda_peak.get("cuda_peak_allocated_mb"),
        })
    return metrics


def compare_benchmark_summaries(summaries: dict) -> dict:
    """`summaries` maps a run label (e.g. "rtx_3090ti", "orin_nano") to its
    loaded summary.json dict. Returns {metric: {label: value, ...}, ...} --
    a plain comparison table, not a verdict; it never claims Jetson
    unified memory is equivalent to RTX VRAM (that field is simply absent
    from both sides here)."""
    extracted = {label: extract_comparable_metrics(s) for label, s in summaries.items()}
    all_metrics = sorted({m for metrics in extracted.values() for m in metrics})
    return {metric: {label: extracted[label].get(metric) for label in summaries} for metric in all_metrics}
