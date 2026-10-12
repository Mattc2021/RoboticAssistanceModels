"""SmolVLA hardware benchmark (Windows-first; also runs under Linux/macOS).

Measures two distinct interfaces separately, since select_action() mostly
serves cached/queued actions and only periodically triggers an expensive
action-chunk generation, while predict_action_chunk() forces a real model
computation every call:

    python scripts/benchmark_smolvla_windows.py \\
        --checkpoint <checkpoint> --mode both \\
        --iterations 500 --warmup 25 \\
        --output outputs/vla/benchmarks/smolvla_3090ti

`--mode` is one of select_action, predict_action_chunk, or both (default).
Windows PowerShell: use the backtick line-continuation character instead of
the backslash above, or put the whole command on one line.

Hardware (CPU/RAM/GPU) is sampled on an independent background thread (see
src/vla/benchmark.py:HardwareMonitor) at --monitor-interval-ms (default
500ms) -- nvidia-smi is never invoked synchronously inside the timed
inference loop. PyTorch's own CUDA memory counters (torch.cuda.*) and
nvidia-smi's VRAM reading are reported separately; they measure different
things and must not be confused with each other.

This is benchmarking tooling only: it does not retrain SmolVLA, change its
architecture or action-chunk length, or touch rover schemas/interfaces.
RTX results here must never be read as a Jetson performance claim.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import psutil
import yaml

from vla.benchmark import (
    GPU_SAMPLE_FIELDS,
    SYSTEM_SAMPLE_FIELDS,
    HardwareMonitor,
    build_mode_summary,
    capture_cuda_memory,
    classify_spikes,
    ensure_output_dir,
    format_terminal_report,
    mean_peak,
    query_nvidia_smi,
    reset_cuda_peak_stats,
    samples_for_phases,
    summarize_cpu_phase,
    summarize_gpu_phase,
    validate_counts,
    write_csv_rows,
)
from vla.config import load_vla_config, select_device
from vla.environment import _current_git_commit
from vla.policy import reload_policy_for_inference

ALL_PHASES = (
    "baseline", "model_loaded", "select_action_warmup", "select_action",
    "predict_action_chunk_warmup", "predict_action_chunk",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="SmolVLA checkpoint directory (pretrained, smoke, or rover fine-tuned)")
    parser.add_argument("--repo-id", default="lerobot/svla_so100_pickplace", help="LeRobot dataset repo ID providing the fixed example observation")
    parser.add_argument("--dataset-root", type=Path, default=None, help="Optional local LeRobot dataset root")
    parser.add_argument("--mode", choices=["select_action", "predict_action_chunk", "both"], default="both")
    parser.add_argument("--iterations", type=int, default=500, help="Timed iterations per mode")
    parser.add_argument("--warmup", type=int, default=25, help="Untimed warmup iterations per mode")
    parser.add_argument("--sample-index", type=int, default=0, help="Dataset sample reused for every call")
    parser.add_argument("--monitor-interval-ms", type=float, default=500.0, help="Background hardware-sampling interval")
    parser.add_argument("--baseline-seconds", type=float, default=5.0, help="Idle time to sample before loading the model")
    parser.add_argument("--loaded-idle-seconds", type=float, default=5.0, help="Idle time to sample after loading, before inference")
    parser.add_argument("--chunk-spike-threshold-ms", type=float, default=None,
                       help="Explicit select_action() spike threshold; omit to derive one from the latency distribution (see docs/vla.md)")
    parser.add_argument("--label", default=None, help="Free-form run label, e.g. rover_finetuned_orin -- stored in summary.json, no effect on behavior")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "vla" / "benchmarks" / "smolvla_windows")
    return parser.parse_args()


def prepare_batch(sample: dict, device, preprocessor) -> dict:
    """Builds the single fixed batch used for every timed call. Runs once,
    outside any timed section (Task 9) -- no disk/image loading is ever
    inside the inference loop below."""
    batch = {}
    for key, value in sample.items():
        if hasattr(value, "to"):
            batch[key] = value.unsqueeze(0).to(device)
        else:
            batch[key] = [value]
    return preprocessor(batch)


def _is_finite(tensor) -> bool:
    import torch

    return bool(torch.isfinite(tensor).all().item())


def run_timed_calls(call_fn, iterations: int, device, phase: str, monitor: HardwareMonitor):
    """`iterations` timed calls to call_fn(), CUDA-synchronized immediately
    before and after each one (Task 12). Returns (latencies_ms, shapes,
    finite_flags); never includes warmup calls."""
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
            output = call_fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
        shapes.append(tuple(output.shape))
        finite_flags.append(_is_finite(output))
    return latencies_ms, shapes, finite_flags


def main() -> int:
    args = parse_args()

    try:
        validate_counts(args.iterations, args.warmup)
    except ValueError as exc:
        print(f"Invalid arguments: {exc}")
        return 2

    if not args.checkpoint.is_dir():
        print(f"Checkpoint not found: {args.checkpoint}")
        return 2

    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    output_dir = ensure_output_dir(args.output)
    config = load_vla_config()
    device, fallback_reason = select_device(config)

    print("=" * 70)
    print("SmolVLA Benchmark" + (f"  [{args.label}]" if args.label else ""))
    print("=" * 70)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Mode:       {args.mode}")
    print(f"Device:     {device}")
    print(f"Iterations: {args.iterations}   Warmup: {args.warmup}")
    print(f"Output:     {output_dir}")
    if fallback_reason:
        print(f"WARNING: {fallback_reason}")
    if device.type != "cuda":
        print("WARNING: CUDA is not active; these results will not represent real GPU inference.")

    process = psutil.Process()
    monitor = HardwareMonitor(process, interval_ms=args.monitor_interval_ms)
    monitor.start()

    # --- Phase 1: idle baseline, before the model is loaded -----------------
    monitor.set_phase("baseline")
    baseline_process_ram_mb = process.memory_info().rss / (1024 ** 2)
    baseline_gpu = query_nvidia_smi()
    print(f"\nBaseline: process RAM={baseline_process_ram_mb:.1f} MB   VRAM={baseline_gpu.get('gpu_memory_used_mb')} MB")
    time.sleep(args.baseline_seconds)

    # --- Load model -----------------------------------------------------------
    reset_cuda_peak_stats(device)
    print("\nLoading SmolVLA...")
    policy, preprocessor, postprocessor, load_time_s = reload_policy_for_inference(args.checkpoint, device)
    policy.eval()
    num_parameters = sum(p.numel() for p in policy.parameters())

    # --- Phase 2: model loaded, idle ------------------------------------------
    monitor.set_phase("model_loaded")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    process_ram_after_load_mb = process.memory_info().rss / (1024 ** 2)
    gpu_after_load = query_nvidia_smi()
    cuda_after_load = capture_cuda_memory(device)
    print(f"Model load time: {load_time_s:.2f}s   Process RAM={process_ram_after_load_mb:.1f} MB   VRAM={gpu_after_load.get('gpu_memory_used_mb')} MB")
    time.sleep(args.loaded_idle_seconds)

    # --- Fixed dataset sample / batch, prepared once, never timed (Task 9) ---
    dataset = LeRobotDataset(args.repo_id, root=args.dataset_root) if args.dataset_root else LeRobotDataset(args.repo_id)
    if args.sample_index >= len(dataset):
        print(f"Sample index {args.sample_index} out of range for dataset length {len(dataset)}")
        monitor.stop()
        return 2
    sample = dataset[args.sample_index]
    batch = prepare_batch(sample, device, preprocessor)

    summary_sections: dict = {}

    # --- Phase 3: select_action() -- the high-level, possibly-queued interface
    if args.mode in ("select_action", "both"):
        monitor.set_phase("select_action_warmup")
        with torch.inference_mode():
            for _ in range(args.warmup):
                policy.select_action(batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        reset_cuda_peak_stats(device)

        print(f"\nRunning {args.iterations} timed select_action() calls...")
        sa_latencies, sa_shapes, sa_finite = run_timed_calls(
            lambda: policy.select_action(batch), args.iterations, device, "select_action", monitor,
        )
        sa_cuda_memory = capture_cuda_memory(device)
        sa_spikes = classify_spikes(sa_latencies, args.chunk_spike_threshold_ms)
        write_csv_rows(
            [
                {"iteration": i, "latency_ms": lat, "returned_action_shape": str(list(shape)), "returned_action_finite": finite}
                for i, (lat, shape, finite) in enumerate(zip(sa_latencies, sa_shapes, sa_finite))
            ],
            output_dir / "select_action_latency.csv",
            ("iteration", "latency_ms", "returned_action_shape", "returned_action_finite"),
        )
        summary_sections["select_action"] = build_mode_summary(
            sa_latencies, sa_spikes, sa_shapes, sa_finite, extra={"cuda_memory": sa_cuda_memory},
        )
        sa_median_ms = summary_sections["select_action"]["latency_ms"]["median"]
        print(f"  select_action median={sa_median_ms:.2f}ms "
              f"probable chunk events={sa_spikes.probable_chunk_generation_events}/{sa_spikes.total_calls} "
              f"(threshold={sa_spikes.threshold_ms:.2f}ms, {sa_spikes.threshold_method})")

    # --- Phase 4: predict_action_chunk() -- forces real computation every call
    if args.mode in ("predict_action_chunk", "both"):
        monitor.set_phase("predict_action_chunk_warmup")
        with torch.inference_mode():
            for _ in range(args.warmup):
                policy.predict_action_chunk(batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        reset_cuda_peak_stats(device)

        print(f"\nRunning {args.iterations} timed predict_action_chunk() calls...")
        pac_latencies, pac_shapes, pac_finite = run_timed_calls(
            lambda: policy.predict_action_chunk(batch), args.iterations, device, "predict_action_chunk", monitor,
        )
        pac_cuda_memory = capture_cuda_memory(device)
        write_csv_rows(
            [
                {
                    "iteration": i, "latency_ms": lat, "chunk_shape": str(list(shape)),
                    "chunk_length": shape[-2] if len(shape) >= 2 else None,
                    "action_dimension": shape[-1] if len(shape) >= 1 else None,
                    "finite_output": finite,
                }
                for i, (lat, shape, finite) in enumerate(zip(pac_latencies, pac_shapes, pac_finite))
            ],
            output_dir / "predict_action_chunk_latency.csv",
            ("iteration", "latency_ms", "chunk_shape", "chunk_length", "action_dimension", "finite_output"),
        )
        summary_sections["predict_action_chunk"] = build_mode_summary(
            pac_latencies, None, pac_shapes, pac_finite, extra={"cuda_memory": pac_cuda_memory},
        )
        print(f"  predict_action_chunk median={summary_sections['predict_action_chunk']['latency_ms']['median']:.2f}ms")

    monitor.set_phase("done")
    time.sleep(args.monitor_interval_ms / 1000.0 * 1.1)  # let one more background sample land before stopping
    monitor.stop()

    write_csv_rows(monitor.gpu_samples, output_dir / "gpu_samples.csv", GPU_SAMPLE_FIELDS)
    write_csv_rows(monitor.system_samples, output_dir / "system_samples.csv", SYSTEM_SAMPLE_FIELDS)

    peak_process_ram_mb = max(
        [s["process_rss_mb"] for s in monitor.system_samples if s.get("process_rss_mb") is not None],
        default=process_ram_after_load_mb,
    )
    peak_vram_mb = max(
        [s["gpu_memory_used_mb"] for s in monitor.gpu_samples if s.get("gpu_memory_used_mb") is not None],
        default=gpu_after_load.get("gpu_memory_used_mb"),
    )
    cuda_peaks_allocated = [cuda_after_load["cuda_peak_allocated_mb"]] + [
        s["cuda_memory"]["cuda_peak_allocated_mb"] for s in summary_sections.values() if s["cuda_memory"]["cuda_peak_allocated_mb"] is not None
    ]
    cuda_peaks_reserved = [cuda_after_load["cuda_peak_reserved_mb"]] + [
        s["cuda_memory"]["cuda_peak_reserved_mb"] for s in summary_sections.values() if s["cuda_memory"]["cuda_peak_reserved_mb"] is not None
    ]
    cuda_peaks_allocated = [v for v in cuda_peaks_allocated if v is not None]
    cuda_peaks_reserved = [v for v in cuda_peaks_reserved if v is not None]

    inference_phases = tuple(p for p in ("select_action", "predict_action_chunk") if p in summary_sections)
    combined_gpu_rows = samples_for_phases(monitor.gpu_samples, inference_phases)
    combined_system_rows = samples_for_phases(monitor.system_samples, inference_phases)

    summary = {
        "label": args.label,
        "system": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "checkpoint": str(args.checkpoint),
            "git_commit": _current_git_commit(),
        },
        "model": {
            "load_time_s": load_time_s,
            "num_parameters": num_parameters,
        },
        "memory": {
            "process_ram_baseline_mb": baseline_process_ram_mb,
            "process_ram_after_load_mb": process_ram_after_load_mb,
            "peak_process_ram_mb": peak_process_ram_mb,
            "vram_baseline_mb": baseline_gpu.get("gpu_memory_used_mb"),
            "vram_after_load_mb": gpu_after_load.get("gpu_memory_used_mb"),
            "peak_vram_mb": peak_vram_mb,
            "torch_peak_allocated_mb": max(cuda_peaks_allocated) if cuda_peaks_allocated else None,
            "torch_peak_reserved_mb": max(cuda_peaks_reserved) if cuda_peaks_reserved else None,
            "torch_cuda_after_load": cuda_after_load,
        },
        "compute": {
            "select_action_gpu": summarize_gpu_phase(monitor.gpu_samples, "select_action")["util_percent"],
            "predict_action_chunk_gpu": summarize_gpu_phase(monitor.gpu_samples, "predict_action_chunk")["util_percent"],
            "process_cpu": mean_peak(combined_system_rows, "process_cpu_percent"),
            "total_cpu": mean_peak(combined_system_rows, "total_cpu_percent"),
            "gpu_power_w": mean_peak(combined_gpu_rows, "gpu_power_w"),
            "gpu_temperature_c": mean_peak(combined_gpu_rows, "gpu_temperature_c"),
            "by_phase": {
                phase: {"gpu": summarize_gpu_phase(monitor.gpu_samples, phase), "cpu": summarize_cpu_phase(monitor.system_samples, phase)}
                for phase in ALL_PHASES
            },
        },
        **summary_sections,
    }

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (output_dir / "benchmark_config.yaml").write_text(
        yaml.safe_dump({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, sort_keys=False),
        encoding="utf-8",
    )

    report = format_terminal_report(summary)
    print("\n" + report)
    print(f"Output directory: {output_dir}")
    print("  summary.json, select_action_latency.csv, predict_action_chunk_latency.csv,")
    print("  gpu_samples.csv, system_samples.csv, benchmark_config.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
