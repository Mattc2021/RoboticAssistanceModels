"""SmolVLA hardware benchmark for NVIDIA Jetson Orin Nano (Linux/JetPack).

Mirrors scripts/benchmark_smolvla_windows.py's CLI and measures the same
two interfaces separately -- select_action() (mostly cached/queued) and
predict_action_chunk() (forces a real model computation every call) -- but
uses tegrastats, not nvidia-smi, since Jetson has neither nvidia-smi nor a
discrete GPU/VRAM. See the "Unified memory" note below.

    python scripts/benchmark_smolvla_jetson.py \\
        --checkpoint <checkpoint> --mode both \\
        --iterations 500 --warmup 25 --monitor-interval-ms 500 \\
        --output outputs/vla/benchmarks/smolvla_orin_nano

Unified memory: Jetson has one shared physical memory pool for CPU and GPU.
There is no separate "VRAM used" to report, and this script never invents
one. System RAM (baseline/after-load/peak) and PyTorch's own CUDA
allocator counters (torch.cuda.memory_allocated/reserved) are reported
side by side instead -- the CUDA figures are a diagnostic *subset* of that
same RAM, not additional memory on top of it.

This is inference/deployment benchmarking tooling only: it does not train
or fine-tune SmolVLA, change its architecture or action-chunk length, or
touch any rover schema or interface. It is also read-only with respect to
Jetson hardware configuration -- it never changes nvpmodel mode,
jetson_clocks, fan settings, thermal configuration, CPU governor, GPU
clocks, or swap, and never touches ROS, motors, or cameras.
"""
from __future__ import annotations

import argparse
import json
import platform
import socket
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import psutil
import yaml

from vla.benchmark import (
    BENCHMARK_PHASES,
    JETSON_SAMPLE_FIELDS,
    SYSTEM_SAMPLE_FIELDS,
    HardwareMonitor,
    TegrastatsMonitor,
    TegrastatsNotFoundError,
    build_mode_summary,
    capture_cuda_memory,
    classify_spikes,
    cudnn_version_string,
    ensure_output_dir,
    format_jetson_terminal_report,
    jetpack_l4t_version,
    jetson_clocks_status,
    mean_peak,
    prepare_batch,
    read_nvpmodel_mode,
    require_tegrastats_binary,
    reset_cuda_peak_stats,
    run_timed_calls,
    samples_for_phases,
    summarize_jetson_cpu_phase,
    summarize_jetson_gpu_phase,
    summarize_jetson_power_phase,
    summarize_jetson_temperature_phase,
    time_single_call,
    validate_checkpoint_sample_compatibility,
    validate_counts,
    write_csv_rows,
)
from vla.config import load_vla_config, select_device
from vla.environment import _current_git_commit
from vla.evaluation import generate_fixed_noise
from vla.inference import (
    SUPPORTED_COMPILE_MODES,
    SUPPORTED_PRECISIONS,
    aggregate_action_comparisons,
    aggregate_precision_comparisons,
    build_inference_metadata,
    collect_dynamo_graph_break_diagnostics,
    compare_action_pair,
    compare_precision_actions,
    compile_policy_for_inference,
    inference_context,
)
from vla.policy import reload_policy_for_inference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="SmolVLA checkpoint directory (pretrained, smoke, or rover fine-tuned)")
    parser.add_argument("--repo-id", default="lerobot/svla_so100_pickplace", help="LeRobot dataset repo ID providing the fixed example observation")
    parser.add_argument("--dataset-root", type=Path, default=None, help="Optional local LeRobot dataset root")
    parser.add_argument("--mode", choices=["select_action", "predict_action_chunk", "both"], default="both")
    parser.add_argument("--iterations", type=int, default=500, help="Timed iterations per mode")
    parser.add_argument("--warmup", type=int, default=25, help="Untimed warmup iterations per mode")
    parser.add_argument("--sample-index", type=int, default=0, help="Dataset sample reused for every call")
    parser.add_argument("--monitor-interval-ms", type=float, default=500.0, help="tegrastats/psutil sampling interval")
    parser.add_argument("--baseline-seconds", type=float, default=5.0, help="Idle time to sample before loading the model")
    parser.add_argument("--loaded-idle-seconds", type=float, default=5.0, help="Idle time to sample after loading, before inference")
    parser.add_argument("--chunk-spike-threshold-ms", type=float, default=None,
                       help="Explicit select_action() spike threshold; omit to derive one from the latency distribution")
    parser.add_argument("--label", default=None, help="Free-form run label, e.g. rover_finetuned_orin -- stored in summary.json, no effect on behavior")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "vla" / "benchmarks" / "smolvla_jetson")
    parser.add_argument("--tegrastats-path", default=None, help="Explicit tegrastats binary path, overriding discovery")
    parser.add_argument("--precision", choices=list(SUPPORTED_PRECISIONS), default="fp32",
                       help="Inference precision for select_action/predict_action_chunk. fp32 (default) is a "
                            "true no-op; fp16 wraps each call in CUDA autocast -- the checkpoint's own weights "
                            "and the training/dataset/action schema are never touched by this flag.")
    parser.add_argument("--compare-to-fp32", action="store_true",
                       help="Additionally run an FP32-vs-FP16 output-equivalence comparison on the SAME "
                            "checkpoint/sample/fixed-noise and record the differences in summary.json. "
                            "Reports differences only -- no pass/fail threshold is applied.")
    parser.add_argument("--compare-iterations", type=int, default=5,
                       help="Number of FP32-vs-FP16 comparison calls when --compare-to-fp32 is set")
    parser.add_argument("--noise-seed", type=int, default=42,
                       help="Base seed for the fixed noise used by --compare-to-fp32/--compare-to-eager "
                            "(both compared modes must receive identical initial noise for a meaningful comparison)")
    parser.add_argument("--compile", action="store_true",
                       help="Wrap VLAFlowMatching.denoise_step (the per-ODE-step transformer forward used by "
                            "predict_action_chunk()/select_action()) in torch.compile(...). Never calls "
                            "policy.half() or recompiles/retrains anything -- same checkpoint weights, same "
                            "chunk_size/n_action_steps/num_steps as eager. Disabled by default.")
    parser.add_argument("--compile-mode", choices=list(SUPPORTED_COMPILE_MODES), default="reduce-overhead",
                       help="torch.compile's own mode argument, only used when --compile is set")
    parser.add_argument("--compare-to-eager", action="store_true",
                       help="Additionally run an FP16-eager-vs-FP16-compiled output-equivalence comparison "
                            "(requires --compile) on the SAME checkpoint/sample/fixed-noise, using a SEPARATE "
                            "freshly-loaded policy instance per side so SmolVLA's internal action queue/cache "
                            "state cannot leak between the two runs. Reports differences only -- no pass/fail "
                            "threshold is applied.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        validate_counts(args.iterations, args.warmup)
    except ValueError as exc:
        print(f"Invalid arguments: {exc}")
        return 2

    if args.compare_to_eager and not args.compile:
        print("Invalid arguments: --compare-to-eager requires --compile (there is nothing compiled to compare "
              "eager inference against otherwise)")
        return 2

    if not args.checkpoint.is_dir():
        print(f"Checkpoint not found: {args.checkpoint}")
        return 2

    try:
        tegrastats_path = require_tegrastats_binary(args.tegrastats_path)
    except TegrastatsNotFoundError as exc:
        print(f"CONFIGURATION ERROR: {exc}")
        return 2

    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    output_dir = ensure_output_dir(args.output)
    config = load_vla_config()
    device, fallback_reason = select_device(config)

    nvpmodel_mode = read_nvpmodel_mode()
    jetson_clocks = jetson_clocks_status()

    print("=" * 70)
    print("SmolVLA Jetson Benchmark" + (f"  [{args.label}]" if args.label else ""))
    print("=" * 70)
    print(f"Checkpoint:      {args.checkpoint}")
    print(f"Mode:            {args.mode}")
    print(f"Precision:       {args.precision}")
    print(f"torch.compile:   {'enabled' if args.compile else 'disabled'}")
    if args.compile:
        print(f"compile mode:    {args.compile_mode}")
    print(f"Device:          {device}")
    print(f"tegrastats:      {tegrastats_path}")
    print(f"nvpmodel mode:   {nvpmodel_mode or 'unknown (nvpmodel not available)'}")
    print(f"jetson_clocks:   {jetson_clocks or 'unknown'}")
    print(f"Iterations:      {args.iterations}   Warmup: {args.warmup}")
    print(f"Output:          {output_dir}")
    if fallback_reason:
        print(f"WARNING: {fallback_reason}")
    if device.type != "cuda":
        print("WARNING: CUDA is not active; these results will not represent real GPU inference.")

    process = psutil.Process()
    # GPU/power/temperature come from TegrastatsMonitor below -- this
    # HardwareMonitor is used only for its psutil (process/system CPU+RAM)
    # side, so Jetson never spawns a (nonexistent) nvidia-smi process.
    system_monitor = HardwareMonitor(process, interval_ms=args.monitor_interval_ms, sample_gpu=False)
    tegra_monitor = TegrastatsMonitor(tegrastats_path, interval_ms=args.monitor_interval_ms)
    system_monitor.start()
    tegra_monitor.start()

    try:
        return _run(args, device, torch, LeRobotDataset, output_dir, process, system_monitor, tegra_monitor,
                    nvpmodel_mode, jetson_clocks)
    finally:
        # Cleanup must happen even if the benchmark above raises (Task 4).
        system_monitor.set_phase("done")
        tegra_monitor.set_phase("done")
        time.sleep(args.monitor_interval_ms / 1000.0 * 1.1)
        system_monitor.stop()
        tegra_monitor.stop()


def _run(args, device, torch, LeRobotDataset, output_dir, process, system_monitor, tegra_monitor,
         nvpmodel_mode, jetson_clocks) -> int:
    def set_phase(phase: str) -> None:
        system_monitor.set_phase(phase)
        tegra_monitor.set_phase(phase)

    # --- Phase 1: idle baseline, before the model is loaded -----------------
    set_phase("baseline")
    baseline_system_ram_mb = psutil.virtual_memory().used / (1024 ** 2)
    baseline_process_rss_mb = process.memory_info().rss / (1024 ** 2)
    print(f"\nBaseline: system RAM={baseline_system_ram_mb:.1f} MB   process RSS={baseline_process_rss_mb:.1f} MB")
    time.sleep(args.baseline_seconds)

    # --- Load model -----------------------------------------------------------
    # "model_loading" is its own phase, set BEFORE the load starts, so this
    # (potentially long, on an Orin Nano) load is never counted as baseline
    # idle time (Task 16).
    set_phase("model_loading")
    reset_cuda_peak_stats(device)
    print("\nLoading SmolVLA...")
    policy, preprocessor, postprocessor, load_time_s = reload_policy_for_inference(args.checkpoint, device)
    policy.eval()
    num_parameters = sum(p.numel() for p in policy.parameters())

    # --- Phase 2: model loaded, idle ------------------------------------------
    set_phase("model_loaded")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    system_ram_after_load_mb = psutil.virtual_memory().used / (1024 ** 2)
    process_rss_after_load_mb = process.memory_info().rss / (1024 ** 2)
    cuda_after_load = capture_cuda_memory(device)
    print(f"Model load time: {load_time_s:.2f}s   System RAM={system_ram_after_load_mb:.1f} MB   "
          f"Process RSS={process_rss_after_load_mb:.1f} MB")
    time.sleep(args.loaded_idle_seconds)

    # --- Fixed dataset sample / batch, prepared once, never timed (Task 10) ---
    dataset = LeRobotDataset(args.repo_id, root=args.dataset_root) if args.dataset_root else LeRobotDataset(args.repo_id)
    if args.sample_index >= len(dataset):
        print(f"Sample index {args.sample_index} out of range for dataset length {len(dataset)}")
        return 2
    sample = dataset[args.sample_index]
    try:
        validate_checkpoint_sample_compatibility(policy.config, sample)
    except ValueError as exc:
        print(f"\nCOMPATIBILITY ERROR: {exc}")
        return 2
    batch = prepare_batch(sample, device, preprocessor)

    # --- Optional torch.compile setup (Part 1/2/7/8) --------------------------
    # Wraps VLAFlowMatching.denoise_step (see vla.inference.DENOISE_STEP_COMPILE_TARGET)
    # in torch.compile BEFORE any warmup/timed call -- this only WRAPS the target; it
    # never invokes it, so compile_setup_time_s below is just the (fast) wrap itself,
    # never the real graph compilation cost (that happens on the first real call, timed
    # separately immediately below).
    compile_requested = args.compile
    compiled_flag = False
    compile_setup_time_s = None
    first_compiled_call_ms = None
    compile_target = None
    compile_succeeded = None
    graph_break_diagnostics = None

    if compile_requested:
        try:
            compile_result = compile_policy_for_inference(policy, enabled=True, mode=args.compile_mode)
        except ValueError as exc:
            print(f"\nCOMPILE CONFIGURATION ERROR: {exc}")
            return 2
        policy = compile_result.policy
        compiled_flag = compile_result.compiled
        compile_setup_time_s = compile_result.compile_setup_time_s
        compile_target = compile_result.compile_target
        print(f"\ntorch.compile wrap time: {compile_setup_time_s:.6f}s (wrap only -- real graph "
              "compilation, if any, happens on the first real call, measured next)")
        print(f"Compile target: {compile_target}")

        set_phase("compile_first_call")
        print("Running the first compiled predict_action_chunk() call -- this call may include real "
              "torch.compile graph compilation and is measured SEPARATELY, never included in the "
              "steady-state benchmark latency below...")
        try:
            _, first_compiled_call_ms = time_single_call(lambda: policy.predict_action_chunk(batch), device)
        except Exception as exc:  # noqa: BLE001 -- a compile failure must fail this run clearly, never
            # silently fall back to eager while still labelling the result "compiled" (Part 8).
            compile_succeeded = False
            print(f"\nCOMPILE ERROR: the first compiled predict_action_chunk() call failed: {exc}")
            print("Refusing to silently fall back to eager and report results as compiled -- failing "
                  "this run clearly instead. Rerun without --compile for an eager-mode benchmark.")
            return 3
        compile_succeeded = True
        graph_break_diagnostics = collect_dynamo_graph_break_diagnostics()
        print(f"  first compiled call: {first_compiled_call_ms:.2f}ms")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        reset_cuda_peak_stats(device)

    summary_sections: dict = {}

    class _PhaseMonitor:
        """Adapts the (system_monitor, tegra_monitor) pair to the single
        `.set_phase()` interface run_timed_calls() expects -- reused
        unchanged from src/vla/benchmark.py."""

        @staticmethod
        def set_phase(phase: str) -> None:
            set_phase(phase)

    phase_monitor = _PhaseMonitor()

    # --- Phase 3: select_action() -- the high-level, possibly-queued interface
    if args.mode in ("select_action", "both"):
        set_phase("select_action_warmup")
        with torch.inference_mode():
            with inference_context(device, args.precision):
                for _ in range(args.warmup):
                    policy.select_action(batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        reset_cuda_peak_stats(device)

        print(f"\nRunning {args.iterations} timed select_action() calls...")
        sa_latencies, sa_shapes, sa_finite = run_timed_calls(
            lambda: policy.select_action(batch), args.iterations, device, "select_action", phase_monitor,
            precision=args.precision,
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
        set_phase("predict_action_chunk_warmup")
        with torch.inference_mode():
            with inference_context(device, args.precision):
                for _ in range(args.warmup):
                    policy.predict_action_chunk(batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        reset_cuda_peak_stats(device)

        print(f"\nRunning {args.iterations} timed predict_action_chunk() calls...")
        pac_latencies, pac_shapes, pac_finite = run_timed_calls(
            lambda: policy.predict_action_chunk(batch), args.iterations, device, "predict_action_chunk", phase_monitor,
            precision=args.precision,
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

    # --- Optional Phase: FP32-vs-FP16 output-equivalence comparison (Part 4/5) ---
    # Always exercises BOTH precisions on the SAME checkpoint/sample, regardless of
    # --precision, since the point is to measure the gap, not to repeat the main run.
    precision_comparison_summary: Optional[dict] = None
    if args.compare_to_fp32:
        set_phase("precision_comparison")
        print(f"\nRunning {args.compare_iterations} FP32-vs-FP16 comparison calls "
              f"(noise seed base={args.noise_seed})...")
        comparison_records = []
        for i in range(args.compare_iterations):
            seed = args.noise_seed + i
            noise = generate_fixed_noise(1, policy.config.chunk_size, policy.config.max_action_dim, device, seed)
            with torch.inference_mode():
                with inference_context(device, "fp32"):
                    fp32_chunk = policy.predict_action_chunk(batch, noise=noise)
            with torch.inference_mode():
                with inference_context(device, "fp16"):
                    fp16_chunk = policy.predict_action_chunk(batch, noise=noise)
            # Compared in raw model-space (before postprocessor/unnormalization) -- a fixed
            # linear unnormalization would not change which precision mode diverges from the
            # other, and this avoids assuming postprocessor() accepts an unbatched slice.
            fp32_action = fp32_chunk[:, 0, :].detach().cpu().numpy()[0].tolist()
            fp16_action = fp16_chunk[:, 0, :].detach().cpu().numpy()[0].tolist()
            comparison_records.append(compare_precision_actions(fp32_action, fp16_action))
        precision_comparison_summary = aggregate_precision_comparisons(comparison_records)
        print(f"  mean_abs_action_diff={precision_comparison_summary['mean_abs_action_diff']} "
              f"max_abs_action_diff={precision_comparison_summary['max_abs_action_diff']} "
              f"finite_output_agreement_rate={precision_comparison_summary['finite_output_agreement_rate']}")

    # --- Optional Phase: FP16-eager-vs-FP16-compiled output-equivalence comparison (Part 5/6) ---
    # Uses a SEPARATE, freshly-loaded policy instance per side (rather than toggling the SAME
    # instance's denoise_step back and forth) specifically so SmolVLA's internal action queue/cache
    # state (self._queues, populated by predict_action_chunk() on every call) cannot leak between the
    # eager and compiled runs -- Part 6's requirement, satisfied without needing to assume anything
    # about the queue's maxlen/behavior.
    compile_comparison_summary: Optional[dict] = None
    if args.compare_to_eager:
        set_phase("compile_vs_eager_comparison")
        print(f"\nRunning {args.compare_iterations} FP16-eager-vs-FP16-compiled comparison calls "
              f"(noise seed base={args.noise_seed})...")
        print("  Loading a second, separate policy instance from the same checkpoint for this "
              "comparison -- avoids any risk of the action queue/cache leaking between runs.")
        eager_policy, eager_preprocessor, _, _ = reload_policy_for_inference(args.checkpoint, device)
        eager_policy.eval()
        compiled_policy, compiled_preprocessor, _, _ = reload_policy_for_inference(args.checkpoint, device)
        compiled_policy.eval()
        try:
            compile_result_2 = compile_policy_for_inference(compiled_policy, enabled=True, mode=args.compile_mode)
        except ValueError as exc:
            print(f"\nCOMPILE CONFIGURATION ERROR: {exc}")
            return 2
        compiled_policy = compile_result_2.policy

        eager_batch = prepare_batch(sample, device, eager_preprocessor)
        compiled_batch = prepare_batch(sample, device, compiled_preprocessor)

        compile_comparison_records = []
        for i in range(args.compare_iterations):
            seed = args.noise_seed + i
            noise = generate_fixed_noise(1, eager_policy.config.chunk_size, eager_policy.config.max_action_dim, device, seed)
            with torch.inference_mode():
                with inference_context(device, "fp16"):
                    eager_chunk = eager_policy.predict_action_chunk(eager_batch, noise=noise)
            try:
                with torch.inference_mode():
                    with inference_context(device, "fp16"):
                        compiled_chunk = compiled_policy.predict_action_chunk(compiled_batch, noise=noise)
            except Exception as exc:  # noqa: BLE001 -- same "fail clearly, never mislabel" rule as above.
                print(f"\nCOMPILE ERROR during --compare-to-eager (iteration {i}): {exc}")
                print("Refusing to silently fall back to eager and report results as compiled.")
                return 3
            eager_action = eager_chunk[:, 0, :].detach().cpu().numpy()[0].tolist()
            compiled_action = compiled_chunk[:, 0, :].detach().cpu().numpy()[0].tolist()
            compile_comparison_records.append(compare_action_pair(eager_action, compiled_action))
        compile_comparison_summary = aggregate_action_comparisons(compile_comparison_records)
        print(f"  mean_abs_action_diff={compile_comparison_summary['mean_abs_action_diff']} "
              f"max_abs_action_diff={compile_comparison_summary['max_abs_action_diff']} "
              f"finite_output_agreement_rate={compile_comparison_summary['finite_output_agreement_rate']}")

    set_phase("done")
    time.sleep(args.monitor_interval_ms / 1000.0 * 1.1)  # let one more background sample land

    write_csv_rows(tegra_monitor.samples, output_dir / "jetson_samples.csv", JETSON_SAMPLE_FIELDS)
    write_csv_rows(system_monitor.system_samples, output_dir / "system_samples.csv", SYSTEM_SAMPLE_FIELDS)

    peak_system_ram_mb = max(
        [s["system_ram_used_mb"] for s in system_monitor.system_samples if s.get("system_ram_used_mb") is not None],
        default=system_ram_after_load_mb,
    )
    peak_process_rss_mb = max(
        [s["process_rss_mb"] for s in system_monitor.system_samples if s.get("process_rss_mb") is not None],
        default=process_rss_after_load_mb,
    )

    inference_phases = tuple(p for p in ("select_action", "predict_action_chunk") if p in summary_sections)
    combined_jetson_rows = samples_for_phases(tegra_monitor.samples, inference_phases)
    combined_system_rows = samples_for_phases(system_monitor.system_samples, inference_phases)

    total_ram_mb = None
    if tegra_monitor.samples:
        total_ram_mb = next((s.get("ram_total_mb") for s in tegra_monitor.samples if s.get("ram_total_mb") is not None), None)

    summary = {
        "label": args.label,
        "inference": build_inference_metadata(
            args.precision,
            compile_requested=compile_requested,
            compiled=compiled_flag,
            compile_mode=args.compile_mode if compile_requested else None,
            compile_target=compile_target,
            compile_setup_time_s=compile_setup_time_s,
            first_compiled_call_ms=first_compiled_call_ms,
            compile_succeeded=compile_succeeded,
            graph_break_diagnostics=graph_break_diagnostics,
        ),
        "platform": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "hostname": socket.gethostname(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cudnn_version": cudnn_version_string(),
            "jetpack_l4t_version": jetpack_l4t_version(),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "total_ram_mb": total_ram_mb,
            "nvpmodel_mode": nvpmodel_mode,
            "jetson_clocks": jetson_clocks,
            "checkpoint": str(args.checkpoint),
            "git_commit": _current_git_commit(),
        },
        "model": {
            "load_time_s": load_time_s,
            "num_parameters": num_parameters,
        },
        "memory": {
            "note": (
                "Jetson RAM and CUDA allocations share the physical memory pool. "
                "cuda_* values below are a diagnostic subset of system RAM, not additional memory on top of it. "
                "There is no discrete VRAM on this platform, so none is reported."
            ),
            "baseline_system_ram_mb": baseline_system_ram_mb,
            "system_ram_after_model_load_mb": system_ram_after_load_mb,
            "peak_system_ram_mb": peak_system_ram_mb,
            "baseline_process_rss_mb": baseline_process_rss_mb,
            "process_rss_after_model_load_mb": process_rss_after_load_mb,
            "peak_process_rss_mb": peak_process_rss_mb,
            "cuda_after_load": cuda_after_load,
            "cuda_select_action_peak": (summary_sections.get("select_action") or {}).get("cuda_memory"),
            "cuda_predict_action_chunk_peak": (summary_sections.get("predict_action_chunk") or {}).get("cuda_memory"),
        },
        "cpu": {
            "process_cpu_percent": mean_peak(combined_system_rows, "process_cpu_percent"),
            "total_cpu_percent": mean_peak(combined_system_rows, "total_cpu_percent"),
            "tegrastats_mean_util_percent": mean_peak(combined_jetson_rows, "cpu_mean_util_percent"),
            "tegrastats_peak_core_util_percent": mean_peak(combined_jetson_rows, "cpu_peak_core_util_percent"),
            "by_phase": {
                phase: summarize_jetson_cpu_phase(tegra_monitor.samples, system_monitor.system_samples, phase)
                for phase in BENCHMARK_PHASES
            },
        },
        "gpu": {
            "util_percent": mean_peak(combined_jetson_rows, "gpu_util_percent"),
            "emc_util_percent": mean_peak(combined_jetson_rows, "emc_util_percent"),
            "by_phase": {phase: summarize_jetson_gpu_phase(tegra_monitor.samples, phase) for phase in BENCHMARK_PHASES},
        },
        "power": {
            "unit": "milliwatts",
            "vdd_in_mw": mean_peak(combined_jetson_rows, "power_vdd_in_mw"),
            "vdd_in_average_mw": mean_peak(combined_jetson_rows, "power_vdd_in_average_mw"),
            "by_phase": {phase: summarize_jetson_power_phase(tegra_monitor.samples, phase) for phase in BENCHMARK_PHASES},
        },
        "temperatures": {
            "cpu_temp_c": mean_peak(combined_jetson_rows, "cpu_temp_c"),
            "gpu_temp_c": mean_peak(combined_jetson_rows, "gpu_temp_c"),
            "soc_temp_c": mean_peak(combined_jetson_rows, "soc_temp_c"),
            "by_phase": {phase: summarize_jetson_temperature_phase(tegra_monitor.samples, phase) for phase in BENCHMARK_PHASES},
        },
        **summary_sections,
    }
    if precision_comparison_summary is not None:
        summary["precision_comparison"] = precision_comparison_summary
    if compile_comparison_summary is not None:
        summary["compile_comparison"] = compile_comparison_summary

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (output_dir / "benchmark_config.yaml").write_text(
        yaml.safe_dump({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, sort_keys=False),
        encoding="utf-8",
    )

    report = format_jetson_terminal_report(summary)
    print("\n" + report)
    print(f"Output directory: {output_dir}")
    print("  summary.json, select_action_latency.csv, predict_action_chunk_latency.csv,")
    print("  jetson_samples.csv, system_samples.csv, benchmark_config.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
