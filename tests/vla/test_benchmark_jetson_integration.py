"""Real, expensive end-to-end run of scripts/benchmark_smolvla_jetson.py on
an actual NVIDIA Jetson with JetPack's tegrastats and a local SmolVLA
checkpoint. Requires real Jetson hardware -- run explicitly with
`pytest -m jetson_hardware`. Never runs under the default `pytest` (see
pyproject.toml's addopts and the jetson_hardware marker registration).

On any machine without tegrastats (every dev machine used so far, which are
Windows/RTX, not Jetson), this test skips with a clear reason rather than
failing -- this is the intended, honest status until the benchmark is
actually run on target hardware.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.jetson_hardware

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "benchmark_smolvla_jetson.py"


def _find_a_local_checkpoint() -> Path | None:
    candidates = sorted((ROOT / "outputs" / "vla" / "smoke_tests").glob("*/checkpoint"), reverse=True)
    candidates += sorted((ROOT / "outputs" / "vla" / "training").glob("*/checkpoint"), reverse=True)
    for candidate in candidates:
        if any(candidate.glob("*.safetensors")):
            return candidate
    return None


def _load_script():
    spec = importlib.util.spec_from_file_location("benchmark_smolvla_jetson", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmark_runs_both_modes_end_to_end_on_real_jetson_hardware(tmp_path):
    sys.path.insert(0, str(ROOT / "src"))
    from vla.benchmark import TegrastatsNotFoundError, require_tegrastats_binary

    try:
        require_tegrastats_binary()
    except TegrastatsNotFoundError as exc:
        pytest.skip(f"not running on a Jetson with tegrastats: {exc}")

    checkpoint = _find_a_local_checkpoint()
    if checkpoint is None:
        pytest.skip("no local SmolVLA checkpoint found under outputs/vla/{smoke_tests,training} -- "
                    "run scripts/vla_smoke_test.py --run once first")

    module = _load_script()
    output_dir = tmp_path / "jetson_bench_out"

    old_argv = sys.argv
    try:
        sys.argv = [
            "benchmark_smolvla_jetson.py",
            "--checkpoint", str(checkpoint),
            "--mode", "both",
            "--iterations", "5",
            "--warmup", "2",
            "--baseline-seconds", "0.5",
            "--loaded-idle-seconds", "0.5",
            "--monitor-interval-ms", "200",
            "--label", "pytest_jetson_integration",
            "--output", str(output_dir),
        ]
        exit_code = module.main()
    finally:
        sys.argv = old_argv

    assert exit_code == 0

    for name in ("summary.json", "select_action_latency.csv", "predict_action_chunk_latency.csv",
                 "jetson_samples.csv", "system_samples.csv", "benchmark_config.yaml"):
        assert (output_dir / name).is_file(), f"missing {name}"

    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["label"] == "pytest_jetson_integration"
    assert summary["inference"]["precision"] == "fp32"
    assert summary["select_action"]["num_calls"] == 5
    assert summary["predict_action_chunk"]["num_calls"] == 5
    assert len(summary["predict_action_chunk"]["output_shape"]) == 3
    # a real tegrastats process must have produced at least some GPU/power samples
    assert any(phase_stats["sample_count"] > 0 for phase_stats in summary["gpu"]["by_phase"].values())
    assert "note" in summary["memory"]  # the unified-memory caveat is always present


def test_benchmark_runs_fp16_with_fp32_comparison_on_real_jetson_hardware(tmp_path):
    """Real FP16 autocast + --compare-to-fp32 end-to-end on actual Jetson CUDA
    hardware. FP16 is NOT made mandatory here -- this test skips (rather than
    fails) on any machine without a CUDA device, same honest-skip convention
    as the base test above skipping without tegrastats."""
    sys.path.insert(0, str(ROOT / "src"))
    from vla.benchmark import TegrastatsNotFoundError, require_tegrastats_binary

    try:
        require_tegrastats_binary()
    except TegrastatsNotFoundError as exc:
        pytest.skip(f"not running on a Jetson with tegrastats: {exc}")

    import torch

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device available -- fp16 autocast requires CUDA")

    checkpoint = _find_a_local_checkpoint()
    if checkpoint is None:
        pytest.skip("no local SmolVLA checkpoint found under outputs/vla/{smoke_tests,training} -- "
                    "run scripts/vla_smoke_test.py --run once first")

    module = _load_script()
    output_dir = tmp_path / "jetson_bench_fp16_out"

    old_argv = sys.argv
    try:
        sys.argv = [
            "benchmark_smolvla_jetson.py",
            "--checkpoint", str(checkpoint),
            "--mode", "predict_action_chunk",
            "--iterations", "5",
            "--warmup", "2",
            "--baseline-seconds", "0.5",
            "--loaded-idle-seconds", "0.5",
            "--monitor-interval-ms", "200",
            "--label", "pytest_jetson_fp16_integration",
            "--output", str(output_dir),
            "--precision", "fp16",
            "--compare-to-fp32",
            "--compare-iterations", "3",
        ]
        exit_code = module.main()
    finally:
        sys.argv = old_argv

    assert exit_code == 0
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["inference"]["precision"] == "fp16"
    assert summary["predict_action_chunk"]["num_calls"] == 5
    comparison = summary["precision_comparison"]
    assert comparison["num_comparisons"] == 3
    # differences only -- no pass/fail threshold is asserted here, same as the task spec


def test_benchmark_runs_fp16_with_torch_compile_on_real_jetson_hardware(tmp_path):
    """Real FP16 + torch.compile (predict_action_chunk mode) + --compare-to-eager
    end-to-end on actual Jetson CUDA hardware. Not made part of ordinary pytest --
    gated by the jetson_hardware marker exactly like the rest of this file, and
    skips cleanly (rather than failing) without tegrastats/CUDA/a local checkpoint,
    same honest-skip convention as the two tests above. This is the manually
    runnable compiled-benchmark path (Part 14) -- compiled Jetson execution is
    never exercised under a default `pytest` invocation."""
    sys.path.insert(0, str(ROOT / "src"))
    from vla.benchmark import TegrastatsNotFoundError, require_tegrastats_binary

    try:
        require_tegrastats_binary()
    except TegrastatsNotFoundError as exc:
        pytest.skip(f"not running on a Jetson with tegrastats: {exc}")

    import torch

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device available -- fp16 autocast/torch.compile requires CUDA")

    checkpoint = _find_a_local_checkpoint()
    if checkpoint is None:
        pytest.skip("no local SmolVLA checkpoint found under outputs/vla/{smoke_tests,training} -- "
                    "run scripts/vla_smoke_test.py --run once first")

    module = _load_script()
    output_dir = tmp_path / "jetson_bench_compile_out"

    old_argv = sys.argv
    try:
        sys.argv = [
            "benchmark_smolvla_jetson.py",
            "--checkpoint", str(checkpoint),
            "--mode", "predict_action_chunk",
            "--iterations", "5",
            "--warmup", "2",
            "--baseline-seconds", "0.5",
            "--loaded-idle-seconds", "0.5",
            "--monitor-interval-ms", "200",
            "--label", "pytest_jetson_compile_integration",
            "--output", str(output_dir),
            "--precision", "fp16",
            "--compile",
            "--compile-mode", "reduce-overhead",
            "--compare-to-eager",
            "--compare-iterations", "3",
        ]
        exit_code = module.main()
    finally:
        sys.argv = old_argv

    assert exit_code == 0
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["inference"]["precision"] == "fp16"
    assert summary["inference"]["compiled"] is True
    assert summary["inference"]["compile_mode"] == "reduce-overhead"
    assert summary["inference"]["first_compiled_call_ms"] is not None
    assert summary["predict_action_chunk"]["num_calls"] == 5
    compile_comparison = summary["compile_comparison"]
    assert compile_comparison["num_comparisons"] == 3
    # differences only -- no pass/fail threshold is asserted here, same as the task spec
