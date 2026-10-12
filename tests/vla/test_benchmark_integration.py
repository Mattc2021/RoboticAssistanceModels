"""Real, expensive end-to-end run of scripts/benchmark_smolvla_windows.py
against an actual local SmolVLA checkpoint and the GPU. Requires GPU/
internet/a previously-saved checkpoint -- run explicitly with
`pytest -m vla_integration`. Never runs under the default `pytest`.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.vla_integration

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "benchmark_smolvla_windows.py"


def _find_a_local_checkpoint() -> Path | None:
    """Reuses whatever checkpoint a previous smoke test or training run
    already produced on this machine -- never hard-codes one timestamped
    path, per Task 13."""
    candidates = sorted((ROOT / "outputs" / "vla" / "smoke_tests").glob("*/checkpoint"), reverse=True)
    candidates += sorted((ROOT / "outputs" / "vla" / "training").glob("*/checkpoint"), reverse=True)
    for candidate in candidates:
        if (candidate / "model.safetensors").is_file() or any(candidate.glob("*.safetensors")):
            return candidate
    return None


def _load_script():
    spec = importlib.util.spec_from_file_location("benchmark_smolvla_windows", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmark_runs_both_modes_end_to_end_on_real_hardware(tmp_path):
    checkpoint = _find_a_local_checkpoint()
    if checkpoint is None:
        pytest.skip("no local SmolVLA checkpoint found under outputs/vla/{smoke_tests,training} -- "
                    "run scripts/vla_smoke_test.py --run once first")

    module = _load_script()
    output_dir = tmp_path / "bench_out"

    old_argv = sys.argv
    try:
        sys.argv = [
            "benchmark_smolvla_windows.py",
            "--checkpoint", str(checkpoint),
            "--mode", "both",
            "--iterations", "5",
            "--warmup", "2",
            "--baseline-seconds", "0.5",
            "--loaded-idle-seconds", "0.5",
            "--monitor-interval-ms", "100",
            "--label", "pytest_integration",
            "--output", str(output_dir),
        ]
        exit_code = module.main()
    finally:
        sys.argv = old_argv

    assert exit_code == 0

    for name in ("summary.json", "select_action_latency.csv", "predict_action_chunk_latency.csv",
                 "gpu_samples.csv", "system_samples.csv", "benchmark_config.yaml"):
        assert (output_dir / name).is_file(), f"missing {name}"

    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["label"] == "pytest_integration"
    assert summary["model"]["num_parameters"] > 0
    assert summary["select_action"]["num_calls"] == 5
    assert summary["select_action"]["finite_output_rate"] == 1.0
    assert summary["predict_action_chunk"]["num_calls"] == 5
    assert summary["predict_action_chunk"]["finite_output_rate"] == 1.0
    # predict_action_chunk forces real computation every call and returns a
    # [batch, chunk_size, action_dim] tensor -- distinct from select_action's
    # single-step action, which this assertion pins down.
    assert len(summary["predict_action_chunk"]["output_shape"]) == 3
    assert summary["memory"]["torch_peak_allocated_mb"] is None or summary["memory"]["torch_peak_allocated_mb"] >= 0

    # the background hardware monitor must have produced independent samples
    # without the inference loop ever calling nvidia-smi itself.
    assert len(summary["compute"]["by_phase"]["select_action"]["gpu"]) > 0
