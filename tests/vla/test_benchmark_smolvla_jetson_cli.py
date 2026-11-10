"""CLI-only tests for scripts/benchmark_smolvla_jetson.py's --precision/
--compare-to-fp32 flags. Loads the script the same way
test_run_rover_vla.py loads scripts/run_rover_vla.py (importlib, from a
file path) and only exercises parse_args() -- none of this requires
CUDA, a Jetson, tegrastats, or a real checkpoint; the real end-to-end run
is covered separately by test_benchmark_jetson_integration.py, marked
jetson_hardware.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

MODULE_PATH = ROOT / "scripts" / "benchmark_smolvla_jetson.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("benchmark_smolvla_jetson_cli_test", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bsj = _load_module()


def _parse(extra_args):
    old_argv = sys.argv
    try:
        sys.argv = ["benchmark_smolvla_jetson.py", "--checkpoint", "x", *extra_args]
        return bsj.parse_args()
    finally:
        sys.argv = old_argv


# =============================================================================
# Required test 4: benchmark CLI default is fp32
# =============================================================================


def test_benchmark_cli_precision_defaults_to_fp32():
    args = _parse([])
    assert args.precision == "fp32"


# =============================================================================
# Required test 5: benchmark CLI accepts fp16
# =============================================================================


def test_benchmark_cli_accepts_precision_fp16():
    args = _parse(["--precision", "fp16"])
    assert args.precision == "fp16"


def test_benchmark_cli_rejects_unsupported_precision():
    import pytest

    with pytest.raises(SystemExit):
        _parse(["--precision", "int8"])


def test_benchmark_cli_compare_to_fp32_defaults_to_false():
    args = _parse([])
    assert args.compare_to_fp32 is False


def test_benchmark_cli_accepts_compare_to_fp32_flag():
    args = _parse(["--compare-to-fp32"])
    assert args.compare_to_fp32 is True


def test_benchmark_cli_noise_seed_defaults_to_42():
    args = _parse([])
    assert args.noise_seed == 42


def test_benchmark_cli_compare_iterations_has_a_default():
    args = _parse([])
    assert args.compare_iterations > 0


# =============================================================================
# torch.compile CLI flags (Part 3)
# =============================================================================


def test_benchmark_cli_compile_defaults_to_false():
    args = _parse([])
    assert args.compile is False


def test_benchmark_cli_accepts_compile_flag():
    args = _parse(["--compile"])
    assert args.compile is True


def test_benchmark_cli_compile_mode_defaults_to_reduce_overhead():
    args = _parse([])
    assert args.compile_mode == "reduce-overhead"


def test_benchmark_cli_accepts_compile_mode_choice():
    args = _parse(["--compile-mode", "max-autotune"])
    assert args.compile_mode == "max-autotune"


def test_benchmark_cli_rejects_unsupported_compile_mode():
    import pytest

    with pytest.raises(SystemExit):
        _parse(["--compile-mode", "bogus"])


def test_benchmark_cli_compare_to_eager_defaults_to_false():
    args = _parse([])
    assert args.compare_to_eager is False


def test_benchmark_cli_accepts_compare_to_eager_flag():
    args = _parse(["--compare-to-eager"])
    assert args.compare_to_eager is True
