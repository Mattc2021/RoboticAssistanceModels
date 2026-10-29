"""Tests for scripts/compare_optimizer_presets.py's pure dict-diff logic --
no GPU/lerobot model construction required."""
import importlib.util
import sys
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "compare_optimizer_presets.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("compare_optimizer_presets", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


cop = _load_module()


def test_compare_presets_detects_real_differences():
    smolvla_values = {
        "lr": 1e-4, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 1e-10, "grad_clip_norm": 10,
        "scheduler": {"type": "CosineDecayWithWarmupSchedulerConfig", "peak_lr": 1e-4,
                      "decay_lr": 2.5e-6, "num_warmup_steps": 1000, "num_decay_steps": 30000},
    }
    differences = cop.compare_presets(smolvla_values)
    assert differences["betas"]["differs"] is True
    assert differences["weight_decay"]["differs"] is True
    assert differences["grad_clip_norm"]["differs"] is True
    assert differences["scheduler"]["differs"] is True
    assert differences["eps"]["differs"] is False  # both 1e-8


def test_compare_presets_no_differences_when_identical():
    legacy = dict(cop.LEGACY_OPTIMIZER)
    legacy["lr"] = "x"
    smolvla_values = {**legacy, "lr": 1e-4}
    differences = cop.compare_presets(smolvla_values, legacy_values=legacy)
    assert differences["betas"]["differs"] is False
    assert differences["weight_decay"]["differs"] is False
    assert differences["grad_clip_norm"]["differs"] is False
    assert differences["scheduler"]["differs"] is False
