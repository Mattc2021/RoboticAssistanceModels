"""Diagnostic from the continuous-action SmolVLA fitting investigation (docs/devlog.md): compare
the rover's own ("legacy") optimizer construction in src/vla/training.py's
train() against SmolVLAConfig.get_optimizer_preset()/get_scheduler_preset().

Source-code comparison, not a training run -- no GPU required. Reads
SmolVLAConfig's real current values via its own preset methods (never
hardcoded), so this stays correct across a future lerobot upgrade. Does not
change production training: train()'s default optimizer_preset="legacy" is
untouched by this script.

Usage:
    python scripts/compare_optimizer_presets.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# torch.optim.AdamW's own defaults -- what src/vla/training.py's train() has always
# constructed when optimizer_preset="legacy" (the default): plain
# torch.optim.AdamW(policy.parameters(), lr=config.learning_rate), everything else unset.
LEGACY_OPTIMIZER = {
    "lr": "config.learning_rate (CLI --learning-rate, e.g. 1e-5 in all real runs so far)",
    "betas": (0.9, 0.999),
    "eps": 1e-8,
    "weight_decay": 0.01,
    "grad_clip_norm": None,
    "scheduler": None,
}


def smolvla_preset_values(smolvla_config_cls=None) -> dict:
    if smolvla_config_cls is None:
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

        smolvla_config_cls = SmolVLAConfig
    cfg = smolvla_config_cls()
    optimizer_preset = cfg.get_optimizer_preset()
    scheduler_preset = cfg.get_scheduler_preset()
    return {
        "lr": optimizer_preset.lr,
        "betas": tuple(optimizer_preset.betas),
        "eps": optimizer_preset.eps,
        "weight_decay": optimizer_preset.weight_decay,
        "grad_clip_norm": optimizer_preset.grad_clip_norm,
        "scheduler": {
            "type": type(scheduler_preset).__name__,
            "peak_lr": scheduler_preset.peak_lr,
            "decay_lr": scheduler_preset.decay_lr,
            "num_warmup_steps": scheduler_preset.num_warmup_steps,
            "num_decay_steps": scheduler_preset.num_decay_steps,
        },
    }


def compare_presets(smolvla_values: dict, legacy_values: dict = LEGACY_OPTIMIZER) -> dict:
    """Pure dict diff -- no GPU/model dependency, directly testable."""
    differences = {}
    for field in ("betas", "eps", "weight_decay", "grad_clip_norm"):
        legacy_v = legacy_values[field]
        smolvla_v = smolvla_values[field]
        differences[field] = {"legacy": legacy_v, "smolvla": smolvla_v, "differs": legacy_v != smolvla_v}
    differences["lr"] = {
        "legacy": legacy_values["lr"],
        "smolvla_default": smolvla_values["lr"],
        "note": "rover training always uses its own --learning-rate, never SmolVLA's preset lr directly",
    }
    differences["scheduler"] = {
        "legacy": legacy_values["scheduler"],
        "smolvla": smolvla_values["scheduler"],
        "differs": legacy_values["scheduler"] != smolvla_values["scheduler"],
    }
    return differences


def main() -> int:
    smolvla_values = smolvla_preset_values()
    differences = compare_presets(smolvla_values)
    print("Optimizer/scheduler preset comparison (rover 'legacy' vs SmolVLAConfig's own preset):\n")
    for field, d in differences.items():
        print(f"  {field}: {d}")

    output_dir = ROOT / "outputs" / "vla" / "analysis" / "optimizer_preset_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(json.dumps(differences, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\nWrote: {output_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
