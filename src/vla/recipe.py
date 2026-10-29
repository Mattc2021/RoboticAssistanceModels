"""Canonical, frozen TRAINING-HYPERPARAMETER recipe for the continuous
`[linear_velocity_mps, angular_velocity_radps]` rover policy (Part 5 of the
continuous-action SmolVLA deployment-path investigation) -- a single place
to look when launching a production run, instead of re-deriving the
known-good hyperparameters from scattered memorization-experiment notes
(docs/vla.md / the project CLAUDE.md's day-by-day log).

This does NOT duplicate the rover's input/output CONTRACT (cameras, state
fields, action fields, normalization, safety bounds) -- that already lives
in configs/vla.physical_rover.yaml and is loaded via
vla.config.load_vla_config(). This module only captures TRAINING
hyperparameters (chunk_size, n_action_steps, lr, optimizer preset, the two
masking fixes, inference ODE step count) and points at that contract file
by path rather than re-stating its fields as a second, driftable source of
truth.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_RECIPE_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "vla" / "physical_rover_continuous.yaml"
)

# configs/vla/physical_rover_continuous.yaml's `training.optimizer` is spelled out as this
# human-readable label; TrainingConfig.optimizer_preset's own enum (see src/vla/training.py)
# is "legacy"/"smolvla". Mapping kept explicit (never implicit string equality) so a typo in
# the YAML fails loudly instead of silently falling back to "legacy".
_OPTIMIZER_LABEL_TO_PRESET = {"smolvla_preset": "smolvla"}


@dataclass(frozen=True)
class TrainingRecipe:
    chunk_size: int
    n_action_steps: int
    learning_rate: float
    optimizer_preset: str  # TrainingConfig.optimizer_preset's own enum: "legacy" or "smolvla"
    mask_padded_action_dims: bool
    inference_num_steps: int
    contract_config_path: str
    source_path: str


def load_training_recipe(path: Path | None = None) -> TrainingRecipe:
    path = Path(path) if path is not None else DEFAULT_RECIPE_PATH
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    training = raw["training"]

    # mask_action_timestep_padding is NOT a TrainingConfig toggle -- apply_action_padding_mask_alias()
    # (see src/vla/training.py) is applied unconditionally on every training batch; this field exists
    # in the YAML purely as a documented acknowledgment of that fixed behavior, and loading refuses to
    # proceed if a recipe file ever claims it's off (which would be describing a behavior this code
    # does not actually have).
    if not bool(training.get("mask_action_timestep_padding", False)):
        raise ValueError(
            f"{path}: training.mask_action_timestep_padding must be true -- "
            "apply_action_padding_mask_alias() is applied unconditionally by this codebase; "
            "a recipe claiming otherwise would describe a behavior that does not exist."
        )

    optimizer_label = str(training["optimizer"])
    if optimizer_label not in _OPTIMIZER_LABEL_TO_PRESET:
        raise ValueError(
            f"{path}: unrecognized training.optimizer={optimizer_label!r}; "
            f"known labels: {sorted(_OPTIMIZER_LABEL_TO_PRESET)}"
        )

    return TrainingRecipe(
        chunk_size=int(training["chunk_size"]),
        n_action_steps=int(training["n_action_steps"]),
        learning_rate=float(training["learning_rate"]),
        optimizer_preset=_OPTIMIZER_LABEL_TO_PRESET[optimizer_label],
        mask_padded_action_dims=bool(training["mask_padded_action_dims"]),
        inference_num_steps=int(training["inference_num_steps"]),
        contract_config_path=str(raw["contract_config"]),
        source_path=str(path),
    )
