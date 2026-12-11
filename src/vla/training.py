"""Train the first rover-relevant SmolVLA policy: initialized from
lerobot/smolvla_base, trained on OUR OWN written LeRobot dataset (built by
src/vla/lerobot_writer.py from generated/converted RoverEpisode
directories) -- never on lerobot/svla_so100_pickplace, which stays
pipeline-validation-only (see docs/vla.md). Reuses the same
make_policy/make_pre_post_processors/resolve_delta_timestamps calls as
src/vla/policy.py and the smoke test; nothing about SmolVLA's own
training mechanics is reimplemented here.

Loss trending down during training is recorded for observability only --
this module never claims convergence or a useful policy from training loss
alone (see src/vla/evaluation.py for the actual offline evaluation against
held-out episodes).
"""
from __future__ import annotations

import json
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import yaml
from tqdm import tqdm

from vla.environment import capture_environment, write_environment_json
from vla.lerobot_writer import read_dataset_metadata, read_provenance
from vla.schemas import ACTION_FIELDS_BY_SCHEMA, SUPPORTED_SCHEMA_VERSIONS

# training_log.csv's header, in column order. Exposed as a constant so tests can check it
# without needing a real GPU/SmolVLA training run.
TRAINING_LOG_FIELDS = ("step", "loss", "batch_latency_ms", "train_latency_ms", "total_latency_ms")

# Mirrors lerobot.policies.smolvla.configuration_smolvla.SmolVLAConfig's own dataclass
# defaults. Kept as plain constants (not read from SmolVLAConfig directly) so that
# constructing/validating a TrainingConfig -- done in fast unit tests with no GPU --
# never needs to import lerobot/torch, which train() otherwise imports lazily.
DEFAULT_CHUNK_SIZE = 50
DEFAULT_N_ACTION_STEPS = 50


def resolve_action_horizon(chunk_size: Optional[int], n_action_steps: Optional[int]) -> tuple[int, int]:
    """Resolves None (unset -- preserve SmolVLA's existing defaults) to concrete
    values and validates them. Shared by TrainingConfig.__post_init__ (so any
    caller, not just the CLI, is protected) and train() (which needs the
    resolved values to build SmolVLAConfig)."""
    effective_chunk_size = DEFAULT_CHUNK_SIZE if chunk_size is None else chunk_size
    effective_n_action_steps = DEFAULT_N_ACTION_STEPS if n_action_steps is None else n_action_steps
    if effective_chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {effective_chunk_size}")
    if effective_n_action_steps < 1:
        raise ValueError(f"n_action_steps must be >= 1, got {effective_n_action_steps}")
    if effective_n_action_steps > effective_chunk_size:
        raise ValueError(
            f"n_action_steps ({effective_n_action_steps}) must be <= chunk_size ({effective_chunk_size})"
        )
    return effective_chunk_size, effective_n_action_steps


def apply_action_padding_mask_alias(batch: dict) -> dict:
    """Local compatibility fix for a real lerobot==0.4.4 upstream key mismatch
    (confirmed by reading the installed package source, not guessed):
    `LeRobotDataset._get_query_indices()` (lerobot/datasets/lerobot_dataset.py)
    produces a padding mask under the key "action_is_pad", but
    `SmolVLAPolicy.forward()` (lerobot/policies/smolvla/modeling_smolvla.py)
    reads `batch.get("actions_id_pad")` -- a literal typo (plural "actions" and
    "id_pad" instead of "is_pad") that means the lookup is always None, so
    forward()'s own masking of padded/clamped end-of-episode actions never
    activates and those positions get full loss weight.

    This never edits site-packages and never removes/renames the original
    "action_is_pad" key -- it only ADDS the alias forward() actually reads,
    mutating the in-memory batch dict for this training process only."""
    if "action_is_pad" in batch and "actions_id_pad" not in batch:
        batch["actions_id_pad"] = batch["action_is_pad"]
    return batch


@dataclass
class TrainingConfig:
    dataset_root: Path
    splits_path: Path
    output_dir: Path
    pretrained: str = "lerobot/smolvla_base"
    train_split: str = "train"
    seed: int = 42
    # Absolute target global step -- NOT "how many iterations to run" when resuming. A
    # fresh run (resume_from=None) trains exactly `steps` iterations, starting at step 0
    # (unchanged, fully backward compatible). A resumed run continues from the loaded
    # global_step up to `steps` -- e.g. resume_from a step-10000 checkpoint with steps=20000
    # runs 10000 MORE iterations, not 20000 more.
    steps: int = 800
    batch_size: int = 8
    learning_rate: float = 1e-5
    # None preserves SmolVLA's existing chunk_size/n_action_steps defaults (50/50) --
    # see resolve_action_horizon(). Never affects normalization, dataset, split
    # selection, learning rate, or optimizer behavior.
    chunk_size: Optional[int] = None
    n_action_steps: Optional[int] = None
    # Diagnostic-only, default False: when set, train() additionally computes and records a
    # per-action-dimension loss breakdown (see compute_action_dim_losses()) and writes
    # training_loss_by_action_dim.csv. Never affects the gradient/optimizer step actually used
    # for training -- it is a second, no_grad-only forward pass purely for observability.
    log_action_dim_loss: bool = False
    # Diagnostic-confirmed fix (see docs/vla.md's continuous-action-fitting investigation,
    # and compute_masked_action_dim_loss()'s docstring): default False preserves the exact
    # historical training loss (policy.forward()'s own mean over all max_action_dim=32
    # dims). When True, the actual loss used for backward() excludes padded action
    # dimensions from the average entirely, using only the real action width from
    # policy/dataset metadata -- never hardcoded.
    mask_padded_action_dims: bool = False
    # "legacy" (default) preserves the exact historical optimizer this module has always used:
    # plain torch.optim.AdamW(policy.parameters(), lr=learning_rate) with torch's own defaults
    # for everything else (betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01) and no gradient
    # clipping. "smolvla" instead builds AdamW from SmolVLAConfig.get_optimizer_preset()'s own
    # betas/eps/weight_decay and applies its grad_clip_norm each step -- `learning_rate` still
    # controls the actual lr used either way (the preset's own lr default is not used), so a
    # second tiny experiment can compare optimizer HYPERPARAMETERS alone, holding lr fixed at
    # whatever the caller passes (e.g. 1e-4 for the official SmolVLA default). Never touches the
    # LR scheduler -- both presets train at a flat lr.
    optimizer_preset: str = "legacy"
    # Diagnostic-only, default None (preserves exact historical behavior: a single
    # checkpoint saved to output_dir/checkpoint after the final step). When set, ALSO
    # saves a full policy+preprocessor+postprocessor checkpoint to
    # output_dir/checkpoint_step_<N> immediately after completing step N, for each N in
    # this tuple -- lets a caller evaluate learning-curve progress at intermediate steps
    # without needing true optimizer/scheduler-state resume (which this module does not
    # implement -- see train()'s docstring note on weights-only vs. true resume).
    checkpoint_steps: Optional[tuple[int, ...]] = None
    # True optimizer/scheduler/global-step resume. None (default) preserves exact
    # historical behavior: a fresh run from `pretrained`, starting at global step 0. When
    # set, this must be a checkpoint directory saved by THIS module (containing both the
    # usual policy/preprocessor/postprocessor files AND training_state.pt) -- a weights-only
    # checkpoint is refused, never silently treated
    # as a valid resume point (see train()'s resume branch).
    resume_from: Optional[Path] = None
    # Targeted continuous-action loss weighting investigation (additive; only takes effect
    # when mask_padded_action_dims=True -- see train()'s loss-computation branch). All three
    # default to 1.0, which reproduces compute_masked_action_dim_loss()'s exact scalar loss --
    # see compute_action_dim_weight_tensor()'s docstring. zero_omega_threshold_radps classifies
    # from the RAW (unnormalized) expert angular_velocity_radps target, never a normalized one.
    linear_action_weight: float = 1.0
    angular_action_weight: float = 1.0
    zero_omega_weight: float = 1.0
    zero_omega_threshold_radps: float = 0.05

    def __post_init__(self) -> None:
        resolve_action_horizon(self.chunk_size, self.n_action_steps)
        if self.optimizer_preset not in ("legacy", "smolvla"):
            raise ValueError(f"optimizer_preset must be 'legacy' or 'smolvla', got {self.optimizer_preset!r}")
        if self.checkpoint_steps is not None:
            if any(s < 1 or s > self.steps for s in self.checkpoint_steps):
                raise ValueError(
                    f"checkpoint_steps must each be in [1, steps={self.steps}], got {self.checkpoint_steps}"
                )
        for name in ("linear_action_weight", "angular_action_weight", "zero_omega_weight"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")
        if self.zero_omega_threshold_radps < 0:
            raise ValueError(f"zero_omega_threshold_radps must be >= 0, got {self.zero_omega_threshold_radps}")


@dataclass
class TrainingSummary:
    steps: int = 0
    train_episode_count: int = 0
    train_frame_count: int = 0
    initial_loss: Optional[float] = None
    final_loss: Optional[float] = None
    median_loss_last_10pct: Optional[float] = None
    # Backward-compatible meaning: median TRAINING compute latency only (forward + zero_grad +
    # backward + optimizer.step), not the full iteration -- see median_total_step_latency_ms
    # for that, and median_batch_latency_ms for data-loading/preprocessing time alone.
    median_step_latency_ms: Optional[float] = None
    median_batch_latency_ms: Optional[float] = None
    median_total_step_latency_ms: Optional[float] = None
    peak_gpu_memory_mb: Optional[float] = None
    duration_s: Optional[float] = None
    checkpoint_dir: Optional[str] = None
    # {step: checkpoint_dir} for each config.checkpoint_steps entry that was reached;
    # empty when checkpoint_steps was None (default historical behavior).
    intermediate_checkpoint_dirs: dict = field(default_factory=dict)
    # "fresh" (default) or "resumed" -- see TrainingConfig.resume_from. start_step is the
    # global step training began at (0 for "fresh").
    resume_mode: str = "fresh"
    start_step: int = 0
    dataset_repo_id: Optional[str] = None
    dataset_metadata: Optional[dict] = None
    seed: Optional[int] = None
    chunk_size: Optional[int] = None
    n_action_steps: Optional[int] = None
    errors: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def episode_ids_for_split(splits_path: Path, split_name: str) -> list[str]:
    manifest = yaml.safe_load(Path(splits_path).read_text(encoding="utf-8"))
    if split_name not in manifest:
        raise ValueError(f"split {split_name!r} not found in {splits_path} (available: {list(manifest)})")
    return manifest[split_name]


def episode_indices_for_split(dataset_root: Path, splits_path: Path, split_name: str) -> list[int]:
    """Maps a split manifest's episode_ids to the LeRobot dataset's own
    integer episode_index values, via the provenance sidecar
    lerobot_writer.py writes -- the split manifest is written against
    RoverEpisode episode_ids, but LeRobotDataset(episodes=[...]) needs
    integer indices."""
    episode_ids = set(episode_ids_for_split(splits_path, split_name))
    provenance = read_provenance(dataset_root)
    indices = [int(idx) for idx, info in provenance.items() if info["episode_id"] in episode_ids]
    found_ids = {provenance[str(i)]["episode_id"] for i in indices}
    missing = episode_ids - found_ids
    if missing:
        raise ValueError(f"split {split_name!r} references episode_id(s) not present in the dataset: {sorted(missing)}")
    return sorted(indices)


def validate_training_dataset_metadata(dataset_metadata: dict) -> tuple[str, tuple[str, ...]]:
    """Validate the persisted action contract before loading a policy.

    Returns (schema_version, action_fields). Both schema 1.0 and 2.0 are
    first-class; anything else fails rather than being inferred from vector
    width.
    """
    schema_version = str(dataset_metadata.get("schema_version"))
    if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"unsupported dataset schema_version={schema_version!r}; supported={SUPPORTED_SCHEMA_VERSIONS}"
        )
    expected = tuple(ACTION_FIELDS_BY_SCHEMA[schema_version])
    actual = tuple(dataset_metadata.get("action_fields") or ())
    if actual != expected:
        raise ValueError(
            f"dataset action_fields={list(actual)} do not match schema {schema_version} "
            f"expected action_fields={list(expected)}"
        )
    return schema_version, actual


def compute_action_horizon_diagnostics(ds_meta, train_indices: list[int], action_delta_indices: list[int]) -> dict:
    """How many of a sample's chunk_size future actions are real (not
    clamped/padded past the episode end), computed analytically from each
    train-split episode's [dataset_from_index, dataset_to_index) bounds --
    the same formula LeRobotDataset._get_query_indices() itself uses, so this
    never needs to call __getitem__ (no image decoding) to get exact counts.
    Scoped to the TRAIN split only. Never fails training merely
    because some samples are padded -- this is purely descriptive."""
    chunk_size = len(action_delta_indices)
    valid_counts: list[int] = []
    for ep_idx in train_indices:
        ep = ds_meta.episodes[ep_idx]
        ep_start, ep_end = ep["dataset_from_index"], ep["dataset_to_index"]
        for abs_idx in range(ep_start, ep_end):
            valid_counts.append(sum(1 for delta in action_delta_indices if ep_start <= abs_idx + delta < ep_end))

    if not valid_counts:
        return {
            "chunk_size": chunk_size, "total_samples": 0, "mean_valid_actions": None,
            "median_valid_actions": None, "pct_all_valid": None, "pct_ge_5_valid": None,
            "pct_lt_5_valid": None, "pct_only_1_valid": None,
        }

    n = len(valid_counts)
    return {
        "chunk_size": chunk_size,
        "total_samples": n,
        "mean_valid_actions": statistics.mean(valid_counts),
        "median_valid_actions": statistics.median(valid_counts),
        "pct_all_valid": sum(1 for v in valid_counts if v >= chunk_size) / n * 100,
        "pct_ge_5_valid": sum(1 for v in valid_counts if v >= 5) / n * 100,
        "pct_lt_5_valid": sum(1 for v in valid_counts if v < 5) / n * 100,
        "pct_only_1_valid": sum(1 for v in valid_counts if v == 1) / n * 100,
    }


def compute_action_dim_losses(policy, batch: dict) -> dict:
    """Diagnostic-only per-action-dimension loss breakdown (dim 0 =
    linear_velocity_mps, dim 1 = angular_velocity_radps).

    SmolVLAPolicy.forward() computes exactly this per-position loss tensor
    internally, but only ever returns it after a final `.mean()` across
    BOTH the time and action-dimension axes together -- the per-dimension
    detail is discarded before forward() returns anything. Rather than
    forking/copying forward() into this repo to get at that tensor, this
    calls the policy's own already-public prepare_images/prepare_state/
    prepare_action helpers (unmodified) plus policy.model.forward() (the
    inner flow-matching submodule) directly, and mirrors ONLY the same
    3-line padding-mask-then-truncate snippet forward() itself uses right
    before its final mean (see apply_action_padding_mask_alias()'s
    docstring for the exact upstream lerobot==0.4.4 key this depends on).
    Everything else forward() does (image/state/action preparation) is
    delegated to the policy's own methods, never reimplemented.

    Run this under torch.no_grad() -- it is a second forward pass for
    observability only and must never contribute to gradients."""
    from lerobot.policies.smolvla.modeling_smolvla import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    lang_tokens = batch[OBS_LANGUAGE_TOKENS]
    lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
    actions = policy.prepare_action(batch)
    actions_is_pad = batch.get("actions_id_pad")

    losses = policy.model.forward(images, img_masks, lang_tokens, lang_masks, state, actions, None, None)
    if actions_is_pad is not None:
        losses = losses * (~actions_is_pad).unsqueeze(-1)
    losses = losses[:, :, : policy.config.max_action_dim]

    return {
        "total_loss": losses.mean().item(),
        "linear_loss": losses[:, :, 0].mean().item(),
        "angular_loss": losses[:, :, 1].mean().item(),
    }


ACTION_DIM_LOSS_LOG_FIELDS = ("step", "total_loss", "linear_loss", "angular_loss")


def compute_full_action_dim_losses(policy, batch: dict):
    """Returns SmolVLAPolicy.forward()'s own per-position loss tensor with
    ONLY the time-padding mask applied -- deliberately NOT truncated by
    action dimension -- so a caller can inspect every one of
    policy.config.max_action_dim (32) dimensions, including the ones beyond
    the rover's real action width (policy.config.action_feature.shape[0] ==
    2), rather than assuming from source alone whether they contribute.

    Mirrors the same prepare_images/prepare_state/prepare_action +
    policy.model.forward() + time-mask sequence forward() and
    compute_action_dim_losses() both use -- never forks SmolVLAPolicy.forward().

    Call under torch.no_grad() for read-only inspection (the shape/
    per-dimension-loss report); call with grad enabled (a fresh call, no
    no_grad) to test gradient flow into policy.model.action_out_proj."""
    from lerobot.policies.smolvla.modeling_smolvla import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    lang_tokens = batch[OBS_LANGUAGE_TOKENS]
    lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
    actions = policy.prepare_action(batch)
    actions_is_pad = batch.get("actions_id_pad")

    losses = policy.model.forward(images, img_masks, lang_tokens, lang_masks, state, actions, None, None)
    if actions_is_pad is not None:
        losses = losses * (~actions_is_pad).unsqueeze(-1)
    return losses  # (batch, chunk_size, max_action_dim) -- NOT truncated by action dim


def per_dimension_loss_means(losses) -> list[float]:
    """Mean loss per action dimension (over the batch and time axes). Pure
    tensor reduction with no policy/model dependency -- testable with a
    plain CPU tensor, no GPU or real SmolVLA model required."""
    return losses.mean(dim=(0, 1)).detach().cpu().tolist()


def classify_action_dim_participation(per_dim_means: list[float], real_action_dim: int, epsilon: float = 1e-6) -> dict:
    """Verdict: do action dimensions >= real_action_dim
    (padding -- see pad_vector() in modeling_smolvla.py, which zero-pads at
    the END of the last dimension) contribute to the scalar loss
    SmolVLAPolicy.forward() actually returns. `epsilon` only absorbs
    ordinary floating-point noise, never a real loss contribution."""
    real = per_dim_means[:real_action_dim]
    padded = per_dim_means[real_action_dim:]
    real_sum = sum(real)
    padded_sum = sum(padded)
    total = real_sum + padded_sum
    verdict = "PADDED ACTION DIMS CONTRIBUTE TO LOSS" if padded_sum > epsilon else "ONLY REAL ACTION DIMS CONTRIBUTE"
    return {
        "verdict": verdict,
        "real_action_dim": real_action_dim,
        "num_padded_dims": len(padded),
        "real_dims_loss_sum": real_sum,
        "padded_dims_loss_sum": padded_sum,
        "real_dims_fraction_of_total": (real_sum / total) if total else None,
        "padded_dims_fraction_of_total": (padded_sum / total) if total else None,
    }


def compute_masked_action_dim_loss(policy, batch: dict):
    """Minimal local compatibility fix, only used when
    TrainingConfig.mask_padded_action_dims=True: identical to
    compute_full_action_dim_losses() except the mean is taken only over the
    real action width -- read from policy/dataset metadata via
    policy.config.action_feature.shape[0], never hardcoded to 2 -- which
    EXCLUDES padded action dimensions from the average entirely (rather than
    merely zeroing them and still dividing by all max_action_dim slots).
    Time-padding masking (actions_id_pad) is preserved exactly as it already
    is in compute_full_action_dim_losses()/forward(), so the effective loss
    masks BOTH invalid future timesteps AND invalid padded action
    dimensions. Must be called with grad enabled -- this IS the training
    loss when the flag is on, not a diagnostic/no_grad call."""
    real_action_dim = policy.config.action_feature.shape[0]
    losses = compute_full_action_dim_losses(policy, batch)
    losses = losses[:, :, :real_action_dim]
    return losses.mean()


def resolve_action_dim_index(action_fields: tuple[str, ...], field_name: str) -> int:
    """Looks up `field_name`'s position within `action_fields` BY NAME, never a hardcoded
    index -- schema 1.0/3.0's action_fields happen to be
    ('linear_velocity_mps', 'angular_velocity_radps'), but this must not assume that order
    is fixed forever, so dimension indices are never hardcoded."""
    try:
        return action_fields.index(field_name)
    except ValueError:
        raise ValueError(f"action field {field_name!r} not found in action_fields={action_fields}") from None


def build_action_dim_weights(
    action_fields: tuple[str, ...], *, linear_action_weight: float = 1.0, angular_action_weight: float = 1.0,
) -> list[float]:
    """Per-real-action-dimension static weight vector (length len(action_fields)),
    built by NAME lookup against the dataset's own action_fields metadata -- never a
    hardcoded [w0, w1] literal. Defaults to all-1.0, which is a no-op weight vector."""
    weights = [1.0] * len(action_fields)
    weights[resolve_action_dim_index(action_fields, "linear_velocity_mps")] = linear_action_weight
    weights[resolve_action_dim_index(action_fields, "angular_velocity_radps")] = angular_action_weight
    return weights


def compute_zero_omega_mask(raw_actions, *, angular_dim_index: int, threshold: float):
    """Boolean mask, shape (batch, chunk_size) -- True where the RAW (unnormalized)
    expert angular_velocity_radps target at that timestep satisfies abs(raw_omega) <=
    threshold. `raw_actions` MUST be captured before the preprocessor's normalization step
    (see train()'s _next_batch, which saves a copy of batch[ACTION] right before calling
    preprocessor()) -- this function has no normalization-stats parameter at all, so it is
    structurally incapable of classifying from normalized values; the caller is responsible
    for passing the right tensor. Normalization can shift/scale a value arbitrarily, so
    classifying from a normalized tensor instead would silently change which timesteps count
    as near-zero (see test_zero_omega_mask_would_misclassify_if_given_normalized_values)."""
    return raw_actions[:, :, angular_dim_index].abs() <= threshold


def compute_action_dim_weight_tensor(
    losses, raw_actions, action_fields: tuple[str, ...], *,
    linear_action_weight: float = 1.0, angular_action_weight: float = 1.0,
    zero_omega_weight: float = 1.0, zero_omega_threshold_radps: float = 0.05,
):
    """Pure tensor function (no policy/model dependency, no GPU required) building the
    per-element weight tensor -- same shape as `losses`, i.e. (batch, chunk_size,
    real_action_dim) -- that compute_weighted_masked_action_dim_loss() multiplies the
    already-masked loss tensor by before taking the mean.

    All weights default to 1.0, producing an all-ones tensor: multiplying `losses` by it and
    taking `.mean()` is mathematically identical to compute_masked_action_dim_loss()'s own
    `.mean()` -- default weights reproduce the unweighted loss by construction, not just
    by testing.

    angular_action_weight and zero_omega_weight combine MULTIPLICATIVELY on the angular
    dimension only: a near-zero-expert-omega timestep's effective angular weight is
    angular_action_weight * zero_omega_weight; a normal-turning timestep's is just
    angular_action_weight. This is a deliberate design choice (the "combined" variant of the
    loss-weighting ablation): the two weights are specified independently, so how they
    compose is spelled out here rather than left
    implicit.

    `raw_actions` is used ONLY to decide the zero-omega mask (see compute_zero_omega_mask) --
    never to compute the loss itself, which stays in whatever space `losses` was already
    computed in."""
    import torch

    dim_weights = build_action_dim_weights(
        action_fields, linear_action_weight=linear_action_weight, angular_action_weight=angular_action_weight,
    )
    weight_tensor = losses.new_ones(losses.shape)
    for dim_idx, w in enumerate(dim_weights):
        if w != 1.0:
            weight_tensor[:, :, dim_idx] = w

    if zero_omega_weight != 1.0:
        angular_idx = resolve_action_dim_index(action_fields, "angular_velocity_radps")
        zero_mask = compute_zero_omega_mask(raw_actions, angular_dim_index=angular_idx, threshold=zero_omega_threshold_radps)
        weight_tensor[:, :, angular_idx] = torch.where(
            zero_mask, weight_tensor[:, :, angular_idx] * zero_omega_weight, weight_tensor[:, :, angular_idx],
        )
    return weight_tensor


def compute_weighted_masked_action_dim_loss(
    policy, batch: dict, raw_actions, *, action_fields: tuple[str, ...],
    linear_action_weight: float = 1.0, angular_action_weight: float = 1.0,
    zero_omega_weight: float = 1.0, zero_omega_threshold_radps: float = 0.05,
):
    """Generalization of compute_masked_action_dim_loss(): identical masking
    (time-padding, then truncation to the real action width read from
    policy.config.action_feature.shape[0], never hardcoded) PLUS optional per-action-dimension
    and near-zero-omega loss weighting, applied only to the real action dimensions, after both
    masks -- never to the padded dimensions compute_full_action_dim_losses() returns beyond
    the real action width (they are sliced away before the weight tensor is even built).

    Default weights (1.0/1.0/1.0) make this call mathematically identical to
    compute_masked_action_dim_loss() -- see compute_action_dim_weight_tensor()'s docstring.
    Must be called with grad enabled -- this IS the training loss when
    TrainingConfig.mask_padded_action_dims=True, not a diagnostic/no_grad call."""
    real_action_dim = policy.config.action_feature.shape[0]
    if real_action_dim != len(action_fields):
        raise ValueError(
            f"real_action_dim from policy.config ({real_action_dim}) does not match "
            f"len(action_fields) ({len(action_fields)}) from dataset metadata: {action_fields}"
        )
    losses = compute_full_action_dim_losses(policy, batch)
    losses = losses[:, :, :real_action_dim]
    weight_tensor = compute_action_dim_weight_tensor(
        losses, raw_actions, action_fields,
        linear_action_weight=linear_action_weight, angular_action_weight=angular_action_weight,
        zero_omega_weight=zero_omega_weight, zero_omega_threshold_radps=zero_omega_threshold_radps,
    )
    return (losses * weight_tensor).mean()


def _set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Resume-safe checkpointing. Every checkpoint this module writes (intermediate or
# final) saves this file alongside the usual policy/preprocessor/postprocessor files, so any
# of them can later be passed to TrainingConfig.resume_from for a TRUE optimizer/scheduler/
# global-step resume -- never a weights-only one silently presented as equivalent.
TRAINING_STATE_FILENAME = "training_state.pt"


def capture_rng_state() -> dict:
    """python/numpy/torch(+cuda) RNG state, where practical. Does NOT capture
    the DataLoader's own worker/iterator position: a resumed run
    starts a fresh pass over the dataset rather than continuing mid-epoch (see train()'s
    resume branch docstring) -- this is an explicit, documented limitation, never silently
    claimed as full determinism."""
    import numpy as np
    import torch

    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        "torch": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: dict) -> None:
    import numpy as np
    import torch

    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
    torch.set_rng_state(state["torch"])
    if state.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_training_state(path: Path, *, optimizer, scheduler, global_step: int, config: "TrainingConfig") -> None:
    """optimizer/scheduler state_dicts + global_step + RNG state + the TrainingConfig that
    produced this run, so a later resume can both restore true optimizer/scheduler state AND
    record what config it continues from. `scheduler=None` is recorded as None explicitly --
    this module currently always trains at a flat lr (see TrainingConfig.optimizer_preset's
    docstring); a scheduler is accepted here only so resume support does not need to change
    again if one is added later."""
    import torch

    config_dict = asdict(config)
    for key in ("dataset_root", "splits_path", "output_dir", "resume_from"):
        if config_dict.get(key) is not None:
            config_dict[key] = str(config_dict[key])
    state = {
        "global_step": global_step,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "rng_state": capture_rng_state(),
        "config": config_dict,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_training_state(path: Path) -> dict:
    """Use restricted deserialization; legacy files require explicit trust."""
    import os
    import pickle
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        if os.environ.get("ROVER_TRUST_LEGACY_CHECKPOINT") != "1":
            raise ValueError(
                "Restricted checkpoint load failed. Only for a locally created, "
                "trusted legacy checkpoint, explicitly set ROVER_TRUST_LEGACY_CHECKPOINT=1."
            ) from exc
        return torch.load(path, map_location="cpu", weights_only=False)


def train(config: TrainingConfig, repo_id: str = "rover/approach_v1") -> TrainingSummary:
    import torch
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    from vla.config import load_vla_config, select_device

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = TrainingSummary(seed=config.seed, dataset_repo_id=repo_id)

    _set_seed(config.seed)

    env_info = capture_environment(smolvla_checkpoint=config.pretrained)
    write_environment_json(env_info, output_dir / "environment.json")

    try:
        dataset_metadata = read_dataset_metadata(config.dataset_root)
        summary.dataset_metadata = dataset_metadata
    except FileNotFoundError as exc:
        summary.errors.append(f"dataset metadata not found: {exc}")
        return summary

    try:
        _schema_version, action_fields = validate_training_dataset_metadata(dataset_metadata)
    except ValueError as exc:
        summary.errors.append(str(exc))
        return summary

    try:
        train_indices = episode_indices_for_split(config.dataset_root, config.splits_path, config.train_split)
    except ValueError as exc:
        summary.errors.append(str(exc))
        return summary
    if not train_indices:
        summary.errors.append(f"split {config.train_split!r} is empty")
        return summary

    vla_config = load_vla_config()
    device, device_reason = select_device(vla_config)
    if device_reason:
        summary.errors.append(device_reason)

    ds_meta = LeRobotDatasetMetadata(repo_id, root=config.dataset_root)
    effective_chunk_size, effective_n_action_steps = resolve_action_horizon(config.chunk_size, config.n_action_steps)
    horizon_s = effective_chunk_size / ds_meta.fps
    print(f"chunk_size={effective_chunk_size}  n_action_steps={effective_n_action_steps}  "
          f"fps={ds_meta.fps}  effective horizon={horizon_s:.2f}s")
    summary.chunk_size = effective_chunk_size
    summary.n_action_steps = effective_n_action_steps

    # True resume vs. fresh training. resume_from must be a checkpoint THIS module
    # saved (policy weights + training_state.pt) -- a weights-only checkpoint is refused
    # rather than silently resumed as if it
    # carried optimizer/scheduler state it does not have.
    training_state = None
    pretrained_path_for_processors = config.pretrained
    if config.resume_from is not None:
        resume_from = Path(config.resume_from)
        state_path = resume_from / TRAINING_STATE_FILENAME
        if not state_path.is_file():
            summary.errors.append(
                f"resume_from={resume_from} has no {TRAINING_STATE_FILENAME} -- true "
                "optimizer/scheduler resume is not available for this checkpoint; refusing "
                "to silently fall back to a weights-only resume"
            )
            return summary
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        try:
            policy = SmolVLAPolicy.from_pretrained(str(resume_from))
        except Exception as exc:  # noqa: BLE001
            summary.errors.append(f"resume policy load failed: {exc}")
            return summary
        policy.to(device)
        cfg = policy.config
        if (cfg.chunk_size, cfg.n_action_steps) != (effective_chunk_size, effective_n_action_steps):
            summary.errors.append(
                f"resume_from={resume_from} was trained with chunk_size={cfg.chunk_size}/"
                f"n_action_steps={cfg.n_action_steps}, which does not match the requested "
                f"{effective_chunk_size}/{effective_n_action_steps} -- refusing a mismatched resume"
            )
            return summary
        training_state = load_training_state(state_path)
        pretrained_path_for_processors = str(resume_from)
    else:
        cfg = SmolVLAConfig(
            pretrained_path=config.pretrained, device=str(device),
            chunk_size=effective_chunk_size, n_action_steps=effective_n_action_steps,
        )
        try:
            policy = make_policy(cfg, ds_meta=ds_meta)
        except Exception as exc:  # noqa: BLE001
            summary.errors.append(f"policy load failed: {exc}")
            return summary
    # make_pre_post_processors(), when given a non-empty pretrained_path (always true here --
    # we fine-tune from lerobot/smolvla_base), loads the preprocessor/postprocessor straight from
    # that pretrained checkpoint's own saved config and never looks at the dataset_stats kwarg at
    # all (see lerobot.policies.factory.make_pre_post_processors's `if pretrained_path:` branch).
    # lerobot/smolvla_base's own saved stats are keyed by its ORIGINAL pretraining dataset names
    # ("so100.buffer.action", "so100-blue.buffer.action", "so100-red.buffer.action", ...), not the
    # plain "action"/"observation.state" keys _NormalizerProcessorStep looks up by -- so without
    # an explicit override, normalization/unnormalization silently becomes a no-op (raw rover
    # values pass through unchanged) rather than applying wrong-but-present SO100 stats. This is
    # exactly the override mechanism lerobot_train.py itself uses whenever pretrained_path is set
    # (see its own preprocessor_overrides/postprocessor_overrides construction) -- mirrored here,
    # not reinvented, so training actually normalizes against the rover's own dataset_stats.
    preprocessor_overrides = {
        "normalizer_processor": {
            "stats": ds_meta.stats,
            "features": {**cfg.input_features, **cfg.output_features},
            "norm_map": cfg.normalization_mapping,
        },
    }
    postprocessor_overrides = {
        "unnormalizer_processor": {
            "stats": ds_meta.stats,
            "features": cfg.output_features,
            "norm_map": cfg.normalization_mapping,
        },
    }
    preprocessor, postprocessor = make_pre_post_processors(
        cfg,
        pretrained_path=pretrained_path_for_processors,
        dataset_stats=ds_meta.stats,
        preprocessor_overrides=preprocessor_overrides,
        postprocessor_overrides=postprocessor_overrides,
    )
    policy.train()

    delta_timestamps = resolve_delta_timestamps(policy.config, ds_meta)
    dataset = LeRobotDataset(repo_id, root=config.dataset_root, episodes=train_indices, delta_timestamps=delta_timestamps)
    summary.train_episode_count = len(train_indices)
    summary.train_frame_count = dataset.num_frames

    horizon_diagnostics = compute_action_horizon_diagnostics(ds_meta, train_indices, dataset.delta_indices["action"])
    print(
        f"Action horizon diagnostics (train split, chunk_size={horizon_diagnostics['chunk_size']}): "
        f"mean_valid={horizon_diagnostics['mean_valid_actions']:.1f} "
        f"median_valid={horizon_diagnostics['median_valid_actions']:.1f} "
        f"%all_valid={horizon_diagnostics['pct_all_valid']:.1f}% "
        f"%>=5_valid={horizon_diagnostics['pct_ge_5_valid']:.1f}% "
        f"%<5_valid={horizon_diagnostics['pct_lt_5_valid']:.1f}% "
        f"%only_1_valid={horizon_diagnostics['pct_only_1_valid']:.1f}%"
    )
    (output_dir / "action_horizon_diagnostics.json").write_text(
        json.dumps(horizon_diagnostics, indent=2) + "\n", encoding="utf-8",
    )

    generator = torch.Generator().manual_seed(config.seed)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,
        generator=generator,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )
    dl_iter = iter(dataloader)
    from lerobot.policies.smolvla.modeling_smolvla import ACTION

    def _next_batch():
        nonlocal dl_iter
        try:
            batch = next(dl_iter)
        except StopIteration:
            dl_iter = iter(dataloader)
            batch = next(dl_iter)
        for k, v in batch.items():
            if hasattr(v, "to"):
                batch[k] = v.to(device, non_blocking=True)
        # Captured BEFORE preprocessor() normalizes the batch in place below -- this is the
        # RAW (physical-units) expert action tensor the zero-omega loss-weighting mask (Part
        # 2) must classify from. .clone() so later in-place mutation of batch[ACTION] by
        # preprocessor() can never retroactively change this copy.
        raw_action = batch[ACTION].clone()
        batch = preprocessor(batch)
        # See apply_action_padding_mask_alias()'s docstring for the exact lerobot==0.4.4
        # key mismatch this works around. "action_is_pad" survives preprocessor() --
        # PolicyProcessorPipeline's complementary-data extraction keeps any "*_is_pad"
        # key unchanged (lerobot/processor/converters.py's _extract_complementary_data) --
        # so aliasing it here, right before policy.forward() sees the batch, is safe.
        return apply_action_padding_mask_alias(batch), raw_action

    grad_clip_norm: Optional[float] = None
    if config.optimizer_preset == "smolvla":
        preset = cfg.get_optimizer_preset()
        optimizer = torch.optim.AdamW(
            policy.parameters(), lr=config.learning_rate,
            betas=preset.betas, eps=preset.eps, weight_decay=preset.weight_decay,
        )
        grad_clip_norm = preset.grad_clip_norm
        print(f"Optimizer preset: smolvla (betas={preset.betas} eps={preset.eps} "
              f"weight_decay={preset.weight_decay} grad_clip_norm={preset.grad_clip_norm}, lr={config.learning_rate})")
    else:
        optimizer = torch.optim.AdamW(policy.parameters(), lr=config.learning_rate)

    # No LR scheduler exists in this module yet (both optimizer presets train at a flat lr --
    # see TrainingConfig.optimizer_preset's docstring); kept as an explicit None so
    # save_training_state()/load_training_state() never have to change shape if one is added.
    scheduler = None
    start_step = 0
    resume_mode = "fresh"
    if training_state is not None:
        optimizer.load_state_dict(training_state["optimizer_state_dict"])
        if scheduler is not None and training_state.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(training_state["scheduler_state_dict"])
        restore_rng_state(training_state["rng_state"])
        start_step = training_state["global_step"]
        resume_mode = "resumed"
        if config.steps <= start_step:
            summary.errors.append(
                f"resume_from's global_step={start_step} is already >= config.steps={config.steps} "
                "-- nothing to train; raise config.steps to continue past this checkpoint"
            )
            return summary
    summary.resume_mode = resume_mode
    summary.start_step = start_step
    print(f"Training mode: {resume_mode}" + (f" (resumed from global_step={start_step})" if resume_mode == "resumed" else ""))

    def _save_full_checkpoint(checkpoint_dir: Path, global_step: int) -> None:
        policy.save_pretrained(checkpoint_dir)
        policy.config.save_pretrained(checkpoint_dir)
        preprocessor.save_pretrained(checkpoint_dir)
        postprocessor.save_pretrained(checkpoint_dir)
        save_training_state(
            checkpoint_dir / TRAINING_STATE_FILENAME,
            optimizer=optimizer, scheduler=scheduler, global_step=global_step, config=config,
        )

    losses: list[float] = []
    batch_latencies_ms: list[float] = []
    train_latencies_ms: list[float] = []
    total_latencies_ms: list[float] = []
    t_start = time.time()
    training_log_path = output_dir / "training_log.csv"
    action_dim_loss_rows: list[dict] = []
    try:
        # The `with` on tqdm guarantees progress.close() runs even if the loop raises --
        # tqdm never swallows or alters an exception, and checkpoint saving below is
        # unaffected either way (it only runs after this block succeeds).
        with training_log_path.open("w", encoding="utf-8") as f, \
                tqdm(range(config.steps - start_step), desc="Training", unit="step") as progress:
            f.write(",".join(TRAINING_LOG_FIELDS) + "\n")
            for local_step in progress:
                step = start_step + local_step  # absolute global step (0-indexed)
                iter_start = time.time()
                batch, raw_action = _next_batch()
                batch_latency_ms = (time.time() - iter_start) * 1000

                t0 = time.time()
                if config.mask_padded_action_dims:
                    loss = compute_weighted_masked_action_dim_loss(
                        policy, batch, raw_action, action_fields=action_fields,
                        linear_action_weight=config.linear_action_weight,
                        angular_action_weight=config.angular_action_weight,
                        zero_omega_weight=config.zero_omega_weight,
                        zero_omega_threshold_radps=config.zero_omega_threshold_radps,
                    )
                else:
                    loss, _ = policy.forward(batch)
                loss_value = loss.item()
                if not math.isfinite(loss_value):
                    raise ValueError(f"non-finite loss at step {step}: {loss_value}")
                optimizer.zero_grad()
                loss.backward()
                if grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip_norm)
                optimizer.step()
                train_latency_ms = (time.time() - t0) * 1000

                total_latency_ms = (time.time() - iter_start) * 1000

                batch_latencies_ms.append(batch_latency_ms)
                train_latencies_ms.append(train_latency_ms)
                total_latencies_ms.append(total_latency_ms)
                losses.append(loss_value)
                f.write(f"{step},{loss_value},{batch_latency_ms:.2f},{train_latency_ms:.2f},{total_latency_ms:.2f}\n")
                progress.set_postfix(loss=f"{loss_value:.4f}", batch_ms=f"{batch_latency_ms:.0f}",
                                     train_ms=f"{train_latency_ms:.0f}", total_ms=f"{total_latency_ms:.0f}")

                if config.log_action_dim_loss:
                    with torch.no_grad():
                        dim_losses = compute_action_dim_losses(policy, batch)
                    action_dim_loss_rows.append({"step": step, **dim_losses})

                completed_steps = step + 1
                if config.checkpoint_steps and completed_steps in config.checkpoint_steps:
                    intermediate_dir = output_dir / f"checkpoint_step_{completed_steps}"
                    _save_full_checkpoint(intermediate_dir, completed_steps)
                    summary.intermediate_checkpoint_dirs[completed_steps] = str(intermediate_dir)
    except Exception as exc:  # noqa: BLE001
        summary.errors.append(f"training loop failed: {exc}")
        return summary

    if config.log_action_dim_loss:
        action_dim_loss_path = output_dir / "training_loss_by_action_dim.csv"
        with action_dim_loss_path.open("w", encoding="utf-8") as f:
            f.write(",".join(ACTION_DIM_LOSS_LOG_FIELDS) + "\n")
            for row in action_dim_loss_rows:
                f.write(f"{row['step']},{row['total_loss']},{row['linear_loss']},{row['angular_loss']}\n")

    summary.duration_s = time.time() - t_start
    summary.steps = len(losses)
    summary.initial_loss = losses[0]
    summary.final_loss = losses[-1]
    tail = losses[-max(1, len(losses) // 10):]
    summary.median_loss_last_10pct = statistics.median(tail)
    summary.median_step_latency_ms = statistics.median(train_latencies_ms)
    summary.median_batch_latency_ms = statistics.median(batch_latencies_ms)
    summary.median_total_step_latency_ms = statistics.median(total_latencies_ms)
    if device.type == "cuda":
        summary.peak_gpu_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    checkpoint_dir = output_dir / "checkpoint"
    try:
        _save_full_checkpoint(checkpoint_dir, start_step + summary.steps)
        summary.checkpoint_dir = str(checkpoint_dir)
    except Exception as exc:  # noqa: BLE001
        summary.errors.append(f"checkpoint save failed: {exc}")
        return summary

    config_dict = asdict(config)
    config_dict["dataset_root"] = str(config.dataset_root)
    config_dict["splits_path"] = str(config.splits_path)
    config_dict["output_dir"] = str(config.output_dir)
    config_dict["resume_from"] = str(config.resume_from) if config.resume_from is not None else None
    config_dict["repo_id"] = repo_id
    config_dict["train_episode_indices"] = train_indices
    (output_dir / "training_config.yaml").write_text(yaml.safe_dump(config_dict, sort_keys=False), encoding="utf-8")

    return summary


def write_summary(summary: TrainingSummary, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(summary), indent=2) + "\n", encoding="utf-8")