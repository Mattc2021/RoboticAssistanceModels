import json
import random
from dataclasses import asdict

import pytest
import yaml

from vla.training import (
    ACTION_DIM_LOSS_LOG_FIELDS,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_N_ACTION_STEPS,
    TRAINING_LOG_FIELDS,
    TrainingConfig,
    TrainingSummary,
    apply_action_padding_mask_alias,
    build_action_dim_weights,
    classify_action_dim_participation,
    compute_action_dim_losses,
    compute_action_dim_weight_tensor,
    compute_action_horizon_diagnostics,
    compute_full_action_dim_losses,
    compute_masked_action_dim_loss,
    compute_weighted_masked_action_dim_loss,
    compute_zero_omega_mask,
    episode_ids_for_split,
    episode_indices_for_split,
    per_dimension_loss_means,
    resolve_action_dim_index,
    resolve_action_horizon,
    validate_training_dataset_metadata,
)

ROVER_ACTION_FIELDS = ("linear_velocity_mps", "angular_velocity_radps")


def _write_splits(path, manifest):
    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")


def _write_provenance(dataset_root, mapping):
    dataset_root.mkdir(parents=True, exist_ok=True)
    (dataset_root / "rover_provenance.json").write_text(json.dumps(mapping), encoding="utf-8")


def test_episode_ids_for_split(tmp_path):
    splits_path = tmp_path / "splits.yaml"
    _write_splits(splits_path, {"train": ["a", "b"], "validation": ["c"], "test": ["d"]})
    assert episode_ids_for_split(splits_path, "train") == ["a", "b"]
    assert episode_ids_for_split(splits_path, "test") == ["d"]


def test_episode_ids_for_split_unknown_split_raises(tmp_path):
    splits_path = tmp_path / "splits.yaml"
    _write_splits(splits_path, {"train": ["a"]})
    with pytest.raises(ValueError, match="not found"):
        episode_ids_for_split(splits_path, "validation")


def test_episode_indices_for_split_maps_via_provenance(tmp_path):
    dataset_root = tmp_path / "ds"
    _write_provenance(dataset_root, {
        "0": {"episode_id": "a"}, "1": {"episode_id": "b"}, "2": {"episode_id": "c"},
    })
    splits_path = tmp_path / "splits.yaml"
    _write_splits(splits_path, {"train": ["a", "c"], "validation": ["b"]})

    assert episode_indices_for_split(dataset_root, splits_path, "train") == [0, 2]
    assert episode_indices_for_split(dataset_root, splits_path, "validation") == [1]


def test_episode_indices_for_split_missing_episode_raises(tmp_path):
    dataset_root = tmp_path / "ds"
    _write_provenance(dataset_root, {"0": {"episode_id": "a"}})
    splits_path = tmp_path / "splits.yaml"
    _write_splits(splits_path, {"train": ["a", "does_not_exist"]})

    with pytest.raises(ValueError, match="not present in the dataset"):
        episode_indices_for_split(dataset_root, splits_path, "train")

def test_validate_training_dataset_metadata_accepts_schema2():
    schema, fields = validate_training_dataset_metadata({
        "schema_version": "2.0",
        "action_fields": ["left_wheel_velocity_mps", "right_wheel_velocity_mps"],
    })
    assert schema == "2.0"
    assert fields == ("left_wheel_velocity_mps", "right_wheel_velocity_mps")


def test_validate_training_dataset_metadata_accepts_schema3_physical():
    """Schema 3.0's action is reused verbatim from schema 1.0
    (linear_velocity_mps/angular_velocity_radps) -- training mechanics
    accept it with zero schema-3.0-specific code, exactly as schema 1.0/2.0
    already worked."""
    schema, fields = validate_training_dataset_metadata({
        "schema_version": "3.0",
        "action_fields": ["linear_velocity_mps", "angular_velocity_radps"],
    })
    assert schema == "3.0"
    assert fields == ("linear_velocity_mps", "angular_velocity_radps")


def test_validate_training_dataset_metadata_rejects_schema_action_mismatch():
    with pytest.raises(ValueError, match="do not match schema"):
        validate_training_dataset_metadata({
            "schema_version": "2.0",
            "action_fields": ["linear_velocity_mps", "angular_velocity_radps"],
        })


def test_validate_training_dataset_metadata_rejects_unknown_schema():
    with pytest.raises(ValueError, match="unsupported dataset schema_version"):
        validate_training_dataset_metadata({
            "schema_version": "999",
            "action_fields": ["x", "y"],
        })


# --- timing diagnostics (observability only -- no training behavior change) -----


def test_training_log_header_has_the_three_separate_timing_columns():
    assert TRAINING_LOG_FIELDS == ("step", "loss", "batch_latency_ms", "train_latency_ms", "total_latency_ms")


def test_training_summary_serializes_new_timing_fields():
    summary = TrainingSummary(
        steps=10, median_step_latency_ms=420.0, median_batch_latency_ms=5200.0,
        median_total_step_latency_ms=5620.0,
    )
    serialized = asdict(summary)
    assert serialized["median_step_latency_ms"] == 420.0
    assert serialized["median_batch_latency_ms"] == 5200.0
    assert serialized["median_total_step_latency_ms"] == 5620.0
    # Round-trips through JSON the same way write_summary() persists it.
    reloaded = json.loads(json.dumps(serialized))
    assert reloaded["median_batch_latency_ms"] == 5200.0
    assert reloaded["median_total_step_latency_ms"] == 5620.0


def test_training_summary_new_timing_fields_default_to_none():
    summary = TrainingSummary()
    assert summary.median_batch_latency_ms is None
    assert summary.median_total_step_latency_ms is None
    # Backward-compatible field is untouched by the new ones.
    assert summary.median_step_latency_ms is None


# --- action horizon (chunk_size/n_action_steps) ------------------------------


def test_resolve_action_horizon_defaults_when_both_none():
    assert resolve_action_horizon(None, None) == (DEFAULT_CHUNK_SIZE, DEFAULT_N_ACTION_STEPS)


def test_resolve_action_horizon_accepts_explicit_valid_values():
    assert resolve_action_horizon(10, 10) == (10, 10)
    assert resolve_action_horizon(10, 5) == (10, 5)


def test_resolve_action_horizon_rejects_chunk_size_below_one():
    with pytest.raises(ValueError, match="chunk_size must be >= 1"):
        resolve_action_horizon(0, 1)


def test_resolve_action_horizon_rejects_n_action_steps_below_one():
    with pytest.raises(ValueError, match="n_action_steps must be >= 1"):
        resolve_action_horizon(10, 0)


def test_resolve_action_horizon_rejects_n_action_steps_above_chunk_size():
    with pytest.raises(ValueError, match="must be <= chunk_size"):
        resolve_action_horizon(10, 20)


def test_resolve_action_horizon_validates_against_implicit_default_when_only_one_given():
    # chunk_size unset -> defaults to 50; n_action_steps=60 > 50 must still be rejected.
    with pytest.raises(ValueError, match="must be <= chunk_size"):
        resolve_action_horizon(None, 60)


def test_training_config_post_init_rejects_invalid_action_horizon(tmp_path):
    with pytest.raises(ValueError, match="must be <= chunk_size"):
        TrainingConfig(
            dataset_root=tmp_path / "ds", splits_path=tmp_path / "splits.yaml",
            output_dir=tmp_path / "out", chunk_size=10, n_action_steps=20,
        )


def test_training_config_accepts_valid_action_horizon(tmp_path):
    config = TrainingConfig(
        dataset_root=tmp_path / "ds", splits_path=tmp_path / "splits.yaml",
        output_dir=tmp_path / "out", chunk_size=10, n_action_steps=10,
    )
    assert config.chunk_size == 10
    assert config.n_action_steps == 10


def test_training_config_preserves_default_action_horizon_when_unset(tmp_path):
    config = TrainingConfig(
        dataset_root=tmp_path / "ds", splits_path=tmp_path / "splits.yaml", output_dir=tmp_path / "out",
    )
    assert config.chunk_size is None
    assert config.n_action_steps is None


# --- action padding mask alias (lerobot==0.4.4 actions_id_pad/action_is_pad fix) ---


def test_apply_action_padding_mask_alias_adds_the_key_smolvla_forward_reads():
    import torch

    batch = {"action_is_pad": torch.tensor([False, False, True, True])}
    result = apply_action_padding_mask_alias(batch)
    assert torch.equal(result["actions_id_pad"], result["action_is_pad"])
    # Original key is never removed/renamed.
    assert "action_is_pad" in result
    # Mirrors exactly the lookup inside the real installed SmolVLAPolicy.forward().
    assert torch.equal(result.get("actions_id_pad"), torch.tensor([False, False, True, True]))


def test_apply_action_padding_mask_alias_is_noop_without_action_is_pad():
    batch = {"foo": 1}
    result = apply_action_padding_mask_alias(batch)
    assert "actions_id_pad" not in result


def test_apply_action_padding_mask_alias_does_not_overwrite_existing_key():
    batch = {"action_is_pad": "real", "actions_id_pad": "already_set"}
    result = apply_action_padding_mask_alias(batch)
    assert result["actions_id_pad"] == "already_set"


def test_padded_positions_contribute_zero_to_masked_loss():
    """Reproduces the small masking section from SmolVLAPolicy.forward()
    (lerobot/policies/smolvla/modeling_smolvla.py) against a synthetic loss
    tensor -- proves the mask is actually USED (not just present) once the
    alias makes it visible under the key forward() reads."""
    import torch

    # action length = 10, final 4 actions padded (per the task's own example).
    batch = {"action_is_pad": torch.tensor([False, False, False, False, False, False, True, True, True, True])}
    batch = apply_action_padding_mask_alias(batch)
    assert batch["actions_id_pad"].tolist() == [False, False, False, False, False, False, True, True, True, True]

    # Synthetic per-timestep, per-action-dim loss (batch=1, time=10, action_dim=2),
    # all non-zero, so any zero in the masked result can only come from masking.
    losses = torch.ones(1, 10, 2) * 3.5

    actions_is_pad = batch.get("actions_id_pad")
    assert actions_is_pad is not None
    in_episode_bound = ~actions_is_pad
    masked_losses = losses * in_episode_bound.unsqueeze(-1)

    assert torch.all(masked_losses[0, :6] == 3.5)
    assert torch.all(masked_losses[0, 6:] == 0.0)


def test_padded_positions_not_masked_when_alias_is_skipped():
    """Negative control: without the alias, forward()'s own lookup key is
    absent, so masking never activates -- matching the confirmed real bug."""
    import torch

    batch = {"action_is_pad": torch.tensor([False, False, True, True])}
    # Note: NOT calling apply_action_padding_mask_alias here.
    actions_is_pad = batch.get("actions_id_pad")
    assert actions_is_pad is None


# --- dataset horizon diagnostic ----------------------------------------------


class _FakeMeta:
    def __init__(self, episode_bounds):
        self.episodes = [{"dataset_from_index": a, "dataset_to_index": b} for a, b in episode_bounds]


def test_compute_action_horizon_diagnostics_matches_hand_computed_example():
    # One 5-frame episode, chunk deltas [0, 1, 2] (chunk_size=3):
    # valid counts by hand: [3, 3, 3, 2, 1]
    meta = _FakeMeta([(0, 5)])
    diagnostics = compute_action_horizon_diagnostics(meta, train_indices=[0], action_delta_indices=[0, 1, 2])
    assert diagnostics["chunk_size"] == 3
    assert diagnostics["total_samples"] == 5
    assert diagnostics["mean_valid_actions"] == pytest.approx(2.4)
    assert diagnostics["median_valid_actions"] == 3
    assert diagnostics["pct_all_valid"] == pytest.approx(60.0)  # 3/5 frames reach full chunk_size=3
    assert diagnostics["pct_ge_5_valid"] == 0.0  # chunk_size is only 3, never reaches 5
    assert diagnostics["pct_lt_5_valid"] == 100.0
    assert diagnostics["pct_only_1_valid"] == pytest.approx(20.0)  # exactly one frame has valid=1


def test_compute_action_horizon_diagnostics_only_scopes_train_indices():
    # Two episodes; only episode 0 is in train_indices, episode 1 must be ignored entirely.
    meta = _FakeMeta([(0, 3), (3, 6)])
    diagnostics = compute_action_horizon_diagnostics(meta, train_indices=[0], action_delta_indices=[0])
    assert diagnostics["total_samples"] == 3


def test_compute_action_horizon_diagnostics_empty_train_indices_returns_none_stats():
    meta = _FakeMeta([(0, 5)])
    diagnostics = compute_action_horizon_diagnostics(meta, train_indices=[], action_delta_indices=[0, 1, 2])
    assert diagnostics["total_samples"] == 0
    assert diagnostics["mean_valid_actions"] is None


# --- per-action-dimension loss diagnostic (memorization test, Part 5) -----------


def test_training_config_log_action_dim_loss_defaults_false(tmp_path):
    config = TrainingConfig(
        dataset_root=tmp_path / "ds", splits_path=tmp_path / "splits.yaml", output_dir=tmp_path / "out",
    )
    assert config.log_action_dim_loss is False


def test_action_dim_loss_log_fields_header():
    assert ACTION_DIM_LOSS_LOG_FIELDS == ("step", "total_loss", "linear_loss", "angular_loss")


class _FakeActionDimModel:
    """Stand-in for SmolVLAPolicy's inner flow-matching submodule
    (policy.model): returns a fixed, known per-position loss tensor so the
    test can hand-verify compute_action_dim_losses' masking/truncation/
    splitting arithmetic without a real GPU/SmolVLA model."""

    def forward(self, images, img_masks, lang_tokens, lang_masks, state, actions, noise, time):
        import torch

        batch_size, chunk_size = actions.shape[0], actions.shape[1]
        losses = torch.zeros(batch_size, chunk_size, 4)
        losses[:, :, 0] = 1.0
        losses[:, :, 1] = 2.0
        losses[:, :, 2:] = 9.0  # extra padded action dims real SmolVLA truncates away via max_action_dim
        return losses


class _FakeActionDimConfig:
    max_action_dim = 2


class _FakeActionDimPolicy:
    def __init__(self):
        self.model = _FakeActionDimModel()
        self.config = _FakeActionDimConfig()

    def prepare_images(self, batch):
        return [], []

    def prepare_state(self, batch):
        return batch["observation.state"]

    def prepare_action(self, batch):
        return batch["action"]


def _action_dim_loss_batch(padded):
    import torch

    return {
        "action": torch.zeros(1, 4, 2),
        "observation.state": torch.zeros(1, 6),
        "observation.language.tokens": torch.zeros(1, 5, dtype=torch.long),
        "observation.language.attention_mask": torch.ones(1, 5, dtype=torch.bool),
        **({"actions_id_pad": torch.tensor([padded])} if padded is not None else {}),
    }


def test_compute_action_dim_losses_masks_and_splits_by_dimension():
    # Final 2 of 4 timesteps padded -> their contribution to both dims is zeroed before averaging.
    batch = _action_dim_loss_batch([False, False, True, True])
    result = compute_action_dim_losses(_FakeActionDimPolicy(), batch)
    assert result["linear_loss"] == pytest.approx(0.5)   # (1+1+0+0)/4
    assert result["angular_loss"] == pytest.approx(1.0)  # (2+2+0+0)/4
    assert result["total_loss"] == pytest.approx(0.75)   # mean of the two dims above, truncated to max_action_dim=2


def test_compute_action_dim_losses_without_padding_key_applies_no_mask():
    batch = _action_dim_loss_batch(None)
    result = compute_action_dim_losses(_FakeActionDimPolicy(), batch)
    assert result["linear_loss"] == pytest.approx(1.0)
    assert result["angular_loss"] == pytest.approx(2.0)
    assert result["total_loss"] == pytest.approx(1.5)


def test_compute_action_dim_losses_truncates_away_extra_action_dims():
    # dims 2/3 (value 9.0) must never leak into linear_loss/angular_loss/total_loss.
    batch = _action_dim_loss_batch(None)
    result = compute_action_dim_losses(_FakeActionDimPolicy(), batch)
    assert result["total_loss"] < 9.0


# --- compute_full_action_dim_losses / per_dimension_loss_means / classify_action_dim_participation /
# compute_masked_action_dim_loss (continuous-action-fitting investigation, Parts 1-3) ------------------


class _FakeFullDimAction:
    shape = (2,)  # real rover action width: [linear_velocity_mps, angular_velocity_radps]


class _FakeFullDimConfig:
    max_action_dim = 4
    action_feature = _FakeFullDimAction()


class _FakeFullDimModel:
    """Known per-dim loss: dims 0/1 are the real action dims, dims 2/3 stand in
    for SmolVLA's zero-padded (but nonzero-loss) dimensions 2..31."""

    def __init__(self, padded_values=(5.0, 7.0)):
        self.padded_values = padded_values

    def forward(self, images, img_masks, lang_tokens, lang_masks, state, actions, noise, time):
        import torch

        batch_size, chunk_size = actions.shape[0], actions.shape[1]
        losses = torch.zeros(batch_size, chunk_size, 4)
        losses[:, :, 0] = 1.0
        losses[:, :, 1] = 2.0
        losses[:, :, 2] = self.padded_values[0]
        losses[:, :, 3] = self.padded_values[1]
        return losses


class _FakeFullDimPolicy:
    def __init__(self, padded_values=(5.0, 7.0)):
        self.model = _FakeFullDimModel(padded_values)
        self.config = _FakeFullDimConfig()

    def prepare_images(self, batch):
        return [], []

    def prepare_state(self, batch):
        return batch["observation.state"]

    def prepare_action(self, batch):
        return batch["action"]


def test_per_dimension_loss_means():
    import torch

    losses = torch.zeros(2, 3, 4)
    losses[:, :, 0] = 1.0
    losses[:, :, 1] = 2.0
    losses[:, :, 2] = 5.0
    losses[:, :, 3] = 7.0
    means = per_dimension_loss_means(losses)
    assert means == pytest.approx([1.0, 2.0, 5.0, 7.0])


def test_classify_action_dim_participation_detects_padded_contribution():
    result = classify_action_dim_participation([1.0, 2.0, 5.0, 7.0], real_action_dim=2)
    assert result["verdict"] == "PADDED ACTION DIMS CONTRIBUTE TO LOSS"
    assert result["real_dims_loss_sum"] == pytest.approx(3.0)
    assert result["padded_dims_loss_sum"] == pytest.approx(12.0)
    assert result["real_dims_fraction_of_total"] == pytest.approx(3.0 / 15.0)


def test_classify_action_dim_participation_only_real_dims():
    result = classify_action_dim_participation([1.0, 2.0, 0.0, 0.0], real_action_dim=2)
    assert result["verdict"] == "ONLY REAL ACTION DIMS CONTRIBUTE"
    assert result["padded_dims_fraction_of_total"] == pytest.approx(0.0)


def test_compute_full_action_dim_losses_not_truncated_by_action_dim():
    batch = _action_dim_loss_batch(None)
    losses = compute_full_action_dim_losses(_FakeFullDimPolicy(), batch)
    assert list(losses.shape) == [1, 4, 4]  # NOT truncated to max_action_dim/real_action_dim


def test_compute_full_action_dim_losses_applies_time_padding_mask():
    batch = _action_dim_loss_batch([False, False, True, True])
    losses = compute_full_action_dim_losses(_FakeFullDimPolicy(), batch)
    assert per_dimension_loss_means(losses) == pytest.approx([0.5, 1.0, 2.5, 3.5])


def test_compute_masked_action_dim_loss_excludes_padded_dims_entirely():
    batch = _action_dim_loss_batch(None)
    loss_small_padding = compute_masked_action_dim_loss(_FakeFullDimPolicy(padded_values=(5.0, 7.0)), batch)
    loss_huge_padding = compute_masked_action_dim_loss(_FakeFullDimPolicy(padded_values=(500.0, 700.0)), batch)
    # Both only average dims 0/1 (1.0, 2.0) -> identical regardless of padded-dim magnitude.
    assert loss_small_padding.item() == pytest.approx(1.5)
    assert loss_huge_padding.item() == pytest.approx(1.5)


def test_compute_masked_action_dim_loss_still_applies_time_padding_mask():
    batch = _action_dim_loss_batch([False, False, True, True])
    loss = compute_masked_action_dim_loss(_FakeFullDimPolicy(), batch)
    assert loss.item() == pytest.approx(0.75)  # mean of dims 0/1 means (0.5, 1.0) from the time-masked test above


# --- targeted continuous-action loss weighting (resolve_action_dim_index /
# build_action_dim_weights / compute_zero_omega_mask / compute_action_dim_weight_tensor /
# compute_weighted_masked_action_dim_loss) ---------------------------------------------------


def test_resolve_action_dim_index_looks_up_by_name_not_position():
    assert resolve_action_dim_index(ROVER_ACTION_FIELDS, "linear_velocity_mps") == 0
    assert resolve_action_dim_index(ROVER_ACTION_FIELDS, "angular_velocity_radps") == 1
    # Reversed order must still resolve correctly -- proves this is a name lookup, not a
    # hardcoded index 0/1.
    reversed_fields = ("angular_velocity_radps", "linear_velocity_mps")
    assert resolve_action_dim_index(reversed_fields, "linear_velocity_mps") == 1
    assert resolve_action_dim_index(reversed_fields, "angular_velocity_radps") == 0


def test_resolve_action_dim_index_unknown_field_raises():
    with pytest.raises(ValueError, match="not found"):
        resolve_action_dim_index(ROVER_ACTION_FIELDS, "left_wheel_velocity_mps")


def test_build_action_dim_weights_defaults_are_all_ones():
    assert build_action_dim_weights(ROVER_ACTION_FIELDS) == [1.0, 1.0]


def test_build_action_dim_weights_maps_by_name():
    weights = build_action_dim_weights(ROVER_ACTION_FIELDS, linear_action_weight=1.0, angular_action_weight=2.0)
    assert weights == [1.0, 2.0]
    # Reversed field order -> weight follows the NAME, not the position.
    reversed_fields = ("angular_velocity_radps", "linear_velocity_mps")
    weights_reversed = build_action_dim_weights(reversed_fields, linear_action_weight=1.0, angular_action_weight=2.0)
    assert weights_reversed == [2.0, 1.0]


def test_compute_zero_omega_mask_item4_omega_0_049_is_weighted():
    import torch

    raw = torch.tensor([[[0.1, 0.049]]])  # (batch=1, chunk=1, dims=2)
    mask = compute_zero_omega_mask(raw, angular_dim_index=1, threshold=0.05)
    assert mask.item() is True


def test_compute_zero_omega_mask_item5_omega_0_051_is_not_weighted():
    import torch

    raw = torch.tensor([[[0.1, 0.051]]])
    mask = compute_zero_omega_mask(raw, angular_dim_index=1, threshold=0.05)
    assert mask.item() is False


def test_compute_zero_omega_mask_would_misclassify_if_given_normalized_values():
    """Item 8: proves the threshold is applied directly to whatever tensor is passed in --
    this function has no normalization-stats parameter, so passing the RAW tensor (as
    train()'s _next_batch does) is what keeps the classification normalization-invariant.
    Passing something normalization-shaped instead demonstrably breaks it, which is exactly
    why Part 2 requires the raw tensor."""
    import torch

    raw = torch.tensor([[[0.1, 0.03]]])  # raw omega = 0.03 -- near-zero (<= 0.05)
    assert compute_zero_omega_mask(raw, angular_dim_index=1, threshold=0.05).item() is True

    normalized_stand_in = torch.tensor([[[2.0, -1.8]]])  # same sample, hypothetically z-scored
    assert compute_zero_omega_mask(normalized_stand_in, angular_dim_index=1, threshold=0.05).item() is False


def test_compute_action_dim_weight_tensor_default_is_all_ones():
    import torch

    losses = torch.rand(2, 3, 2)
    raw_actions = torch.rand(2, 3, 2)
    weights = compute_action_dim_weight_tensor(losses, raw_actions, ROVER_ACTION_FIELDS)
    assert torch.equal(weights, torch.ones_like(losses))


def test_compute_action_dim_weight_tensor_angular_weight_doubles_omega_dim_only():
    import torch

    losses = torch.ones(1, 1, 2)
    raw_actions = torch.tensor([[[0.1, 0.3]]])  # omega=0.3, well outside the zero deadband
    weights = compute_action_dim_weight_tensor(losses, raw_actions, ROVER_ACTION_FIELDS, angular_action_weight=2.0)
    assert weights[0, 0, 0].item() == pytest.approx(1.0)  # linear dim untouched
    assert weights[0, 0, 1].item() == pytest.approx(2.0)  # angular dim doubled


def test_compute_action_dim_weight_tensor_zero_omega_weight_applies_only_near_zero():
    import torch

    losses = torch.ones(1, 2, 2)
    # timestep 0: omega=0.03 (near-zero) -- timestep 1: omega=0.3 (normal turning)
    raw_actions = torch.tensor([[[0.1, 0.03], [0.1, 0.3]]])
    weights = compute_action_dim_weight_tensor(losses, raw_actions, ROVER_ACTION_FIELDS, zero_omega_weight=3.0)
    assert weights[0, 0, 1].item() == pytest.approx(3.0)  # near-zero timestep weighted
    assert weights[0, 1, 1].item() == pytest.approx(1.0)  # normal-turning timestep untouched
    assert weights[0, 0, 0].item() == pytest.approx(1.0)  # linear dim never touched by zero_omega_weight
    assert weights[0, 1, 0].item() == pytest.approx(1.0)


def test_compute_action_dim_weight_tensor_angular_and_zero_omega_combine_multiplicatively():
    import torch

    losses = torch.ones(1, 1, 2)
    raw_actions = torch.tensor([[[0.1, 0.02]]])  # near-zero omega
    weights = compute_action_dim_weight_tensor(
        losses, raw_actions, ROVER_ACTION_FIELDS, angular_action_weight=2.0, zero_omega_weight=3.0,
    )
    assert weights[0, 0, 1].item() == pytest.approx(6.0)  # 2 * 3, documented combination rule


def test_compute_action_dim_weight_tensor_padded_timestep_losses_stay_zero():
    """Item 6: padded timesteps are already zeroed upstream (time-padding mask, applied
    before this function ever sees `losses`); multiplying by any weight must keep them zero."""
    import torch

    losses = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])  # timestep 1 already zeroed (padded)
    raw_actions = torch.tensor([[[0.1, 0.02], [0.1, 0.02]]])  # both near-zero by raw value
    weights = compute_action_dim_weight_tensor(
        losses, raw_actions, ROVER_ACTION_FIELDS, angular_action_weight=2.0, zero_omega_weight=3.0,
    )
    weighted = losses * weights
    assert weighted[0, 1, 0].item() == pytest.approx(0.0)
    assert weighted[0, 1, 1].item() == pytest.approx(0.0)
    assert weighted[0, 0, 1].item() == pytest.approx(6.0)  # non-padded timestep still weighted


def test_compute_action_dim_weight_tensor_never_touches_padded_action_dims():
    """Item 7: compute_weighted_masked_action_dim_loss() truncates `losses` to the real
    action width BEFORE building the weight tensor, so this function's output can never be
    wider than `losses` itself -- padded action dims (beyond the real 2) are never in scope."""
    import torch

    losses = torch.ones(1, 1, 2)  # already truncated to the real action width, as the caller does
    raw_actions = torch.tensor([[[0.1, 0.02]]])
    weights = compute_action_dim_weight_tensor(losses, raw_actions, ROVER_ACTION_FIELDS, zero_omega_weight=3.0)
    assert list(weights.shape) == [1, 1, 2]


def test_compute_weighted_masked_action_dim_loss_default_weights_match_unweighted(tmp_path):
    """Item 1: default weights (1/1/1) reproduce compute_masked_action_dim_loss()'s exact
    scalar loss on the SAME fake policy/batch used to test that function."""
    import torch

    batch = _action_dim_loss_batch([False, False, True, True])
    raw_actions = torch.zeros(1, 4, 2)
    unweighted = compute_masked_action_dim_loss(_FakeFullDimPolicy(), batch)
    weighted = compute_weighted_masked_action_dim_loss(
        _FakeFullDimPolicy(), batch, raw_actions, action_fields=ROVER_ACTION_FIELDS,
    )
    assert weighted.item() == pytest.approx(unweighted.item())
    assert weighted.item() == pytest.approx(0.75)


def test_compute_weighted_masked_action_dim_loss_angular_weight_changes_scalar_loss():
    """Item 2: angular_action_weight=2 changes the scalar loss in exactly the way hand
    computation predicts (only the omega dimension's contribution doubles)."""
    import torch

    batch = _action_dim_loss_batch(None)  # no time-padding; dims 0/1 = 1.0/2.0 per the fake model
    raw_actions = torch.full((1, 4, 2), 0.3)  # omega=0.3, outside the zero deadband
    weighted = compute_weighted_masked_action_dim_loss(
        _FakeFullDimPolicy(), batch, raw_actions, action_fields=ROVER_ACTION_FIELDS, angular_action_weight=2.0,
    )
    # dim 0 contributes 1.0, dim 1 contributes 2.0*2.0=4.0 -> mean of (1.0, 4.0) = 2.5
    assert weighted.item() == pytest.approx(2.5)


def test_compute_weighted_masked_action_dim_loss_mismatched_action_fields_raises():
    import torch

    batch = _action_dim_loss_batch(None)
    raw_actions = torch.zeros(1, 4, 2)
    with pytest.raises(ValueError, match="does not match"):
        compute_weighted_masked_action_dim_loss(
            _FakeFullDimPolicy(), batch, raw_actions, action_fields=("only_one_field",),
        )


def test_optimizer_preset_rejects_unknown_value(tmp_path):
    with pytest.raises(ValueError, match="optimizer_preset"):
        TrainingConfig(
            dataset_root=tmp_path, splits_path=tmp_path / "splits.yaml", output_dir=tmp_path / "out",
            optimizer_preset="bogus",
        )


def test_mask_padded_action_dims_and_optimizer_preset_default():
    config = TrainingConfig(
        dataset_root="d", splits_path="s", output_dir="o",
    )
    assert config.mask_padded_action_dims is False
    assert config.optimizer_preset == "legacy"
    assert config.checkpoint_steps is None
    assert config.resume_from is None
    assert config.linear_action_weight == 1.0
    assert config.angular_action_weight == 1.0
    assert config.zero_omega_weight == 1.0
    assert config.zero_omega_threshold_radps == 0.05


@pytest.mark.parametrize("field_name", ["linear_action_weight", "angular_action_weight", "zero_omega_weight"])
def test_training_config_rejects_non_positive_loss_weights(field_name, tmp_path):
    with pytest.raises(ValueError, match=field_name):
        TrainingConfig(dataset_root=tmp_path, splits_path=tmp_path / "s.yaml", output_dir=tmp_path / "o", **{field_name: 0.0})


def test_training_config_rejects_negative_zero_omega_threshold(tmp_path):
    with pytest.raises(ValueError, match="zero_omega_threshold_radps"):
        TrainingConfig(dataset_root=tmp_path, splits_path=tmp_path / "s.yaml", output_dir=tmp_path / "o", zero_omega_threshold_radps=-0.01)


def test_training_config_accepts_custom_loss_weights(tmp_path):
    config = TrainingConfig(
        dataset_root=tmp_path, splits_path=tmp_path / "s.yaml", output_dir=tmp_path / "o",
        linear_action_weight=1.0, angular_action_weight=2.0, zero_omega_weight=3.0,
    )
    assert (config.linear_action_weight, config.angular_action_weight, config.zero_omega_weight) == (1.0, 2.0, 3.0)


# --- Part 4: resume-safe checkpointing (save_training_state/load_training_state/RNG) --------


def test_save_and_load_training_state_roundtrip(tmp_path):
    import torch

    from vla.training import load_training_state, save_training_state

    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    # Take a real step so the optimizer has non-empty internal state to round-trip.
    loss = model(torch.ones(1, 2)).sum()
    loss.backward()
    optimizer.step()

    config = TrainingConfig(dataset_root=tmp_path, splits_path=tmp_path / "s.yaml", output_dir=tmp_path / "o", steps=10)
    path = tmp_path / "checkpoint" / "training_state.pt"
    save_training_state(path, optimizer=optimizer, scheduler=None, global_step=7, config=config)
    assert path.is_file()

    loaded = load_training_state(path)
    assert loaded["global_step"] == 7
    assert loaded["scheduler_state_dict"] is None
    assert len(loaded["optimizer_state_dict"]["state"]) > 0
    assert loaded["config"]["steps"] == 10
    # Path fields must serialize as strings, not raw Path objects.
    assert isinstance(loaded["config"]["dataset_root"], str)

    # The round-tripped state_dict actually restores into a fresh optimizer of the same shape.
    model2 = torch.nn.Linear(2, 2)
    optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-4)
    optimizer2.load_state_dict(loaded["optimizer_state_dict"])
    assert len(optimizer2.state) > 0


def test_rng_state_capture_and_restore_reproduces_sequence():
    from vla.training import capture_rng_state, restore_rng_state

    random.seed(123)
    state = capture_rng_state()
    sequence_a = [random.random() for _ in range(5)]

    restore_rng_state(state)
    sequence_b = [random.random() for _ in range(5)]

    assert sequence_a == sequence_b


def test_resume_from_defaults_to_none_and_accepts_path(tmp_path):
    config = TrainingConfig(
        dataset_root=tmp_path, splits_path=tmp_path / "s.yaml", output_dir=tmp_path / "o",
        resume_from=tmp_path / "checkpoint",
    )
    assert config.resume_from == tmp_path / "checkpoint"


def test_checkpoint_steps_accepts_values_within_range(tmp_path):
    config = TrainingConfig(
        dataset_root=tmp_path, splits_path=tmp_path / "splits.yaml", output_dir=tmp_path / "out",
        steps=10000, checkpoint_steps=(3000, 5000, 7500, 10000),
    )
    assert config.checkpoint_steps == (3000, 5000, 7500, 10000)


def test_checkpoint_steps_rejects_value_above_steps(tmp_path):
    with pytest.raises(ValueError, match="checkpoint_steps"):
        TrainingConfig(
            dataset_root=tmp_path, splits_path=tmp_path / "splits.yaml", output_dir=tmp_path / "out",
            steps=1000, checkpoint_steps=(500, 2000),
        )


def test_checkpoint_steps_rejects_value_below_one(tmp_path):
    with pytest.raises(ValueError, match="checkpoint_steps"):
        TrainingConfig(
            dataset_root=tmp_path, splits_path=tmp_path / "splits.yaml", output_dir=tmp_path / "out",
            steps=1000, checkpoint_steps=(0, 500),
        )
