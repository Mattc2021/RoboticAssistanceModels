import math

import pytest

from vla.evaluation import (
    FAILURE_CATEGORIES,
    _classify_failure,
    _is_stop,
    _motion_category,
    _turn_direction_agrees,
    _wheel_is_stop,
    _wheel_motion_category,
    _wheel_steering_agrees,
    write_failure_analysis_csv,
    write_summary,
)


# --- motion category / stop -----------------------------------------------------


def test_motion_category_forward():
    assert _motion_category(0.3) == "forward"


def test_motion_category_reverse():
    assert _motion_category(-0.3) == "reverse"


def test_motion_category_stop_near_zero():
    assert _motion_category(0.01) == "stop"


def test_is_stop_true_near_zero():
    assert _is_stop(0.01, -0.01) is True


def test_is_stop_false_when_moving():
    assert _is_stop(0.3, 0.0) is False


# --- turn direction agreement -----------------------------------------------


def test_turn_direction_agrees_same_sign():
    assert _turn_direction_agrees(0.3, 0.4) is True


def test_turn_direction_disagrees_opposite_sign():
    assert _turn_direction_agrees(0.3, -0.4) is False


def test_turn_direction_agrees_both_near_zero():
    assert _turn_direction_agrees(0.01, -0.01) is True


def test_turn_direction_disagrees_one_near_zero_one_not():
    assert _turn_direction_agrees(0.01, 0.4) is False


# --- failure classification -------------------------------------------------


def test_classify_fail_to_stop():
    category = _classify_failure(pred=(0.3, 0.0), expert=(0.0, 0.0))
    assert category == "FAIL_TO_STOP"


def test_classify_wrong_turn_direction():
    category = _classify_failure(pred=(0.0, -0.4), expert=(0.0, 0.4))
    assert category == "WRONG_TURN_DIRECTION"


def test_classify_overshoot():
    category = _classify_failure(pred=(0.6, 0.0), expert=(0.2, 0.0))
    assert category == "OVERSHOOT"


def test_classify_none_when_actions_agree():
    category = _classify_failure(pred=(0.3, 0.1), expert=(0.32, 0.11))
    assert category is None


def test_classify_other_for_nonfinite_prediction():
    category = _classify_failure(pred=(math.nan, 0.0), expert=(0.3, 0.0))
    assert category == "OTHER"


def test_all_categories_are_known_constants():
    for name in ("WRONG_TURN_DIRECTION", "OVERSHOOT", "FAIL_TO_STOP", "OSCILLATION",
                 "COLLISION", "TARGET_LOST", "STUCK", "LANGUAGE_CONFUSION", "OTHER"):
        assert name in FAILURE_CATEGORIES


# --- output writers ----------------------------------------------------------


def test_write_failure_analysis_csv(tmp_path):
    rows = [{"frame": 0, "episode_index": 0, "pred_v": 0.1, "pred_omega": 0.0,
             "expert_v": 0.1, "expert_omega": 0.0, "failure_category": ""}]
    path = tmp_path / "failures.csv"
    write_failure_analysis_csv(rows, path)
    content = path.read_text(encoding="utf-8")
    assert "frame" in content
    assert "0.1" in content


def test_write_summary(tmp_path):
    from vla.evaluation import OfflineEvalSummary
    summary = OfflineEvalSummary(num_frames=10, mae_linear_velocity=0.05)
    path = tmp_path / "summary.json"
    write_summary(summary, path)
    import json
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["num_frames"] == 10
    assert data["mae_linear_velocity"] == 0.05

# --- schema 2.0 wheel-velocity helpers ---------------------------------------


def test_wheel_motion_category_forward():
    assert _wheel_motion_category(0.4, 0.5) == "forward"


def test_wheel_motion_category_reverse():
    assert _wheel_motion_category(-0.4, -0.5) == "reverse"


def test_wheel_is_stop_requires_both_wheels_near_zero():
    assert _wheel_is_stop(0.01, -0.01) is True
    assert _wheel_is_stop(0.2, 0.0) is False


def test_wheel_steering_agreement_uses_right_minus_left_direction():
    # Both pairs imply positive yaw signal (right - left > 0).
    assert _wheel_steering_agrees((0.1, 0.4), (0.2, 0.5)) is True
    assert _wheel_steering_agrees((0.4, 0.1), (0.2, 0.5)) is False


def test_failure_csv_supports_schema2_columns(tmp_path):
    rows = [{
        "frame": 0,
        "episode_index": 0,
        "pred_left_wheel_velocity_mps": 0.1,
        "pred_right_wheel_velocity_mps": 0.2,
        "expert_left_wheel_velocity_mps": 0.1,
        "expert_right_wheel_velocity_mps": 0.25,
        "failure_category": "",
    }]
    path = tmp_path / "wheel_failures.csv"
    write_failure_analysis_csv(rows, path)
    content = path.read_text(encoding="utf-8")
    assert "pred_left_wheel_velocity_mps" in content
    assert "expert_right_wheel_velocity_mps" in content


# --- evaluate_offline, schema 3.0 (fully fake policy/dataset -- no GPU/SmolVLA) --


class _FakeOfflineDataset:
    """torch.utils.data.Dataset of perfect predictions, so evaluate_offline's
    metrics are fully deterministic without any real model."""

    def __init__(self, actions, episode_indices):
        self._actions = actions
        self._episode_indices = episode_indices

    def __len__(self):
        return len(self._actions)

    def __getitem__(self, i):
        import torch

        return {"action": torch.tensor(self._actions[i], dtype=torch.float32),
                "episode_index": torch.tensor(self._episode_indices[i], dtype=torch.int64)}


class _FakePolicy:
    """predict_action_chunk echoes the batch's own expert action as a
    single-step chunk -- i.e. a perfect predictor, so MAE/agreement metrics
    come out exactly as expected without training anything real."""

    def eval(self):
        return self

    def predict_action_chunk(self, batch, noise=None):
        return batch["action"].unsqueeze(1)


def test_evaluate_offline_schema_3_0_uses_body_space_metrics_not_wheel_metrics():
    from vla.evaluation import evaluate_offline

    actions = [[0.3, -0.1], [0.0, 0.0], [-0.4, 0.2], [0.5, 0.0]]
    dataset = _FakeOfflineDataset(actions, episode_indices=[0, 0, 1, 1])
    device = "cpu"

    summary, rows = evaluate_offline(
        _FakePolicy(), preprocessor=lambda batch: batch, dataset=dataset, device=device,
        action_fields=("linear_velocity_mps", "angular_velocity_radps"), schema_version="3.0", batch_size=4,
    )

    assert summary.ok
    assert summary.schema_version == "3.0"
    assert summary.action_fields == ["linear_velocity_mps", "angular_velocity_radps"]
    assert summary.num_frames == 4
    assert summary.finite_action_rate == 1.0
    # Perfect predictor -> zero error, full agreement -- the body-space (not wheel) fields populate.
    assert summary.mae_linear_velocity == 0.0
    assert summary.mae_angular_velocity == 0.0
    assert summary.turn_direction_agreement == 1.0
    assert summary.stop_accuracy == 1.0
    assert summary.mae_left_wheel_velocity is None
    assert summary.mae_right_wheel_velocity is None
    assert len(rows) == 4
    assert "pred_v" in rows[0] and "pred_left_wheel_velocity_mps" not in rows[0]


class _FakeNormalizedPolicy:
    """predict_action_chunk returns the expert action scaled by a constant
    factor, simulating a policy whose output is left in normalized space --
    only a correct postprocessor (dividing back by that factor) recovers
    the real expert-scale action."""

    SCALE = 10.0

    def eval(self):
        return self

    def predict_action_chunk(self, batch, noise=None):
        return (batch["action"] * self.SCALE).unsqueeze(1)


def test_evaluate_offline_applies_postprocessor_before_comparing_to_expert():
    from vla.evaluation import evaluate_offline

    actions = [[0.3, -0.1], [0.0, 0.0], [-0.4, 0.2], [0.5, 0.0]]
    dataset = _FakeOfflineDataset(actions, episode_indices=[0, 0, 1, 1])

    def fake_postprocessor(action):
        return action / _FakeNormalizedPolicy.SCALE

    summary, rows = evaluate_offline(
        _FakeNormalizedPolicy(), preprocessor=lambda batch: batch, dataset=dataset, device="cpu",
        postprocessor=fake_postprocessor,
        action_fields=("linear_velocity_mps", "angular_velocity_radps"), schema_version="3.0", batch_size=4,
    )

    assert summary.ok
    # Without the postprocessor these would be off by 10x; with it, the recovered
    # prediction matches the expert action exactly, same as the perfect-predictor case.
    assert summary.mae_linear_velocity == 0.0
    assert summary.mae_angular_velocity == 0.0


def test_evaluate_offline_without_postprocessor_keeps_historical_behavior():
    """postprocessor=None (the default) must behave exactly like before this
    parameter existed -- predictions compared exactly as the policy outputs them."""
    from vla.evaluation import evaluate_offline

    actions = [[0.3, -0.1], [0.0, 0.0], [-0.4, 0.2], [0.5, 0.0]]
    dataset = _FakeOfflineDataset(actions, episode_indices=[0, 0, 1, 1])

    summary, rows = evaluate_offline(
        _FakePolicy(), preprocessor=lambda batch: batch, dataset=dataset, device="cpu",
        action_fields=("linear_velocity_mps", "angular_velocity_radps"), schema_version="3.0", batch_size=4,
    )

    assert summary.ok
    assert summary.mae_linear_velocity == 0.0
    assert summary.mae_angular_velocity == 0.0


# --- evaluation noise control (Part 5/6) -------------------------------------


def test_generate_fixed_noise_same_seed_reproduces_identical_tensor():
    import torch

    from vla.evaluation import generate_fixed_noise

    a = generate_fixed_noise(batch_size=2, chunk_size=5, max_action_dim=3, device=torch.device("cpu"), seed=42)
    b = generate_fixed_noise(batch_size=2, chunk_size=5, max_action_dim=3, device=torch.device("cpu"), seed=42)
    assert torch.equal(a, b)
    assert a.shape == (2, 5, 3)


def test_generate_fixed_noise_different_seeds_produce_different_tensors():
    import torch

    from vla.evaluation import generate_fixed_noise

    a = generate_fixed_noise(batch_size=2, chunk_size=5, max_action_dim=3, device=torch.device("cpu"), seed=1)
    b = generate_fixed_noise(batch_size=2, chunk_size=5, max_action_dim=3, device=torch.device("cpu"), seed=2)
    assert not torch.equal(a, b)


class _FakeNoiseEchoPolicy:
    """predict_action_chunk's output is a deterministic function of the noise
    it receives, so this directly proves evaluate_offline's noise_mode="fixed"
    path actually threads a specific noise tensor into predict_action_chunk
    (not just that the tensor itself is reproducible in isolation)."""

    class _Config:
        chunk_size = 5
        max_action_dim = 2

    config = _Config()

    def eval(self):
        return self

    def predict_action_chunk(self, batch, noise=None):
        import torch

        bsz = batch["action"].shape[0]
        if noise is None:
            value = 0.0
        else:
            value = float(noise.mean())
        return torch.full((bsz, 1, 2), value)


def test_evaluate_offline_fixed_noise_mode_is_reproducible_across_calls():
    from vla.evaluation import evaluate_offline

    actions = [[0.0, 0.0], [0.0, 0.0]]
    dataset = _FakeOfflineDataset(actions, episode_indices=[0, 0])

    summary_a, rows_a = evaluate_offline(
        _FakeNoiseEchoPolicy(), preprocessor=lambda batch: batch, dataset=dataset, device="cpu",
        action_fields=("linear_velocity_mps", "angular_velocity_radps"), schema_version="3.0", batch_size=2,
        noise_mode="fixed", noise_seed=7,
    )
    summary_b, rows_b = evaluate_offline(
        _FakeNoiseEchoPolicy(), preprocessor=lambda batch: batch, dataset=dataset, device="cpu",
        action_fields=("linear_velocity_mps", "angular_velocity_radps"), schema_version="3.0", batch_size=2,
        noise_mode="fixed", noise_seed=7,
    )
    assert rows_a[0]["pred_v"] == rows_b[0]["pred_v"]
    assert rows_a[1]["pred_omega"] == rows_b[1]["pred_omega"]
    assert summary_a.noise_mode == "fixed"
    assert summary_a.noise_seed == 7


def test_evaluate_offline_different_noise_seeds_produce_different_predictions():
    from vla.evaluation import evaluate_offline

    actions = [[0.0, 0.0], [0.0, 0.0]]
    dataset = _FakeOfflineDataset(actions, episode_indices=[0, 0])

    _, rows_seed1 = evaluate_offline(
        _FakeNoiseEchoPolicy(), preprocessor=lambda batch: batch, dataset=dataset, device="cpu",
        action_fields=("linear_velocity_mps", "angular_velocity_radps"), schema_version="3.0", batch_size=2,
        noise_mode="fixed", noise_seed=1,
    )
    _, rows_seed2 = evaluate_offline(
        _FakeNoiseEchoPolicy(), preprocessor=lambda batch: batch, dataset=dataset, device="cpu",
        action_fields=("linear_velocity_mps", "angular_velocity_radps"), schema_version="3.0", batch_size=2,
        noise_mode="fixed", noise_seed=2,
    )
    assert rows_seed1[0]["pred_v"] != rows_seed2[0]["pred_v"]


def test_evaluate_offline_default_noise_mode_is_random():
    from vla.evaluation import evaluate_offline

    actions = [[0.0, 0.0]]
    dataset = _FakeOfflineDataset(actions, episode_indices=[0])
    summary, _ = evaluate_offline(
        _FakePolicy(), preprocessor=lambda batch: batch, dataset=dataset, device="cpu",
        action_fields=("linear_velocity_mps", "angular_velocity_radps"), schema_version="3.0", batch_size=1,
    )
    assert summary.noise_mode == "random"
    assert summary.noise_seed == 0


def test_evaluate_offline_rejects_unsupported_noise_mode():
    from vla.evaluation import evaluate_offline

    dataset = _FakeOfflineDataset([[0.0, 0.0]], episode_indices=[0])
    with pytest.raises(ValueError, match="noise_mode"):
        evaluate_offline(
            _FakePolicy(), preprocessor=lambda batch: batch, dataset=dataset, device="cpu",
            action_fields=("linear_velocity_mps", "angular_velocity_radps"), schema_version="3.0",
            noise_mode="bogus",
        )


class _FakeSequentialPolicy:
    """Cycles through a fixed sequence of action values across successive
    predict_action_chunk calls -- lets num_noise_samples>1's mean/std be
    hand-verified exactly, without any real randomness."""

    def __init__(self, values):
        self._values = values
        self._i = 0

    def eval(self):
        return self

    def predict_action_chunk(self, batch, noise=None):
        import torch

        bsz = batch["action"].shape[0]
        value = self._values[self._i % len(self._values)]
        self._i += 1
        return torch.full((bsz, 1, 2), value)


def test_evaluate_offline_num_noise_samples_one_matches_default_behavior():
    from vla.evaluation import evaluate_offline

    actions = [[0.3, -0.1], [0.0, 0.0], [-0.4, 0.2], [0.5, 0.0]]
    dataset = _FakeOfflineDataset(actions, episode_indices=[0, 0, 1, 1])

    summary_default, rows_default = evaluate_offline(
        _FakePolicy(), preprocessor=lambda batch: batch, dataset=dataset, device="cpu",
        action_fields=("linear_velocity_mps", "angular_velocity_radps"), schema_version="3.0", batch_size=4,
    )
    summary_explicit, rows_explicit = evaluate_offline(
        _FakePolicy(), preprocessor=lambda batch: batch, dataset=dataset, device="cpu",
        action_fields=("linear_velocity_mps", "angular_velocity_radps"), schema_version="3.0", batch_size=4,
        num_noise_samples=1,
    )
    assert rows_default == rows_explicit
    assert summary_default.mae_linear_velocity == summary_explicit.mae_linear_velocity
    assert summary_explicit.mean_prediction_std_v is None
    assert "mean_pred_v" not in rows_explicit[0]


def test_evaluate_offline_num_noise_samples_computes_mean_and_std_correctly():
    from vla.evaluation import evaluate_offline

    # Three sequential draws per frame: 0.0, 0.2, 0.4 -> mean=0.2, pstdev=sqrt(0.08/3).
    policy = _FakeSequentialPolicy([0.0, 0.2, 0.4])
    dataset = _FakeOfflineDataset([[0.2, 0.2]], episode_indices=[0])

    summary, rows = evaluate_offline(
        policy, preprocessor=lambda batch: batch, dataset=dataset, device="cpu",
        action_fields=("linear_velocity_mps", "angular_velocity_radps"), schema_version="3.0", batch_size=1,
        num_noise_samples=3,
    )

    assert rows[0]["pred_v"] == pytest.approx(0.2, abs=1e-6)
    assert rows[0]["mean_pred_v"] == pytest.approx(0.2, abs=1e-6)
    expected_std = ((0.2) ** 2 + 0.0 ** 2 + (0.2) ** 2) ** 0.5 / (3 ** 0.5)
    assert rows[0]["std_pred_v"] == pytest.approx(expected_std, abs=1e-6)
    assert summary.mean_prediction_std_v == pytest.approx(expected_std, abs=1e-6)
    # All three draws agree on class (all "stop" linear, all "straight" angular given
    # value=0.0/0.2/0.4 against TURN_DEADBAND_RADPS/STOP_THRESHOLD_MPS=0.05) except the
    # 0.4 draw, which crosses into "forward"/"left" -- so consistency is < 1.0 but > 0.
    assert 0.0 < summary.angular_sign_consistency <= 1.0
    assert 0.0 < summary.stop_move_consistency <= 1.0


def test_evaluate_offline_rejects_num_noise_samples_below_one():
    from vla.evaluation import evaluate_offline

    dataset = _FakeOfflineDataset([[0.0, 0.0]], episode_indices=[0])
    with pytest.raises(ValueError, match="num_noise_samples"):
        evaluate_offline(
            _FakePolicy(), preprocessor=lambda batch: batch, dataset=dataset, device="cpu",
            action_fields=("linear_velocity_mps", "angular_velocity_radps"), schema_version="3.0",
            num_noise_samples=0,
        )
