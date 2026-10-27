import math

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

    def predict_action_chunk(self, batch):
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

    def predict_action_chunk(self, batch):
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
