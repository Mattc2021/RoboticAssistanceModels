"""Unit tests for src/vla/inference.py -- the shared FP32/FP16 inference-
precision abstraction and the FP32-vs-FP16 output-comparison helper used by
scripts/benchmark_smolvla_jetson.py and scripts/run_rover_vla.py. None of
these require CUDA, a Jetson, or a real checkpoint: inference_context's
fp32 path is a true no-op testable on any device, and its fp16 path is
tested only for the (CPU-raisable, no-CUDA-required) rejection case.
"""
from __future__ import annotations

import math
from contextlib import nullcontext

import pytest

from vla.inference import (
    SUPPORTED_PRECISIONS,
    InferenceConfig,
    PrecisionComparisonResult,
    aggregate_precision_comparisons,
    build_inference_metadata,
    compare_precision_actions,
    inference_context,
)

# =============================================================================
# InferenceConfig / precision validation
# =============================================================================


def test_inference_config_defaults_to_fp32():
    assert InferenceConfig().precision == "fp32"


def test_inference_config_rejects_unsupported_precision():
    with pytest.raises(ValueError, match="Unsupported precision"):
        InferenceConfig(precision="int8")


# =============================================================================
# Required test 1: FP32 context is a true no-op
# =============================================================================


def test_inference_context_fp32_is_a_true_noop_on_cpu():
    import torch

    ctx = inference_context(torch.device("cpu"), "fp32")
    assert isinstance(ctx, type(nullcontext()))
    with ctx:
        pass  # must not raise, regardless of device


def test_inference_context_fp32_is_a_true_noop_on_a_fake_cuda_like_device():
    # fp32 must never require CUDA -- confirmed with a device-like object that merely
    # claims type "cuda" but is never actually touched (no torch.cuda call happens).
    class _FakeDevice:
        type = "cuda"

    ctx = inference_context(_FakeDevice(), "fp32")
    assert isinstance(ctx, type(nullcontext()))


# =============================================================================
# Required test 2: FP16 rejects non-CUDA device clearly
# =============================================================================


def test_inference_context_fp16_rejects_cpu_device_clearly():
    import torch

    with pytest.raises(ValueError, match="fp16 requires a CUDA device"):
        inference_context(torch.device("cpu"), "fp16")


# =============================================================================
# Required test 3: unsupported precision string is rejected
# =============================================================================


def test_inference_context_rejects_unsupported_precision_string():
    import torch

    with pytest.raises(ValueError, match="Unsupported precision"):
        inference_context(torch.device("cpu"), "int8")


def test_supported_precisions_contains_exactly_fp32_and_fp16():
    assert set(SUPPORTED_PRECISIONS) == {"fp32", "fp16"}


# =============================================================================
# Required test 8 (metadata shape)
# =============================================================================


def test_build_inference_metadata_records_precision():
    assert build_inference_metadata("fp16") == {"precision": "fp16"}
    assert build_inference_metadata("fp32") == {"precision": "fp32"}


# =============================================================================
# Required test 9: FP32-vs-FP16 comparison helper
# =============================================================================


def test_compare_precision_actions_records_mean_and_max_abs_diff():
    result = compare_precision_actions([1.0, 0.2], [1.1, 0.25])
    assert isinstance(result, PrecisionComparisonResult)
    assert result.per_dim_abs_diff == pytest.approx((0.1, 0.05))
    assert result.mean_abs_diff == pytest.approx(0.075)
    assert result.max_abs_diff == pytest.approx(0.1)


def test_compare_precision_actions_separates_linear_and_angular_diffs():
    result = compare_precision_actions([1.0, 0.2], [1.1, 0.25])
    assert result.linear_abs_diff == pytest.approx(0.1)
    assert result.angular_abs_diff == pytest.approx(0.05)


def test_compare_precision_actions_identical_actions_have_zero_diff():
    result = compare_precision_actions([0.3, -0.4], [0.3, -0.4])
    assert result.mean_abs_diff == pytest.approx(0.0)
    assert result.max_abs_diff == pytest.approx(0.0)
    assert result.finite_agreement is True
    assert result.linear_sign_agreement is True
    assert result.angular_sign_agreement is True
    assert result.stop_move_agreement is True


def test_compare_precision_actions_records_finite_agreement_when_one_side_is_nan():
    result = compare_precision_actions([1.0, 0.2], [float("nan"), 0.2])
    assert result.fp32_finite is True
    assert result.fp16_finite is False
    assert result.finite_agreement is False
    # never fabricate a numeric diff against a non-finite value
    assert result.mean_abs_diff is None
    assert result.max_abs_diff is None
    assert result.linear_sign_agreement is None
    assert result.angular_sign_agreement is None
    assert result.stop_move_agreement is None


def test_compare_precision_actions_detects_sign_disagreement():
    # fp32 turns left (positive omega), fp16 turns right (negative omega).
    result = compare_precision_actions([0.0, 0.2], [0.0, -0.2])
    assert result.angular_sign_agreement is False


def test_compare_precision_actions_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="length mismatch"):
        compare_precision_actions([1.0, 0.2], [1.0, 0.2, 0.3])


def test_compare_precision_actions_handles_action_widths_other_than_two():
    # per-dim diffs must generalize -- not hardcoded to exactly 2 dims.
    result = compare_precision_actions([1.0, 2.0, 3.0], [1.1, 2.1, 3.1])
    assert result.per_dim_abs_diff == pytest.approx((0.1, 0.1, 0.1))
    assert result.mean_abs_diff == pytest.approx(0.1)


# =============================================================================
# Required test 10: comparison uses identical fixed noise
# =============================================================================


def test_generate_fixed_noise_is_identical_for_the_same_seed():
    # vla.evaluation.generate_fixed_noise is the exact helper Part 5 requires both
    # precision modes to share -- confirms it is deterministic given the same inputs,
    # which is what makes an FP32-vs-FP16 comparison meaningful in the first place.
    import torch

    from vla.evaluation import generate_fixed_noise

    device = torch.device("cpu")
    noise1 = generate_fixed_noise(1, 10, 32, device, seed=42)
    noise2 = generate_fixed_noise(1, 10, 32, device, seed=42)
    assert torch.equal(noise1, noise2)


def test_generate_fixed_noise_differs_for_different_seeds():
    import torch

    from vla.evaluation import generate_fixed_noise

    device = torch.device("cpu")
    noise1 = generate_fixed_noise(1, 10, 32, device, seed=42)
    noise2 = generate_fixed_noise(1, 10, 32, device, seed=43)
    assert not torch.equal(noise1, noise2)


# =============================================================================
# aggregate_precision_comparisons
# =============================================================================


def test_aggregate_precision_comparisons_empty_list():
    assert aggregate_precision_comparisons([]) == {"num_comparisons": 0}


def test_aggregate_precision_comparisons_computes_means_and_rates():
    results = [
        compare_precision_actions([1.0, 0.1], [1.0, 0.1]),   # zero diff, all agree
        compare_precision_actions([1.0, 0.1], [1.2, 0.3]),   # 0.2 diff on each dim
    ]
    agg = aggregate_precision_comparisons(results)
    assert agg["num_comparisons"] == 2
    assert agg["mean_abs_action_diff"] == pytest.approx(0.1)
    assert agg["max_abs_action_diff"] == pytest.approx(0.2)
    assert agg["finite_output_agreement_rate"] == pytest.approx(1.0)
    assert agg["angular_sign_agreement_rate"] == pytest.approx(1.0)


def test_aggregate_precision_comparisons_never_fabricates_a_rate_when_all_are_none():
    result = compare_precision_actions([float("nan"), 0.1], [1.0, 0.1])
    agg = aggregate_precision_comparisons([result])
    assert agg["mean_abs_action_diff"] is None
    assert agg["linear_sign_agreement_rate"] is None
