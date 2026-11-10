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
    SUPPORTED_COMPILE_MODES,
    SUPPORTED_PRECISIONS,
    ActionComparisonResult,
    CompileResult,
    InferenceConfig,
    PrecisionComparisonResult,
    aggregate_action_comparisons,
    aggregate_precision_comparisons,
    build_inference_metadata,
    collect_dynamo_graph_break_diagnostics,
    compare_action_pair,
    compare_precision_actions,
    compile_policy_for_inference,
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


# =============================================================================
# Generic compare_action_pair / aggregate_action_comparisons (Part 5/6:
# the comparison math generalized beyond "FP32 vs FP16" -- used by
# --compare-to-eager, but not hardcoded to that pair of labels).
# =============================================================================


def test_compare_action_pair_records_mean_max_and_per_dimension_diff():
    result = compare_action_pair([1.0, 0.2], [1.1, 0.25])
    assert isinstance(result, ActionComparisonResult)
    assert result.per_dim_abs_diff == pytest.approx((0.1, 0.05))
    assert result.mean_abs_diff == pytest.approx(0.075)
    assert result.max_abs_diff == pytest.approx(0.1)
    assert result.linear_abs_diff == pytest.approx(0.1)
    assert result.angular_abs_diff == pytest.approx(0.05)


def test_compare_action_pair_reports_sign_and_finite_and_stop_move_agreement():
    identical = compare_action_pair([0.3, -0.4], [0.3, -0.4])
    assert identical.finite_agreement is True
    assert identical.linear_sign_agreement is True
    assert identical.angular_sign_agreement is True
    assert identical.stop_move_agreement is True

    disagreeing = compare_action_pair([0.0, 0.2], [0.0, -0.2])
    assert disagreeing.angular_sign_agreement is False

    one_nan = compare_action_pair([1.0, 0.2], [float("nan"), 0.2])
    assert one_nan.a_finite is True
    assert one_nan.b_finite is False
    assert one_nan.finite_agreement is False
    assert one_nan.mean_abs_diff is None


def test_compare_action_pair_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="length mismatch"):
        compare_action_pair([1.0, 0.2], [1.0, 0.2, 0.3])


def test_aggregate_action_comparisons_matches_shape_of_aggregate_precision_comparisons():
    results = [
        compare_action_pair([1.0, 0.1], [1.0, 0.1]),
        compare_action_pair([1.0, 0.1], [1.2, 0.3]),
    ]
    agg = aggregate_action_comparisons(results)
    assert agg["num_comparisons"] == 2
    assert agg["mean_abs_action_diff"] == pytest.approx(0.1)
    assert agg["max_abs_action_diff"] == pytest.approx(0.2)
    assert agg["finite_output_agreement_rate"] == pytest.approx(1.0)
    assert set(agg) == {
        "num_comparisons", "mean_abs_action_diff", "max_abs_action_diff",
        "mean_abs_linear_diff", "max_abs_linear_diff", "mean_abs_angular_diff", "max_abs_angular_diff",
        "finite_output_agreement_rate", "linear_sign_agreement_rate", "angular_sign_agreement_rate",
        "stop_move_agreement_rate",
    }


def test_aggregate_action_comparisons_empty_list():
    assert aggregate_action_comparisons([]) == {"num_comparisons": 0}


# =============================================================================
# torch.compile support
# =============================================================================
# Required test 1: compile disabled returns original policy unchanged.


def test_compile_disabled_returns_original_policy_unchanged():
    class _FakeModel:
        def denoise_step(self):
            return "original"

    class _FakePolicy:
        def __init__(self):
            self.model = _FakeModel()

    policy = _FakePolicy()
    original_denoise_step = policy.model.denoise_step
    result = compile_policy_for_inference(policy, enabled=False)
    assert isinstance(result, CompileResult)
    assert result.policy is policy
    assert result.compiled is False
    assert result.compile_requested is False
    assert policy.model.denoise_step == original_denoise_step


# Required test 2: invalid compile mode gives a clear error.


def test_compile_rejects_invalid_mode_before_touching_torch_compile():
    class _FakeModel:
        def denoise_step(self):
            raise AssertionError("must never be reached -- mode is rejected before any torch.compile call")

    class _FakePolicy:
        def __init__(self):
            self.model = _FakeModel()

    with pytest.raises(ValueError, match="Unsupported compile mode"):
        compile_policy_for_inference(_FakePolicy(), enabled=True, mode="bogus-mode")


def test_supported_compile_modes_includes_reduce_overhead_default():
    assert "reduce-overhead" in SUPPORTED_COMPILE_MODES


def test_compile_policy_for_inference_never_invokes_the_wrapped_function():
    # torch.compile() only WRAPS -- real compilation is deferred to the first actual call. This
    # confirms compile_policy_for_inference itself never triggers that call (real torch.compile,
    # not mocked, since wrapping alone is fast/CUDA-free and never executes the function body).
    calls = []

    class _FakeModel:
        def denoise_step(self):
            calls.append(1)
            return "called"

    class _FakePolicy:
        def __init__(self):
            self.model = _FakeModel()

    policy = _FakePolicy()
    result = compile_policy_for_inference(policy, enabled=True, mode="reduce-overhead")
    assert calls == []
    assert result.compiled is True
    assert result.mode == "reduce-overhead"
    assert "denoise_step" in result.compile_target
    assert isinstance(result.compile_setup_time_s, float)
    assert result.compile_setup_time_s >= 0.0


def test_compile_policy_for_inference_wires_torch_compile_output_onto_denoise_step(monkeypatch):
    # Mocks torch.compile itself (per the task's "use mocks/fakes for torch.compile in regular
    # unit tests") to verify the wiring/mode-passthrough logic without ever invoking Dynamo.
    import torch as torch_module

    sentinel = object()
    captured = {}

    def fake_compile(fn, mode=None):
        captured["fn"] = fn
        captured["mode"] = mode
        return sentinel

    monkeypatch.setattr(torch_module, "compile", fake_compile)

    class _FakeModel:
        def denoise_step(self):
            return "original"

    class _FakePolicy:
        def __init__(self):
            self.model = _FakeModel()

    policy = _FakePolicy()
    original_denoise_step = policy.model.denoise_step
    result = compile_policy_for_inference(policy, enabled=True, mode="max-autotune")

    assert result.policy.model.denoise_step is sentinel
    assert captured["mode"] == "max-autotune"
    assert captured["fn"] == original_denoise_step


def test_collect_dynamo_graph_break_diagnostics_never_raises():
    # Best-effort: must return None or a dict, never raise, regardless of whether anything has
    # actually been compiled yet in this process.
    result = collect_dynamo_graph_break_diagnostics()
    assert result is None or isinstance(result, dict)


# Required test 6: summary metadata records compiled/compile_mode/compile_setup_time_s/
# first_compiled_call_ms.


def test_build_inference_metadata_with_compile_fields():
    metadata = build_inference_metadata(
        "fp16", compile_requested=True, compiled=True, compile_mode="reduce-overhead",
        compile_target="VLAFlowMatching.denoise_step", compile_setup_time_s=0.001,
        first_compiled_call_ms=850.0, compile_succeeded=True, graph_break_diagnostics=None,
    )
    assert metadata["precision"] == "fp16"
    assert metadata["compiled"] is True
    assert metadata["compile_mode"] == "reduce-overhead"
    assert metadata["compile_target"] == "VLAFlowMatching.denoise_step"
    assert metadata["compile_setup_time_s"] == pytest.approx(0.001)
    assert metadata["first_compiled_call_ms"] == pytest.approx(850.0)
    assert metadata["compile_succeeded"] is True


def test_build_inference_metadata_without_compile_kwargs_is_unchanged():
    # The pre-existing call shape (no compile kwargs at all) must still return exactly
    # {"precision": ...} -- zero new keys -- so this change is additive, not a format break.
    assert build_inference_metadata("fp16") == {"precision": "fp16"}
    assert build_inference_metadata("fp32") == {"precision": "fp32"}


def test_build_inference_metadata_compile_requested_false_still_reports_compiled_false():
    metadata = build_inference_metadata("fp32", compile_requested=False)
    assert metadata["compiled"] is False
    assert metadata["compile_mode"] is None
