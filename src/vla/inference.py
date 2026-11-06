"""Reusable inference-precision abstraction shared by the Jetson benchmark
(scripts/benchmark_smolvla_jetson.py) and the live rover runner
(scripts/run_rover_vla.py) -- added to evaluate FP16 autocast as an optional
deployment/benchmark mode on top of the EXISTING trained SmolVLA rover
checkpoint. Nothing here retrains, changes model weights, changes the
action/state schema, or adds TensorRT/ONNX -- FP16 is applied purely via
`torch.autocast` around an inference call, never by mutating the policy's
own parameter dtype (`policy.half()`), so both precision modes run the
exact same checkpoint weights.

Also holds the FP32-vs-FP16 output-equivalence comparison helper (Part 4/5
of that task): given a pair of actions produced from the SAME checkpoint,
input, and fixed noise, it reports differences only -- there is no
pass/fail threshold here, and this module does not invent one.
"""
from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Optional, Sequence

SUPPORTED_PRECISIONS = ("fp32", "fp16")

# Convention shared with scripts/run_rover_vla.py's extract_action_scalars and
# src/vla/evaluation.py's pred[0]/pred[1] usage: action index 0 is linear velocity
# (m/s), index 1 is angular velocity (rad/s). Never hardcoded elsewhere in this module
# beyond this single pair of constants.
LINEAR_ACTION_INDEX = 0
ANGULAR_ACTION_INDEX = 1


@dataclass(frozen=True)
class InferenceConfig:
    precision: str = "fp32"

    def __post_init__(self) -> None:
        if self.precision not in SUPPORTED_PRECISIONS:
            raise ValueError(f"Unsupported precision {self.precision!r}; supported: {SUPPORTED_PRECISIONS}")


def inference_context(device, precision: str):
    """Context manager to wrap ONE inference call (select_action() or
    predict_action_chunk()) in -- never the whole model's parameter dtype.

    fp32: a true no-op (nullcontext) -- identical behavior/precision to
    every pre-existing call site.

    fp16: torch.autocast(device_type="cuda", dtype=torch.float16). Requires
    a CUDA device; fp16 autocast on CPU is neither meaningful nor supported
    here, so an explicit, clear error is raised rather than silently
    running fp32-on-CPU under an fp16 label.

    Never calls policy.half() or otherwise mutates model parameter dtype
    globally -- callers wrap only the forward computation itself.
    """
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(f"Unsupported precision {precision!r}; supported: {SUPPORTED_PRECISIONS}")
    if precision == "fp32":
        return nullcontext()

    import torch

    device_type = getattr(device, "type", device)
    if device_type != "cuda":
        raise ValueError(
            f"--precision fp16 requires a CUDA device, got device={device!r}. "
            "FP16 autocast is not supported/meaningful on CPU in this runner -- "
            "refusing to silently fall back to fp32 under an fp16 label."
        )
    return torch.autocast(device_type="cuda", dtype=torch.float16)


def build_inference_metadata(precision: str) -> dict:
    """The exact small dict benchmark summary.json files record under the
    "inference" key -- a trivial, pure, CUDA-free helper so the metadata
    shape itself is unit-testable without running a real benchmark."""
    return {"precision": precision}


# =============================================================================
# FP32-vs-FP16 output-equivalence comparison (Part 4/5)
# =============================================================================


@dataclass(frozen=True)
class PrecisionComparisonResult:
    fp32_action: tuple
    fp16_action: tuple
    per_dim_abs_diff: tuple
    mean_abs_diff: Optional[float]
    max_abs_diff: Optional[float]
    linear_abs_diff: Optional[float]
    angular_abs_diff: Optional[float]
    fp32_finite: bool
    fp16_finite: bool
    finite_agreement: bool
    linear_sign_agreement: Optional[bool]
    angular_sign_agreement: Optional[bool]
    stop_move_agreement: Optional[bool]


def compare_precision_actions(fp32_action: Sequence[float], fp16_action: Sequence[float]) -> PrecisionComparisonResult:
    """Compares one FP32 action against one FP16 action -- the caller is
    responsible for having produced both from the identical checkpoint,
    input sample, and fixed noise (see generate_fixed_noise); this function
    is agnostic to how the actions were produced and never fabricates a
    pass/fail verdict, only differences.

    Reuses the project's existing turn/stop deadband conventions
    (vla.evaluation._angular_class/_is_stop) for sign/stop-move agreement
    rather than inventing a second one.
    """
    from vla.evaluation import _angular_class, _is_stop

    fp32_action = tuple(float(v) for v in fp32_action)
    fp16_action = tuple(float(v) for v in fp16_action)
    if len(fp32_action) != len(fp16_action):
        raise ValueError(f"action length mismatch: fp32 has {len(fp32_action)}, fp16 has {len(fp16_action)}")

    fp32_finite = all(math.isfinite(v) for v in fp32_action)
    fp16_finite = all(math.isfinite(v) for v in fp16_action)

    if fp32_finite and fp16_finite:
        per_dim_abs_diff = tuple(abs(a - b) for a, b in zip(fp32_action, fp16_action))
        mean_abs_diff = sum(per_dim_abs_diff) / len(per_dim_abs_diff) if per_dim_abs_diff else None
        max_abs_diff = max(per_dim_abs_diff) if per_dim_abs_diff else None
    else:
        # Never fabricate a numeric diff against a non-finite value.
        per_dim_abs_diff = tuple(float("nan") for _ in fp32_action)
        mean_abs_diff = None
        max_abs_diff = None

    def _dim_diff(index: int) -> Optional[float]:
        if mean_abs_diff is None or index >= len(per_dim_abs_diff):
            return None
        return per_dim_abs_diff[index]

    linear_abs_diff = _dim_diff(LINEAR_ACTION_INDEX)
    angular_abs_diff = _dim_diff(ANGULAR_ACTION_INDEX)

    linear_sign_agreement: Optional[bool] = None
    angular_sign_agreement: Optional[bool] = None
    stop_move_agreement: Optional[bool] = None
    if fp32_finite and fp16_finite and len(fp32_action) > ANGULAR_ACTION_INDEX:
        fp32_v, fp32_omega = fp32_action[LINEAR_ACTION_INDEX], fp32_action[ANGULAR_ACTION_INDEX]
        fp16_v, fp16_omega = fp16_action[LINEAR_ACTION_INDEX], fp16_action[ANGULAR_ACTION_INDEX]
        linear_sign_agreement = (fp32_v > 0) == (fp16_v > 0)
        angular_sign_agreement = _angular_class(fp32_omega) == _angular_class(fp16_omega)
        stop_move_agreement = _is_stop(fp32_v, fp32_omega) == _is_stop(fp16_v, fp16_omega)

    return PrecisionComparisonResult(
        fp32_action=fp32_action, fp16_action=fp16_action, per_dim_abs_diff=per_dim_abs_diff,
        mean_abs_diff=mean_abs_diff, max_abs_diff=max_abs_diff,
        linear_abs_diff=linear_abs_diff, angular_abs_diff=angular_abs_diff,
        fp32_finite=fp32_finite, fp16_finite=fp16_finite, finite_agreement=(fp32_finite == fp16_finite),
        linear_sign_agreement=linear_sign_agreement, angular_sign_agreement=angular_sign_agreement,
        stop_move_agreement=stop_move_agreement,
    )


def aggregate_precision_comparisons(results: Sequence[PrecisionComparisonResult]) -> dict:
    """Aggregates repeated single-call comparisons (Part 4/5's benchmark
    --compare-to-fp32 mode runs more than one) into one summary dict.
    Every field is None (never a fabricated 0) when no comparison produced
    a usable value for it -- e.g. every call was non-finite."""
    if not results:
        return {"num_comparisons": 0}

    def _mean(values: list[float]) -> Optional[float]:
        return (sum(values) / len(values)) if values else None

    def _max(values: list[float]) -> Optional[float]:
        return max(values) if values else None

    def _rate(flags: list[Optional[bool]]) -> Optional[float]:
        present = [f for f in flags if f is not None]
        return (sum(present) / len(present)) if present else None

    mean_diffs = [r.mean_abs_diff for r in results if r.mean_abs_diff is not None]
    max_diffs = [r.max_abs_diff for r in results if r.max_abs_diff is not None]
    linear_diffs = [r.linear_abs_diff for r in results if r.linear_abs_diff is not None]
    angular_diffs = [r.angular_abs_diff for r in results if r.angular_abs_diff is not None]

    return {
        "num_comparisons": len(results),
        "mean_abs_action_diff": _mean(mean_diffs),
        "max_abs_action_diff": _max(max_diffs),
        "mean_abs_linear_diff": _mean(linear_diffs),
        "max_abs_linear_diff": _max(linear_diffs),
        "mean_abs_angular_diff": _mean(angular_diffs),
        "max_abs_angular_diff": _max(angular_diffs),
        "finite_output_agreement_rate": _rate([r.finite_agreement for r in results]),
        "linear_sign_agreement_rate": _rate([r.linear_sign_agreement for r in results]),
        "angular_sign_agreement_rate": _rate([r.angular_sign_agreement for r in results]),
        "stop_move_agreement_rate": _rate([r.stop_move_agreement for r in results]),
    }
