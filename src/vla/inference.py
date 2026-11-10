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
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Optional, Sequence

SUPPORTED_PRECISIONS = ("fp32", "fp16")

# torch.compile's own named modes (https://pytorch.org/docs/stable/generated/torch.compile.html).
# "reduce-overhead" is the conservative default this project asked for -- it uses CUDA graphs to
# cut Python/launch overhead without the (much slower to compile, autotuning) max-autotune modes.
SUPPORTED_COMPILE_MODES = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")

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


def build_inference_metadata(
    precision: str,
    *,
    compile_requested: Optional[bool] = None,
    compiled: bool = False,
    compile_mode: Optional[str] = None,
    compile_target: Optional[str] = None,
    compile_setup_time_s: Optional[float] = None,
    first_compiled_call_ms: Optional[float] = None,
    compile_succeeded: Optional[bool] = None,
    graph_break_diagnostics: Optional[dict] = None,
) -> dict:
    """The small dict benchmark summary.json files record under the
    "inference" key -- a trivial, pure, CUDA-free helper so the metadata
    shape itself is unit-testable without running a real benchmark.

    `compile_requested` is a sentinel, not a real flag: leaving it at its
    default (None, "not supplied at all") reproduces the exact original
    return value `{"precision": precision}` with zero extra keys -- this is
    what the pre-existing build_inference_metadata("fp16") unit test still
    asserts. Real callers (scripts/benchmark_smolvla_jetson.py) always pass
    compile_requested=True/False explicitly and get the extended shape
    below, which adds the torch.compile fields without ever changing the
    meaning of the original precision-only shape."""
    metadata = {"precision": precision}
    if compile_requested is None:
        return metadata
    metadata.update({
        "compiled": compiled,
        "compile_mode": compile_mode,
        "compile_target": compile_target,
        "compile_setup_time_s": compile_setup_time_s,
        "first_compiled_call_ms": first_compiled_call_ms,
        "compile_succeeded": compile_succeeded,
        "graph_break_diagnostics": graph_break_diagnostics,
    })
    return metadata


# =============================================================================
# torch.compile support (optional, additive -- precision handling above is
# completely untouched by anything in this section)
# =============================================================================
#
# Why the compile TARGET is VLAFlowMatching.denoise_step, not the whole
# policy:
#
# SmolVLAPolicy.predict_action_chunk() and .select_action() never call
# self.forward()/self.__call__() -- they call self.model.sample_actions(),
# which itself calls self.model.denoise_step() once per ODE integration step
# in a plain Python for-loop (see
# .venv/.../lerobot/policies/smolvla/modeling_smolvla.py). torch.compile only
# instruments forward()/__call__ when wrapping an nn.Module -- torch.compile(policy)
# would eagerly return an OptimizedModule whose extra attribute access
# (.predict_action_chunk, .select_action) is proxied straight through to the
# ORIGINAL, uncompiled module via __getattr__. That means wrapping the whole
# policy would compile code this inference path never executes, while still
# being able to claim "compiled: true" -- exactly the silently-mislabeled
# result this task says never to produce. denoise_step() is instead compiled
# directly: it is a small, self-contained method (builds its own attention
# masks, calls the real transformer forward via self.vlm_with_expert.forward(),
# projects to action-space) with no RTC branching/closures/queue logic of its
# own (those live in sample_actions(), which is left untouched), making it the
# smallest stable submodule that performs the real model forward used by
# every ODE step of predict_action_chunk()/select_action().
DENOISE_STEP_COMPILE_TARGET = (
    "VLAFlowMatching.denoise_step (lerobot.policies.smolvla.modeling_smolvla) -- the per-ODE-step "
    "transformer forward called by VLAFlowMatching.sample_actions()'s Python for-loop, which is what "
    "SmolVLAPolicy.predict_action_chunk()/select_action() actually run. Compiling the top-level "
    "SmolVLAPolicy/VLAFlowMatching module via torch.compile(policy, ...) was deliberately NOT used: "
    "predict_action_chunk()/select_action() never call forward()/__call__(), so compiling the whole "
    "policy object would not affect this inference path at all."
)


@dataclass
class CompileResult:
    policy: object
    compile_requested: bool
    compiled: bool
    mode: Optional[str] = None
    compile_target: Optional[str] = None
    compile_setup_time_s: Optional[float] = None


def compile_policy_for_inference(policy, *, enabled: bool, mode: str = "reduce-overhead") -> CompileResult:
    """enabled=False: returns the original policy object, completely
    unchanged (identity) -- Required test 1.

    enabled=True: wraps policy.model.denoise_step (see DENOISE_STEP_COMPILE_TARGET
    above) in torch.compile(..., mode=mode) and assigns the result back as an
    instance attribute on policy.model, shadowing the class method -- every
    internal `self.denoise_step(...)` call inside sample_actions() picks up
    the compiled version automatically, with zero changes to sample_actions()
    itself. Mutates `policy.model` in place and also returns the same object
    for convenience; never constructs a new policy and never calls
    policy.half() or touches any parameter's dtype.

    This function only WRAPS the target -- it never invokes it. torch.compile
    defers real graph compilation to the function's first actual call, so
    `compile_setup_time_s` here measures only the (fast) wrap itself; the
    caller is responsible for timing the first real call separately (see
    scripts/benchmark_smolvla_jetson.py's `time_single_call` usage) and for
    treating a failure there as a hard benchmark failure, never a silent
    eager fallback mislabeled "compiled"."""
    if not enabled:
        return CompileResult(policy=policy, compile_requested=False, compiled=False)

    if mode not in SUPPORTED_COMPILE_MODES:
        raise ValueError(f"Unsupported compile mode {mode!r}; supported: {SUPPORTED_COMPILE_MODES}")

    import torch

    t0 = time.perf_counter()
    compiled_denoise_step = torch.compile(policy.model.denoise_step, mode=mode)
    policy.model.denoise_step = compiled_denoise_step
    compile_setup_time_s = time.perf_counter() - t0

    return CompileResult(
        policy=policy, compile_requested=True, compiled=True, mode=mode,
        compile_target=DENOISE_STEP_COMPILE_TARGET, compile_setup_time_s=compile_setup_time_s,
    )


def collect_dynamo_graph_break_diagnostics() -> Optional[dict]:
    """Best-effort torch._dynamo graph-break counters, meant to be read AFTER
    at least one compiled call has actually run. Never required for a normal
    run (Part 8: "do not make verbose Dynamo diagnostics mandatory for every
    run") and never raises -- any failure to introspect Dynamo's internals
    (different torch version, counters empty/absent, etc.) returns None
    rather than failing the benchmark. A non-empty result means at least one
    graph break was recorded; an empty/None result does NOT by itself prove
    zero graph breaks occurred -- this is a diagnostic, not a certification."""
    try:
        import torch._dynamo as dynamo

        counters = getattr(dynamo.utils, "counters", None)
        if not counters:
            return None
        return {str(k): dict(v) for k, v in counters.items()}
    except Exception:
        return None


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


def _compute_action_diff(action_a: Sequence[float], action_b: Sequence[float]) -> dict:
    """Core diff/agreement math shared by compare_precision_actions
    (FP32 vs FP16, Part 4/5) and compare_action_pair (any other labeled
    pair -- e.g. FP16-eager vs FP16-compiled, Part 5/6) -- added so the
    comparison logic is not hardcoded to any one pair of run labels.
    Returns a plain dict of generic fields; callers below repackage it into
    whichever dataclass matches their own field-naming convention.

    Reuses the project's existing turn/stop deadband conventions
    (vla.evaluation._angular_class/_is_stop) for sign/stop-move agreement
    rather than inventing a second one.
    """
    from vla.evaluation import _angular_class, _is_stop

    action_a = tuple(float(v) for v in action_a)
    action_b = tuple(float(v) for v in action_b)
    if len(action_a) != len(action_b):
        raise ValueError(f"action length mismatch: a has {len(action_a)}, b has {len(action_b)}")

    a_finite = all(math.isfinite(v) for v in action_a)
    b_finite = all(math.isfinite(v) for v in action_b)

    if a_finite and b_finite:
        per_dim_abs_diff = tuple(abs(x - y) for x, y in zip(action_a, action_b))
        mean_abs_diff = sum(per_dim_abs_diff) / len(per_dim_abs_diff) if per_dim_abs_diff else None
        max_abs_diff = max(per_dim_abs_diff) if per_dim_abs_diff else None
    else:
        # Never fabricate a numeric diff against a non-finite value.
        per_dim_abs_diff = tuple(float("nan") for _ in action_a)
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
    if a_finite and b_finite and len(action_a) > ANGULAR_ACTION_INDEX:
        a_v, a_omega = action_a[LINEAR_ACTION_INDEX], action_a[ANGULAR_ACTION_INDEX]
        b_v, b_omega = action_b[LINEAR_ACTION_INDEX], action_b[ANGULAR_ACTION_INDEX]
        linear_sign_agreement = (a_v > 0) == (b_v > 0)
        angular_sign_agreement = _angular_class(a_omega) == _angular_class(b_omega)
        stop_move_agreement = _is_stop(a_v, a_omega) == _is_stop(b_v, b_omega)

    return {
        "action_a": action_a, "action_b": action_b, "per_dim_abs_diff": per_dim_abs_diff,
        "mean_abs_diff": mean_abs_diff, "max_abs_diff": max_abs_diff,
        "linear_abs_diff": linear_abs_diff, "angular_abs_diff": angular_abs_diff,
        "a_finite": a_finite, "b_finite": b_finite, "finite_agreement": (a_finite == b_finite),
        "linear_sign_agreement": linear_sign_agreement, "angular_sign_agreement": angular_sign_agreement,
        "stop_move_agreement": stop_move_agreement,
    }


def compare_precision_actions(fp32_action: Sequence[float], fp16_action: Sequence[float]) -> PrecisionComparisonResult:
    """Compares one FP32 action against one FP16 action -- the caller is
    responsible for having produced both from the identical checkpoint,
    input sample, and fixed noise (see generate_fixed_noise); this function
    is agnostic to how the actions were produced and never fabricates a
    pass/fail verdict, only differences. Delegates to _compute_action_diff;
    unchanged field names/behavior from before compare_action_pair existed."""
    d = _compute_action_diff(fp32_action, fp16_action)
    return PrecisionComparisonResult(
        fp32_action=d["action_a"], fp16_action=d["action_b"], per_dim_abs_diff=d["per_dim_abs_diff"],
        mean_abs_diff=d["mean_abs_diff"], max_abs_diff=d["max_abs_diff"],
        linear_abs_diff=d["linear_abs_diff"], angular_abs_diff=d["angular_abs_diff"],
        fp32_finite=d["a_finite"], fp16_finite=d["b_finite"], finite_agreement=d["finite_agreement"],
        linear_sign_agreement=d["linear_sign_agreement"], angular_sign_agreement=d["angular_sign_agreement"],
        stop_move_agreement=d["stop_move_agreement"],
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


# =============================================================================
# Generic two-run action comparison (Part 5/6) -- NOT hardcoded to FP32 vs
# FP16. Used by --compare-to-eager (FP16-eager vs FP16-compiled) but equally
# usable for any future pair of labeled inference runs.
# =============================================================================


@dataclass(frozen=True)
class ActionComparisonResult:
    action_a: tuple
    action_b: tuple
    per_dim_abs_diff: tuple
    mean_abs_diff: Optional[float]
    max_abs_diff: Optional[float]
    linear_abs_diff: Optional[float]
    angular_abs_diff: Optional[float]
    a_finite: bool
    b_finite: bool
    finite_agreement: bool
    linear_sign_agreement: Optional[bool]
    angular_sign_agreement: Optional[bool]
    stop_move_agreement: Optional[bool]


def compare_action_pair(action_a: Sequence[float], action_b: Sequence[float]) -> ActionComparisonResult:
    """Generic twin of compare_precision_actions -- same math
    (_compute_action_diff), generic a/b field names instead of fp32/fp16.
    The caller is responsible for having produced both actions from the
    identical checkpoint, input sample, and fixed noise."""
    d = _compute_action_diff(action_a, action_b)
    return ActionComparisonResult(**d)


def aggregate_action_comparisons(results: Sequence[ActionComparisonResult]) -> dict:
    """Generic twin of aggregate_precision_comparisons -- identical output
    dict shape/keys, operating on ActionComparisonResult instead of
    PrecisionComparisonResult."""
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
