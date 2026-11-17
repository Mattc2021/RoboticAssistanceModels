"""Receding-horizon action execution for the live SmolVLA rover runner
(scripts/run_rover_vla.py).

Context: the checkpoint predicts a `chunk_size`-long action chunk per
inference call but the live runner previously executed ONLY action 0
(`first_action` mode) before re-observing and re-inferring from scratch --
on Jetson that means ~320-400ms of inference to execute ~100ms of motion,
discarding the other 9 predicted actions every single call. This module adds
an OPTIONAL `receding_horizon` mode that consumes a short prefix (default 3)
of each predicted chunk at the control rate while a fresh prediction runs
concurrently, and replaces the remaining buffered actions the instant a newer
chunk is available -- never executing the whole chunk open-loop, never
looping/restarting a chunk, never inventing a command.

SmolVLA remains the SOLE source of motion commands. Nothing in this module
computes steering from bounding boxes, a planner, or hardcoded logic --
it only sequences and lightly post-processes (gain/deadband/EMA) the
policy's own predicted [v, omega] pairs. Any future GroundingDINO
integration is for target-visibility/goal verification only and must never
feed through to `ActionPlan.actions`.

Two layers, deliberately split for testability:
  - Pure, synchronous decision logic (ActionPlan, ExecutorState,
    get_next_action, gain/deadband/EMA) -- no threads, no ROS2, no GPU.
    This is what the 27-test Part 19 suite in test_action_executor.py
    exercises directly, with fake clocks and hand-built plans.
  - InferenceWorker -- a small, generic background-thread wrapper enforcing
    "at most one inference in flight, never an unbounded queue, newest
    observation wins" (Part 3). It NEVER publishes anything; only the
    control loop (scripts/run_rover_vla.py) may call
    safety.publish_model_output()/publish_emergency_stop().
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

ACTION_EXECUTION_MODE_FIRST_ACTION = "first_action"
ACTION_EXECUTION_MODE_RECEDING_HORIZON = "receding_horizon"
SUPPORTED_ACTION_EXECUTION_MODES = (ACTION_EXECUTION_MODE_FIRST_ACTION, ACTION_EXECUTION_MODE_RECEDING_HORIZON)

DEFAULT_RECEDING_HORIZON_ACTIONS = 3
MIN_RECEDING_HORIZON_ACTIONS = 1
MAX_RECEDING_HORIZON_ACTIONS = 5
DEFAULT_MAX_PLAN_AGE_S = 0.5
DEFAULT_ACTION_EMA_ALPHA = 1.0
DEFAULT_LINEAR_COMMAND_DEADBAND = 0.0
DEFAULT_ANGULAR_COMMAND_DEADBAND = 0.0
DEFAULT_LINEAR_ACTION_GAIN = 1.0
DEFAULT_ANGULAR_ACTION_GAIN = 1.0

# Diagnostic-only reasons the executor itself can report (never a
# vla.deployment.SafeTwist reason -- those two vocabularies are deliberately
# kept separate; see get_next_action's docstring).
REASON_NO_PLAN = "no_plan"
REASON_PLAN_STALE = "plan_stale"
REASON_BUFFER_EMPTY = "buffer_empty"


def validate_receding_horizon_actions(value: int) -> None:
    if not (MIN_RECEDING_HORIZON_ACTIONS <= value <= MAX_RECEDING_HORIZON_ACTIONS):
        raise ValueError(
            f"--receding-horizon-actions must be between {MIN_RECEDING_HORIZON_ACTIONS} and "
            f"{MAX_RECEDING_HORIZON_ACTIONS}, got {value}"
        )


# =============================================================================
# Pure action-plan / receding-horizon decision logic (Part 2/4/5/6/13/14/15)
# =============================================================================


@dataclass(frozen=True)
class ActionPlan:
    """One accepted, already-trimmed-to-horizon action chunk, plus everything
    needed to judge whether a given action within it is still safe to use."""
    actions: tuple[tuple[float, float], ...]  # index 0 = next action to execute
    observation_timestamp: float  # the camera/state observation this chunk was predicted from
    created_timestamp: float  # now_fn() when inference COMPLETED (never when it started)
    instruction_generation: int
    chunk_generation: int


def build_action_plan(
    raw_actions: Sequence[tuple[float, float]], *, observation_timestamp: float, created_timestamp: float,
    instruction_generation: int, chunk_generation: int, horizon: int,
) -> ActionPlan:
    """Trims to the first `horizon` actions of the predicted chunk -- NEVER
    executes anything beyond the configured receding horizon (Part 2/20),
    regardless of how long the underlying chunk actually is."""
    trimmed = tuple((float(v), float(omega)) for v, omega in list(raw_actions)[:horizon])
    return ActionPlan(
        actions=trimmed, observation_timestamp=observation_timestamp, created_timestamp=created_timestamp,
        instruction_generation=instruction_generation, chunk_generation=chunk_generation,
    )


@dataclass(frozen=True)
class ExecutorState:
    """Caller-held, functionally-threaded state (same convention as
    run_control_step's last_frame/last_state/warmup_good_count) -- never
    hidden inside this module."""
    plan: Optional[ActionPlan] = None
    action_index: int = 0


def reset_executor_state() -> ExecutorState:
    """Discards any current plan/action-index. Used on deadman release,
    instruction change, and re-arm (Part 13/14/15) -- motion must never
    resume mid-chunk after any of these."""
    return ExecutorState()


@dataclass(frozen=True)
class NextActionResult:
    v: float
    omega: float
    reason: Optional[str]  # None == a real, usable action; else one of the REASON_* constants above
    plan_age_s: Optional[float]
    action_index: int
    buffer_remaining: int
    buffer_empty: bool
    chunk_generation: Optional[int]
    chunk_observation_timestamp: Optional[float]
    chunk_created_timestamp: Optional[float]


def get_next_action(
    state: ExecutorState, *, new_plan: Optional[ActionPlan], now: float,
    instruction_generation: int, max_plan_age_s: float,
) -> tuple[NextActionResult, ExecutorState]:
    """One receding-horizon decision step. Pure -- no I/O, no clock reads.

    Newest plan always wins (Part 2/4): if `new_plan` is provided and belongs
    to the CURRENT instruction generation, it replaces `state.plan` and resets
    `action_index` to 0, discarding whatever remained of the previous plan --
    never finishes draining an old plan just because a fresher one exists.
    A plan tagged with a stale instruction generation is silently discarded
    (Part 13), even if it is the only plan available.

    Plan age (Part 5) is measured against `plan.observation_timestamp` --
    the camera/state sample the chunk was predicted FROM -- never against
    when the command happens to be published. This is deliberately a
    SEPARATE check from vla.deployment.compute_safe_twist's own camera/state
    watchdog (Part 16): that watchdog still runs, unmodified, on whatever
    scalar this function returns; this function's job is only to stop
    consuming an old chunk's later actions once they are too old to trust
    (REASON_PLAN_STALE), even if the raw camera/state samples underneath are
    still individually "fresh" by the watchdog's own clock.

    Buffer underrun (Part 6): once `action_index` reaches the plan's own
    horizon with no newer plan yet available, returns REASON_BUFFER_EMPTY --
    never loops back to index 0, never executes past the configured horizon,
    never fabricates a command.
    """
    plan = state.plan
    if new_plan is not None and new_plan.instruction_generation == instruction_generation:
        plan = new_plan
        state = ExecutorState(plan=plan, action_index=0)

    if plan is None or plan.instruction_generation != instruction_generation:
        return NextActionResult(
            v=0.0, omega=0.0, reason=REASON_NO_PLAN, plan_age_s=None,
            action_index=state.action_index, buffer_remaining=0, buffer_empty=True,
            chunk_generation=None, chunk_observation_timestamp=None, chunk_created_timestamp=None,
        ), state

    plan_age_s = now - plan.observation_timestamp
    horizon = len(plan.actions)

    if plan_age_s > max_plan_age_s:
        return NextActionResult(
            v=0.0, omega=0.0, reason=REASON_PLAN_STALE, plan_age_s=plan_age_s,
            action_index=state.action_index, buffer_remaining=max(0, horizon - state.action_index),
            buffer_empty=(state.action_index >= horizon),
            chunk_generation=plan.chunk_generation, chunk_observation_timestamp=plan.observation_timestamp,
            chunk_created_timestamp=plan.created_timestamp,
        ), state

    if state.action_index >= horizon:
        return NextActionResult(
            v=0.0, omega=0.0, reason=REASON_BUFFER_EMPTY, plan_age_s=plan_age_s,
            action_index=state.action_index, buffer_remaining=0, buffer_empty=True,
            chunk_generation=plan.chunk_generation, chunk_observation_timestamp=plan.observation_timestamp,
            chunk_created_timestamp=plan.created_timestamp,
        ), state

    v, omega = plan.actions[state.action_index]
    next_state = ExecutorState(plan=plan, action_index=state.action_index + 1)
    return NextActionResult(
        v=v, omega=omega, reason=None, plan_age_s=plan_age_s,
        action_index=state.action_index, buffer_remaining=horizon - state.action_index - 1,
        buffer_empty=(horizon - state.action_index - 1 <= 0),
        chunk_generation=plan.chunk_generation, chunk_observation_timestamp=plan.observation_timestamp,
        chunk_created_timestamp=plan.created_timestamp,
    ), next_state


# =============================================================================
# Gain / deadband / EMA (Part 7/8/9/10) -- stateless except EmaState, which is
# threaded by the caller exactly like ExecutorState above.
# =============================================================================


def apply_gain(v: float, omega: float, *, linear_gain: float = 1.0, angular_gain: float = 1.0) -> tuple[float, float]:
    return v * linear_gain, omega * angular_gain


def apply_deadband(
    v: float, omega: float, *, linear_deadband: float = 0.0, angular_deadband: float = 0.0,
) -> tuple[float, float]:
    """A deadband only -- never replaces a small command with a minimum
    nonzero velocity (Part 8)."""
    if abs(v) < linear_deadband:
        v = 0.0
    if abs(omega) < angular_deadband:
        omega = 0.0
    return v, omega


@dataclass(frozen=True)
class EmaState:
    previous_v: Optional[float] = None
    previous_omega: Optional[float] = None


def reset_ema_state() -> EmaState:
    """Used on deadman release, emergency stop, stale command, instruction
    change, and re-arm/reset (Part 7) -- old motion must never leak into a
    new safe state via the smoothing history."""
    return EmaState()


def apply_ema(v: float, omega: float, state: EmaState, alpha: float) -> tuple[float, float, EmaState]:
    """alpha=1.0 (the default) is an EXACT passthrough regardless of
    `state` -- `1.0*v + 0.0*previous == v` bit-for-bit in IEEE754, which is
    what makes alpha=1.0 safe to apply unconditionally in first_action mode
    without changing that mode's existing behavior at all."""
    if state.previous_v is None or state.previous_omega is None:
        filtered_v, filtered_omega = v, omega
    else:
        filtered_v = alpha * v + (1.0 - alpha) * state.previous_v
        filtered_omega = alpha * omega + (1.0 - alpha) * state.previous_omega
    return filtered_v, filtered_omega, EmaState(previous_v=filtered_v, previous_omega=filtered_omega)


@dataclass(frozen=True)
class ProcessedAction:
    gained_v: float
    gained_omega: float
    deadband_v: float
    deadband_omega: float
    filtered_v: float
    filtered_omega: float
    ema_state: EmaState


def apply_action_pipeline(
    v: float, omega: float, *, linear_gain: float = 1.0, angular_gain: float = 1.0,
    linear_deadband: float = 0.0, angular_deadband: float = 0.0,
    ema_alpha: float = 1.0, ema_state: EmaState = EmaState(),
) -> ProcessedAction:
    """Part 10's exact, documented processing order -- defined ONCE here and
    reused by both action-execution modes:

        raw VLA action -> gain -> deadband -> EMA -> (caller's) SafetyWrapper

    Gains are applied before the deadband/EMA and well before
    vla.deployment.compute_safe_twist's own velocity clamp, which remains the
    final authority (Part 9) -- this function never clamps to
    max-linear-velocity/max-angular-velocity itself."""
    gained_v, gained_omega = apply_gain(v, omega, linear_gain=linear_gain, angular_gain=angular_gain)
    deadband_v, deadband_omega = apply_deadband(
        gained_v, gained_omega, linear_deadband=linear_deadband, angular_deadband=angular_deadband,
    )
    filtered_v, filtered_omega, new_ema_state = apply_ema(deadband_v, deadband_omega, ema_state, ema_alpha)
    return ProcessedAction(
        gained_v=gained_v, gained_omega=gained_omega, deadband_v=deadband_v, deadband_omega=deadband_omega,
        filtered_v=filtered_v, filtered_omega=filtered_omega, ema_state=new_ema_state,
    )


# =============================================================================
# Async single-slot inference worker (Part 3)
# =============================================================================


class InferenceWorker:
    """Runs AT MOST ONE inference at a time, on a dedicated background
    thread. Never queues more than one pending observation: a newer
    submit_observation() call overwrites whatever observation hasn't been
    picked up yet (Part 3: "old pending observations should be discarded").
    A newly completed plan overwrites whatever the previous completed plan
    was (never accumulated). The worker NEVER publishes anything -- only the
    caller (the control loop), via take_latest_plan(), may hand a result to
    the safety wrapper.

    `process_one()` is split out from the real thread loop specifically so
    tests can drive the worker deterministically (submit, process_one,
    assert) without depending on real thread scheduling/timing; `start()`/
    `stop()` exercise the real background thread for true end-to-end
    coverage, same two-tier testing split already used by
    src/vla/benchmark.py's HardwareMonitor/TegrastatsMonitor."""

    def __init__(self, infer_fn: Callable[[Any], Optional[ActionPlan]], *, name: str = "vla-inference-worker"):
        self._infer_fn = infer_fn
        self._lock = threading.Lock()
        self._pending_observation: Optional[Any] = None
        self._has_pending = threading.Event()
        self._latest_plan: Optional[ActionPlan] = None
        self._busy = False
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def submit_observation(self, observation: Any) -> None:
        with self._lock:
            self._pending_observation = observation
        self._has_pending.set()

    def is_busy(self) -> bool:
        with self._lock:
            return self._busy

    def has_pending_observation(self) -> bool:
        with self._lock:
            return self._pending_observation is not None

    def take_latest_plan(self) -> Optional[ActionPlan]:
        """Returns (and consumes) the latest completed plan, or None if
        nothing new has completed since the last call. The control loop
        calls this every tick."""
        with self._lock:
            plan, self._latest_plan = self._latest_plan, None
            return plan

    def process_one(self) -> bool:
        """Synchronously processes exactly one pending observation, if any.
        Returns True iff an observation was processed (regardless of whether
        it produced a usable plan). A raising infer_fn never crashes the
        worker or leaves `_busy` stuck True -- it is simply treated as "no
        plan produced this time"."""
        with self._lock:
            observation = self._pending_observation
            self._pending_observation = None
            if observation is None:
                return False
            self._busy = True
        self._has_pending.clear()
        try:
            plan = self._infer_fn(observation)
        except Exception:  # noqa: BLE001 -- never crash the worker thread; just produce no plan.
            plan = None
        finally:
            with self._lock:
                self._busy = False
        if plan is not None:
            with self._lock:
                self._latest_plan = plan
        return True

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            if self._has_pending.wait(timeout=0.1):
                self.process_one()

    def stop(self) -> None:
        """Clean shutdown (Part 3): stops accepting new work and joins the
        thread. Never leaves the worker mid-publish -- it never publishes at
        all, so there is nothing to interrupt there; this only ensures the
        background thread has actually exited before returning."""
        self._stop_event.set()
        self._has_pending.set()  # wake the loop so it observes _stop_event promptly
        if self._thread.is_alive():
            self._thread.join(timeout=5)
