"""Unit tests for src/vla/action_executor.py -- the receding-horizon action
plan/executor logic and the async single-slot inference worker. None of
these require CUDA, ROS2, or a real checkpoint: the pure decision functions
are tested with hand-built ActionPlans and fake clocks, and InferenceWorker
is tested via its synchronous process_one() plus a small set of real-thread
start()/stop() tests (same two-tier split as HardwareMonitor/TegrastatsMonitor
in src/vla/benchmark.py).
"""
from __future__ import annotations

import threading
import time

import pytest

from vla.action_executor import (
    DEFAULT_MAX_PLAN_AGE_S,
    MAX_RECEDING_HORIZON_ACTIONS,
    MIN_RECEDING_HORIZON_ACTIONS,
    REASON_BUFFER_EMPTY,
    REASON_NO_PLAN,
    REASON_PLAN_STALE,
    ActionPlan,
    EmaState,
    ExecutorState,
    InferenceWorker,
    apply_action_pipeline,
    apply_deadband,
    apply_ema,
    apply_gain,
    build_action_plan,
    get_next_action,
    reset_ema_state,
    reset_executor_state,
    validate_receding_horizon_actions,
)


def _plan(actions, *, obs_ts=100.0, created_ts=100.05, instr_gen=1, chunk_gen=1) -> ActionPlan:
    return build_action_plan(
        actions, observation_timestamp=obs_ts, created_timestamp=created_ts,
        instruction_generation=instr_gen, chunk_generation=chunk_gen, horizon=len(actions),
    )


# =============================================================================
# Required test 2/3: receding horizon returns a0, a1, a2 in order, never
# beyond the configured horizon.
# =============================================================================


def test_receding_horizon_returns_actions_in_order_at_successive_steps():
    plan = _plan([(0.1, 0.0), (0.2, 0.1), (0.3, 0.2), (0.4, 0.3)])  # horizon trims to len(actions) passed in
    state = ExecutorState()
    results = []
    for _ in range(3):
        result, state = get_next_action(state, new_plan=(plan if not results else None), now=100.05,
                                         instruction_generation=1, max_plan_age_s=0.5)
        results.append((result.v, result.omega))
    assert results == [(0.1, 0.0), (0.2, 0.1), (0.3, 0.2)]


def test_build_action_plan_trims_to_configured_horizon():
    plan = build_action_plan(
        [(float(i), float(i)) for i in range(10)], observation_timestamp=100.0, created_timestamp=100.05,
        instruction_generation=1, chunk_generation=1, horizon=3,
    )
    assert plan.actions == ((0.0, 0.0), (1.0, 1.0), (2.0, 2.0))


def test_never_executes_beyond_configured_horizon_even_with_a_longer_raw_chunk():
    full_chunk = [(float(i), -float(i)) for i in range(10)]
    plan = build_action_plan(
        full_chunk, observation_timestamp=100.0, created_timestamp=100.05,
        instruction_generation=1, chunk_generation=1, horizon=3,
    )
    state = ExecutorState()
    seen = []
    new_plan = plan
    for _ in range(5):
        result, state = get_next_action(state, new_plan=new_plan, now=100.05, instruction_generation=1, max_plan_age_s=0.5)
        new_plan = None
        seen.append(result)
    assert len([r for r in seen if r.reason is None]) == 3
    assert all(r.reason == REASON_BUFFER_EMPTY for r in seen[3:])


# =============================================================================
# Required test 4: a new chunk replaces remaining actions from the old chunk.
# =============================================================================


def test_new_chunk_immediately_replaces_remaining_old_actions():
    old_plan = _plan([(0.1, 0.0), (0.2, 0.0), (0.3, 0.0)], chunk_gen=1)
    state = ExecutorState()
    result, state = get_next_action(state, new_plan=old_plan, now=100.05, instruction_generation=1, max_plan_age_s=0.5)
    assert result.v == pytest.approx(0.1)
    assert state.action_index == 1

    new_plan = _plan([(9.0, 9.0), (9.1, 9.1)], obs_ts=100.1, created_ts=100.15, chunk_gen=2)
    result2, state = get_next_action(state, new_plan=new_plan, now=100.15, instruction_generation=1, max_plan_age_s=0.5)
    # Part 4: does NOT finish the old 3-action prefix (a1=0.2) -- jumps straight to the new chunk's a0.
    assert result2.v == pytest.approx(9.0)
    assert result2.chunk_generation == 2
    assert state.action_index == 1


# =============================================================================
# Required test 5/6: buffer underrun / stale plan both produce zero.
# =============================================================================


def test_buffer_underrun_produces_zero():
    plan = _plan([(5.0, 5.0)])
    state = ExecutorState(plan=plan, action_index=1)  # already consumed the only action
    result, _ = get_next_action(state, new_plan=None, now=100.05, instruction_generation=1, max_plan_age_s=0.5)
    assert result.reason == REASON_BUFFER_EMPTY
    assert (result.v, result.omega) == (0.0, 0.0)
    assert result.buffer_empty is True


def test_stale_plan_produces_zero():
    plan = _plan([(5.0, 5.0), (5.0, 5.0)], obs_ts=100.0)
    state = ExecutorState(plan=plan, action_index=0)
    result, _ = get_next_action(state, new_plan=None, now=100.6, instruction_generation=1, max_plan_age_s=0.5)
    assert result.reason == REASON_PLAN_STALE
    assert (result.v, result.omega) == (0.0, 0.0)
    assert result.plan_age_s == pytest.approx(0.6)


def test_no_plan_at_all_produces_zero():
    result, _ = get_next_action(ExecutorState(), new_plan=None, now=100.0, instruction_generation=1, max_plan_age_s=0.5)
    assert result.reason == REASON_NO_PLAN
    assert (result.v, result.omega) == (0.0, 0.0)


# =============================================================================
# Required test 7: action plan preserves observation timestamp.
# =============================================================================


def test_action_plan_preserves_observation_timestamp():
    plan = _plan([(0.1, 0.1)], obs_ts=123.456)
    result, _ = get_next_action(ExecutorState(), new_plan=plan, now=123.5, instruction_generation=1, max_plan_age_s=0.5)
    assert result.chunk_observation_timestamp == pytest.approx(123.456)
    assert result.plan_age_s == pytest.approx(123.5 - 123.456)


# =============================================================================
# Required test 8: instruction change invalidates old chunk.
# =============================================================================


def test_instruction_change_invalidates_old_chunk():
    old_plan = _plan([(0.1, 0.1), (0.2, 0.2)], instr_gen=1)
    state = ExecutorState(plan=old_plan, action_index=0)
    # instruction generation bumped to 2 -- old_plan belongs to generation 1 and must be discarded,
    # even though it is structurally still "the current plan" in `state`.
    result, state = get_next_action(state, new_plan=None, now=100.05, instruction_generation=2, max_plan_age_s=0.5)
    assert result.reason == REASON_NO_PLAN
    assert (result.v, result.omega) == (0.0, 0.0)


def test_stale_instruction_generation_plan_is_never_adopted_even_if_only_one_available():
    stale_plan = _plan([(9.0, 9.0)], instr_gen=1)
    result, state = get_next_action(ExecutorState(), new_plan=stale_plan, now=100.05, instruction_generation=2, max_plan_age_s=0.5)
    assert result.reason == REASON_NO_PLAN
    assert state.plan is None


# =============================================================================
# Required test 9/10: deadman release clears execution state; re-enabling
# deadman requires a fresh chunk (tested at the reset_executor_state level --
# the live runner calls this on deadman release, see run_rover_vla.py).
# =============================================================================


def test_reset_executor_state_clears_plan_and_index():
    state = ExecutorState(plan=_plan([(1.0, 1.0)]), action_index=1)
    reset = reset_executor_state()
    assert reset.plan is None
    assert reset.action_index == 0


def test_after_reset_a_stale_leftover_plan_is_not_reused_without_a_fresh_one():
    # Simulates "deadman released then re-engaged" -- after reset_executor_state(), the
    # very next get_next_action() call with no new_plan yet available must report no_plan,
    # never silently resume the old plan.
    state = reset_executor_state()
    result, _ = get_next_action(state, new_plan=None, now=100.05, instruction_generation=1, max_plan_age_s=0.5)
    assert result.reason == REASON_NO_PLAN


# =============================================================================
# Required test 11: compile warmup chunk is never executable -- modeled here
# as "a plan from instruction_generation -1 (the sentinel used before arming)
# is never adopted" -- the live runner integration test covers the real
# end-to-end wiring; this confirms the underlying generation-check primitive.
# =============================================================================


def test_plan_from_a_different_generation_than_current_is_never_executable():
    warmup_plan = _plan([(7.0, 7.0)], instr_gen=-1)
    result, state = get_next_action(ExecutorState(), new_plan=warmup_plan, now=100.05, instruction_generation=0, max_plan_age_s=0.5)
    assert result.reason == REASON_NO_PLAN
    assert state.plan is None


def test_validate_receding_horizon_actions_accepts_range():
    for value in range(MIN_RECEDING_HORIZON_ACTIONS, MAX_RECEDING_HORIZON_ACTIONS + 1):
        validate_receding_horizon_actions(value)  # must not raise


def test_validate_receding_horizon_actions_rejects_out_of_range():
    with pytest.raises(ValueError, match="receding-horizon-actions"):
        validate_receding_horizon_actions(0)
    with pytest.raises(ValueError, match="receding-horizon-actions"):
        validate_receding_horizon_actions(MAX_RECEDING_HORIZON_ACTIONS + 1)


# =============================================================================
# Required tests 13/14/15: EMA.
# =============================================================================


def test_ema_alpha_one_gives_exact_original_command():
    # Required test 13.
    state = EmaState()
    for v, omega in [(0.3, -0.2), (0.31, -0.19), (0.0, 0.5)]:
        filtered_v, filtered_omega, state = apply_ema(v, omega, state, alpha=1.0)
        assert filtered_v == v
        assert filtered_omega == omega


def test_ema_alpha_half_performs_correct_calculation():
    # Required test 14.
    state = EmaState()
    v1, o1, state = apply_ema(1.0, 1.0, state, alpha=0.5)
    assert (v1, o1) == pytest.approx((1.0, 1.0))  # no previous value yet -> passthrough on the first call
    v2, o2, state = apply_ema(0.0, 0.0, state, alpha=0.5)
    assert (v2, o2) == pytest.approx((0.5, 0.5))  # 0.5*0 + 0.5*1.0
    v3, o3, state = apply_ema(2.0, -2.0, state, alpha=0.5)
    assert (v3, o3) == pytest.approx((1.25, -0.75))  # 0.5*2.0 + 0.5*0.5 ; 0.5*-2.0 + 0.5*0.5


def test_ema_resets_after_reset_ema_state():
    # Required test 15.
    state = EmaState()
    _, _, state = apply_ema(1.0, 1.0, state, alpha=0.5)
    state = reset_ema_state()
    filtered_v, filtered_omega, _ = apply_ema(0.0, 0.0, state, alpha=0.5)
    assert (filtered_v, filtered_omega) == (0.0, 0.0)  # no stale previous value leaked in


# =============================================================================
# Required tests 16/17/18: deadband.
# =============================================================================


def test_linear_deadband_works_independently():
    # Required test 16.
    v, omega = apply_deadband(0.005, 0.3, linear_deadband=0.01, angular_deadband=0.0)
    assert v == 0.0
    assert omega == 0.3


def test_angular_deadband_works_independently():
    # Required test 17.
    v, omega = apply_deadband(0.3, 0.005, linear_deadband=0.0, angular_deadband=0.01)
    assert v == 0.3
    assert omega == 0.0


def test_deadband_never_creates_minimum_nonzero_velocity():
    # Required test 18.
    v, omega = apply_deadband(0.5, 0.5, linear_deadband=0.01, angular_deadband=0.01)
    assert (v, omega) == (0.5, 0.5)  # above threshold -> passed through UNCHANGED, never bumped up
    v2, omega2 = apply_deadband(0.0, 0.0, linear_deadband=0.0, angular_deadband=0.0)
    assert (v2, omega2) == (0.0, 0.0)  # zero deadband never forces a nonzero floor either


# =============================================================================
# Required tests 19/20: gain applied before SafetyWrapper; SafetyWrapper
# clamps gained commands (the clamp itself lives in vla.deployment, tested
# there -- this confirms gain is applied and NOT itself clamped).
# =============================================================================


def test_gain_scales_without_clamping():
    # Required test 19/20 (gain side -- clamping is vla.deployment's job, confirmed in
    # test_deployment.py and in the integration tests in test_run_rover_vla.py).
    v, omega = apply_gain(0.5, 0.5, linear_gain=2.0, angular_gain=3.0)
    assert (v, omega) == (1.0, 1.5)  # deliberately unclamped here -- max-velocity enforcement is downstream


def test_apply_action_pipeline_order_is_gain_then_deadband_then_ema():
    processed = apply_action_pipeline(
        0.01, 0.01, linear_gain=2.0, angular_gain=2.0, linear_deadband=0.015, angular_deadband=0.015,
        ema_alpha=1.0, ema_state=EmaState(),
    )
    # gain: 0.01*2=0.02 (survives); deadband threshold 0.015 < 0.02 -> survives deadband too.
    assert processed.gained_v == pytest.approx(0.02)
    assert processed.deadband_v == pytest.approx(0.02)
    assert processed.filtered_v == pytest.approx(0.02)  # alpha=1.0 passthrough


def test_apply_action_pipeline_defaults_are_a_true_noop():
    processed = apply_action_pipeline(0.37, -0.21, ema_state=EmaState())
    assert processed.gained_v == 0.37 and processed.gained_omega == -0.21
    assert processed.deadband_v == 0.37 and processed.deadband_omega == -0.21
    assert processed.filtered_v == 0.37 and processed.filtered_omega == -0.21


# =============================================================================
# InferenceWorker (Part 3) -- synchronous process_one() tests (deterministic,
# no real threading), then a small set of real-thread start()/stop() tests.
# =============================================================================


def test_worker_processes_latest_observation_only_when_several_submitted_before_processing():
    calls = []
    worker = InferenceWorker(lambda obs: calls.append(obs) or None)
    worker.submit_observation("a")
    worker.submit_observation("b")
    worker.submit_observation("c")  # Part 3: never queues -- only the latest survives
    processed = worker.process_one()
    assert processed is True
    assert calls == ["c"]
    assert worker.process_one() is False  # nothing left pending


def test_worker_process_one_returns_false_when_nothing_pending():
    worker = InferenceWorker(lambda obs: None)
    assert worker.process_one() is False


def test_worker_take_latest_plan_is_consumed_exactly_once():
    plan = _plan([(1.0, 1.0)])
    worker = InferenceWorker(lambda obs: plan)
    worker.submit_observation("x")
    worker.process_one()
    assert worker.take_latest_plan() is plan
    assert worker.take_latest_plan() is None


def test_worker_a_raising_infer_fn_never_crashes_and_leaves_no_plan():
    def _boom(obs):
        raise RuntimeError("inference failed")

    worker = InferenceWorker(_boom)
    worker.submit_observation("x")
    processed = worker.process_one()
    assert processed is True
    assert worker.take_latest_plan() is None
    assert worker.is_busy() is False


def test_worker_newer_completed_plan_replaces_an_unconsumed_older_one():
    plans = [_plan([(1.0, 1.0)], chunk_gen=1), _plan([(2.0, 2.0)], chunk_gen=2)]
    calls = iter(plans)
    worker = InferenceWorker(lambda obs: next(calls))
    worker.submit_observation("x")
    worker.process_one()  # produces plans[0], never consumed via take_latest_plan()
    worker.submit_observation("y")
    worker.process_one()  # produces plans[1], REPLACING the unconsumed plans[0]
    taken = worker.take_latest_plan()
    assert taken.chunk_generation == 2


def test_worker_real_thread_start_stop_processes_a_real_observation():
    # No unbounded queue, real background thread: submit while the worker is idle, let the
    # real thread pick it up, confirm it produced a plan, then confirm clean shutdown.
    plan = _plan([(0.5, 0.5)])
    worker = InferenceWorker(lambda obs: plan)
    worker.start()
    try:
        worker.submit_observation("real")
        deadline = time.monotonic() + 2.0
        taken = None
        while time.monotonic() < deadline and taken is None:
            taken = worker.take_latest_plan()
            if taken is None:
                time.sleep(0.01)
        assert taken is plan
    finally:
        worker.stop()
    assert not worker._thread.is_alive()


def test_worker_at_most_one_inference_running_at_a_time_on_the_real_thread():
    # A slow infer_fn gated by a controllable event: while it is running, a second
    # submission must not trigger a second concurrent call -- confirmed via a counter of
    # concurrently-active calls that must never exceed 1.
    active = []
    max_concurrent = []
    release = threading.Event()

    def _slow_infer(obs):
        active.append(1)
        max_concurrent.append(len(active))
        release.wait(timeout=2.0)
        active.pop()
        return _plan([(1.0, 1.0)])

    worker = InferenceWorker(_slow_infer)
    worker.start()
    try:
        worker.submit_observation("first")
        time.sleep(0.05)  # let the real thread pick up "first" and block inside _slow_infer
        worker.submit_observation("second")  # overwrites the (nonexistent) pending slot; worker is busy
        time.sleep(0.05)
        release.set()
        deadline = time.monotonic() + 2.0
        while worker.is_busy() and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        release.set()
        worker.stop()
    assert max(max_concurrent) == 1
