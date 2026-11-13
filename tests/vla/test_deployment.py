import math

import pytest

from vla.deployment import (
    REASON_DEADMAN_RELEASED,
    REASON_EMERGENCY_STOP,
    REASON_INVALID_OUTPUT,
    REASON_OK,
    REASON_STALE_DATA,
    SafetyWrapperConfig,
    WatchdogInputs,
    compute_safe_twist,
    emergency_stop,
)

CONFIG = SafetyWrapperConfig(max_linear_velocity=0.5, max_angular_velocity=1.0, command_timeout_s=0.5)


def _fresh_watchdog(now: float, *, deadman: bool = True) -> WatchdogInputs:
    return WatchdogInputs(camera_timestamp=now, state_timestamp=now, model_output_timestamp=now, deadman_enabled=deadman)


def test_config_rejects_non_positive_bounds():
    with pytest.raises(ValueError):
        SafetyWrapperConfig(max_linear_velocity=0.0, max_angular_velocity=1.0, command_timeout_s=0.5)
    with pytest.raises(ValueError):
        SafetyWrapperConfig(max_linear_velocity=0.5, max_angular_velocity=-1.0, command_timeout_s=0.5)
    with pytest.raises(ValueError):
        SafetyWrapperConfig(max_linear_velocity=0.5, max_angular_velocity=1.0, command_timeout_s=0.0)


def test_ok_within_bounds_passes_through_unclamped():
    result = compute_safe_twist(0.2, 0.3, now=100.0, watchdog=_fresh_watchdog(100.0), config=CONFIG)
    assert result.reason == REASON_OK
    assert result.linear_velocity == 0.2
    assert result.angular_velocity == 0.3


def test_clamp_applies_configured_limits_not_hardcoded():
    result = compute_safe_twist(5.0, -5.0, now=100.0, watchdog=_fresh_watchdog(100.0), config=CONFIG)
    assert result.reason == REASON_OK
    assert result.linear_velocity == CONFIG.max_linear_velocity
    assert result.angular_velocity == -CONFIG.max_angular_velocity

    looser_config = SafetyWrapperConfig(max_linear_velocity=10.0, max_angular_velocity=10.0, command_timeout_s=0.5)
    result2 = compute_safe_twist(5.0, -5.0, now=100.0, watchdog=_fresh_watchdog(100.0), config=looser_config)
    assert result2.linear_velocity == 5.0
    assert result2.angular_velocity == -5.0


@pytest.mark.parametrize("v,omega", [(float("nan"), 0.0), (0.0, float("nan")), (float("inf"), 0.0), (0.0, float("-inf"))])
def test_invalid_output_forces_zero_twist(v, omega):
    result = compute_safe_twist(v, omega, now=100.0, watchdog=_fresh_watchdog(100.0), config=CONFIG)
    assert result.reason == REASON_INVALID_OUTPUT
    assert result.linear_velocity == 0.0
    assert result.angular_velocity == 0.0


def test_stale_camera_forces_zero_twist():
    watchdog = WatchdogInputs(camera_timestamp=0.0, state_timestamp=100.0, model_output_timestamp=100.0, deadman_enabled=True)
    result = compute_safe_twist(0.2, 0.2, now=100.0, watchdog=watchdog, config=CONFIG)
    assert result.reason == REASON_STALE_DATA
    assert (result.linear_velocity, result.angular_velocity) == (0.0, 0.0)


def test_stale_state_forces_zero_twist():
    watchdog = WatchdogInputs(camera_timestamp=100.0, state_timestamp=0.0, model_output_timestamp=100.0, deadman_enabled=True)
    result = compute_safe_twist(0.2, 0.2, now=100.0, watchdog=watchdog, config=CONFIG)
    assert result.reason == REASON_STALE_DATA


def test_missing_timestamp_counts_as_stale():
    watchdog = WatchdogInputs(camera_timestamp=None, state_timestamp=100.0, model_output_timestamp=100.0, deadman_enabled=True)
    result = compute_safe_twist(0.2, 0.2, now=100.0, watchdog=watchdog, config=CONFIG)
    assert result.reason == REASON_STALE_DATA


def test_data_within_timeout_is_not_stale():
    watchdog = WatchdogInputs(camera_timestamp=99.6, state_timestamp=99.6, model_output_timestamp=100.0, deadman_enabled=True)
    result = compute_safe_twist(0.2, 0.2, now=100.0, watchdog=watchdog, config=CONFIG)
    assert result.reason == REASON_OK


def test_deadman_released_forces_zero_twist_even_with_fresh_data_and_valid_output():
    watchdog = _fresh_watchdog(100.0, deadman=False)
    result = compute_safe_twist(0.3, 0.3, now=100.0, watchdog=watchdog, config=CONFIG)
    assert result.reason == REASON_DEADMAN_RELEASED
    assert (result.linear_velocity, result.angular_velocity) == (0.0, 0.0)


def test_invalid_output_takes_priority_over_deadman_and_staleness():
    # Even if deadman is released AND data is stale, invalid output is still reported as
    # invalid_output (not masked by a different reason) -- the checks are deterministic order.
    watchdog = WatchdogInputs(camera_timestamp=None, state_timestamp=None, model_output_timestamp=None, deadman_enabled=False)
    result = compute_safe_twist(float("nan"), 0.0, now=100.0, watchdog=watchdog, config=CONFIG)
    assert result.reason == REASON_INVALID_OUTPUT


def test_emergency_stop_is_always_zero_and_unconditional():
    result = emergency_stop()
    assert result.reason == REASON_EMERGENCY_STOP
    assert (result.linear_velocity, result.angular_velocity) == (0.0, 0.0)


# =============================================================================
# enforce_deadman (added for the live runner's deadman-independent compile/
# runtime warmup health check -- default True preserves every pre-existing
# call's behavior unchanged).
# =============================================================================


def test_enforce_deadman_defaults_to_true_matching_prior_behavior():
    watchdog = _fresh_watchdog(100.0, deadman=False)
    result = compute_safe_twist(0.3, 0.3, now=100.0, watchdog=watchdog, config=CONFIG)
    assert result.reason == REASON_DEADMAN_RELEASED


def test_enforce_deadman_false_ignores_released_deadman_when_otherwise_healthy():
    watchdog = _fresh_watchdog(100.0, deadman=False)
    result = compute_safe_twist(0.3, 0.3, now=100.0, watchdog=watchdog, config=CONFIG, enforce_deadman=False)
    assert result.reason == REASON_OK


def test_enforce_deadman_false_still_reports_invalid_output():
    watchdog = _fresh_watchdog(100.0, deadman=False)
    result = compute_safe_twist(float("nan"), 0.0, now=100.0, watchdog=watchdog, config=CONFIG, enforce_deadman=False)
    assert result.reason == REASON_INVALID_OUTPUT


def test_enforce_deadman_false_still_reports_stale_data():
    watchdog = WatchdogInputs(camera_timestamp=0.0, state_timestamp=100.0, model_output_timestamp=100.0, deadman_enabled=False)
    result = compute_safe_twist(0.2, 0.2, now=100.0, watchdog=watchdog, config=CONFIG, enforce_deadman=False)
    assert result.reason == REASON_STALE_DATA


def test_enforce_deadman_true_with_deadman_held_is_unaffected():
    watchdog = _fresh_watchdog(100.0, deadman=True)
    result_default = compute_safe_twist(0.2, 0.2, now=100.0, watchdog=watchdog, config=CONFIG)
    result_explicit = compute_safe_twist(0.2, 0.2, now=100.0, watchdog=watchdog, config=CONFIG, enforce_deadman=True)
    assert result_default.reason == result_explicit.reason == REASON_OK
