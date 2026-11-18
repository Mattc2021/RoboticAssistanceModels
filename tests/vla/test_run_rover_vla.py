"""Tests for scripts/run_rover_vla.py's testable core logic -- CLI
validation, batch construction, first-action selection, noise reproducibility,
dry-run zero-command enforcement, and the stale/deadman/invalid-output safety
paths. None of these require a real ROS2 installation or a GPU: camera/state
sources are the project's own ROS-free ReplayCameraSource/ReplayStateSource,
the "safety" object composes the REAL, rclpy-free decision logic from
vla.deployment (the same functions VlaSafetyNode itself calls) so the tests
exercise real behavior, not a reimplementation of it, and the policy/
preprocessor/postprocessor are small fakes.
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

MODULE_PATH = ROOT / "scripts" / "run_rover_vla.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("run_rover_vla", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rrv = _load_module()

from vla.deployment import SafetyWrapperConfig, WatchdogInputs, compute_safe_twist, emergency_stop  # noqa: E402
from vla.teleop.sources import CameraFrame, ReplayCameraSource, ReplayStateSource, StateSample  # noqa: E402

STATE_ORDER = ("left_velocity_turns_s", "right_velocity_turns_s")


# =============================================================================
# Fakes
# =============================================================================


class FakePolicyConfig:
    def __init__(self, chunk_size=10, n_action_steps=10, max_action_dim=32, num_steps=10,
                 input_features=None):
        self.chunk_size = chunk_size
        self.n_action_steps = n_action_steps
        self.max_action_dim = max_action_dim
        self.num_steps = num_steps
        self.input_features = input_features if input_features is not None else {
            "observation.images.front": object(), "observation.state": object(),
        }


class FakePolicy:
    """predict_action_chunk returns a fixed/callable chunk and records every
    call's noise argument, so tests can assert on reproducibility and on
    exactly what was passed through."""

    def __init__(self, config=None, chunk_fn=None):
        self.config = config or FakePolicyConfig()
        self._chunk_fn = chunk_fn
        self.calls = []

    def predict_action_chunk(self, batch, noise=None):
        import torch

        self.calls.append({"batch": batch, "noise": noise})
        if self._chunk_fn is not None:
            return self._chunk_fn(batch, noise)
        # Default: chunk[:, 0, :] = (1.0, 2.0); every later offset = (9.0, 9.0) so
        # a bug that picks the wrong timestep is caught by any test that checks values.
        chunk = torch.full((1, self.config.chunk_size, 2), 9.0)
        chunk[:, 0, 0] = 1.0
        chunk[:, 0, 1] = 2.0
        return chunk


def identity_preprocessor(batch):
    return batch


def identity_postprocessor(tensor):
    return tensor


class FakeSafetyNode:
    """Composes the REAL vla.deployment decision functions (the same ones
    VlaSafetyNode itself calls) instead of a publisher -- so these tests
    exercise real stale/deadman/invalid-output behavior, not a mock of it."""

    def __init__(self, config: SafetyWrapperConfig):
        self.config = config
        self.camera_timestamp = None
        self.state_timestamp = None
        self.deadman = False
        self.published = []
        self.last_now = None  # the raw `now` publish_model_output was called with, for direct assertion

    def note_camera_received(self, *, timestamp=None):
        self.camera_timestamp = timestamp if timestamp is not None else time.time()

    def note_state_received(self, *, timestamp=None):
        self.state_timestamp = timestamp if timestamp is not None else time.time()

    def set_deadman(self, enabled):
        self.deadman = enabled

    def publish_model_output(self, v, omega, *, now=None):
        now = now if now is not None else time.time()
        self.last_now = now
        watchdog = WatchdogInputs(
            camera_timestamp=self.camera_timestamp, state_timestamp=self.state_timestamp,
            model_output_timestamp=now, deadman_enabled=self.deadman,
        )
        result = compute_safe_twist(v, omega, now=now, watchdog=watchdog, config=self.config)
        self.published.append(result)
        return result

    def evaluate_model_output(self, v, omega, *, now=None):
        # Side-effect-free twin of publish_model_output -- same computation, never
        # appended to self.published, matching the real VlaSafetyNode.evaluate_model_output.
        now = now if now is not None else time.time()
        watchdog = WatchdogInputs(
            camera_timestamp=self.camera_timestamp, state_timestamp=self.state_timestamp,
            model_output_timestamp=now, deadman_enabled=self.deadman,
        )
        return compute_safe_twist(v, omega, now=now, watchdog=watchdog, config=self.config)

    def evaluate_model_health(self, v, omega, *, now=None):
        # Deadman-INDEPENDENT health check -- same as evaluate_model_output but
        # enforce_deadman=False, matching the real VlaSafetyNode.evaluate_model_health.
        now = now if now is not None else time.time()
        watchdog = WatchdogInputs(
            camera_timestamp=self.camera_timestamp, state_timestamp=self.state_timestamp,
            model_output_timestamp=now, deadman_enabled=self.deadman,
        )
        return compute_safe_twist(v, omega, now=now, watchdog=watchdog, config=self.config, enforce_deadman=False)

    def publish_emergency_stop(self):
        result = emergency_stop()
        self.published.append(result)
        return result


SAFETY_CONFIG = SafetyWrapperConfig(max_linear_velocity=1.0, max_angular_velocity=1.0, command_timeout_s=0.5)


def _frame(t):
    import numpy as np

    return CameraFrame(camera_name="front_left", timestamp_s=t, device_id="x", image=np.zeros((4, 4, 3), dtype="uint8"))


def _state(t, left=0.1, right=-0.2):
    return StateSample(timestamp_s=t, fields={"left_velocity_turns_s": left, "right_velocity_turns_s": right})


def _run_step(**overrides):
    import torch

    defaults = dict(
        step_index=0,
        camera_source=ReplayCameraSource(name="front_left", frames=[_frame(100.0)]),
        state_source=ReplayStateSource(samples=[_state(100.0)]),
        policy=FakePolicy(),
        preprocessor=identity_preprocessor,
        postprocessor=identity_postprocessor,
        device=torch.device("cpu"),
        instruction="find the red shoe",
        state_field_order=STATE_ORDER,
        safety=FakeSafetyNode(SAFETY_CONFIG),
        deadman_enabled=True,
        dry_run=False,
        noise_mode="fixed",
        noise_seed=42,
        last_frame=None,
        last_state=None,
        now_fn=lambda: 100.0,
    )
    defaults.update(overrides)
    return rrv.run_control_step(**defaults)


# =============================================================================
# CLI argument validation
# =============================================================================


def test_missing_required_args_exits_nonzero(capsys):
    with pytest.raises(SystemExit):
        rrv.parse_args([])


def test_required_flags_present_in_help(capsys):
    with pytest.raises(SystemExit):
        rrv.parse_args(["--help"])
    out = capsys.readouterr().out
    assert "--checkpoint" in out and "--max-linear-velocity" in out and "--max-angular-velocity" in out


def test_max_velocity_flags_have_no_default(capsys):
    # omitting ONLY the velocity bounds (everything else present) must still fail --
    # confirms argparse truly requires them rather than silently defaulting.
    with pytest.raises(SystemExit):
        rrv.parse_args(["--checkpoint", "x", "--instruction", "go", "--max-angular-velocity", "1.0"])


def test_parse_args_loads_default_recipe_num_steps():
    args, recipe = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8",
    ])
    assert args.num_steps == recipe.inference_num_steps == 10
    assert recipe.chunk_size == 10 and recipe.n_action_steps == 10


def test_validate_args_requires_deadman_button_index_when_require_deadman_set():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8", "--require-deadman",
    ])
    errors = rrv.validate_args(args)
    assert any("deadman-button-index" in e for e in errors)


def test_validate_args_passes_with_deadman_button_index_configured():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8",
        "--require-deadman", "--deadman-button-index", "5",
    ])
    assert rrv.validate_args(args) == []


def test_validate_args_rejects_non_positive_rate_hz():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8", "--rate-hz", "0",
    ])
    assert any("rate-hz" in e for e in rrv.validate_args(args))


# =============================================================================
# FP16 precision CLI (required tests 6/7) + validate_args rejection
# =============================================================================


def test_precision_cli_defaults_to_fp32():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8",
    ])
    assert args.precision == "fp32"


def test_precision_cli_accepts_fp16():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8", "--precision", "fp16",
    ])
    assert args.precision == "fp16"


def test_precision_cli_rejects_unsupported_value():
    with pytest.raises(SystemExit):
        rrv.parse_args([
            "--checkpoint", "x", "--instruction", "go",
            "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8", "--precision", "int8",
        ])


def test_validate_args_rejects_fp16_precision_without_cuda_device():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8",
        "--precision", "fp16", "--device", "cpu",
    ])
    errors = rrv.validate_args(args)
    assert any("fp16" in e and "cuda" in e for e in errors)


def test_validate_args_allows_fp16_precision_with_cuda_device():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8",
        "--precision", "fp16", "--device", "cuda",
    ])
    assert rrv.validate_args(args) == []


def test_run_control_step_threads_precision_into_inference_context(monkeypatch):
    calls = []

    def fake_inference_context(device, precision):
        from contextlib import nullcontext

        calls.append(precision)
        return nullcontext()

    monkeypatch.setattr(rrv, "inference_context", fake_inference_context)
    _run_step(precision="fp16")
    assert calls == ["fp16"]


def test_run_control_step_default_precision_is_fp32(monkeypatch):
    calls = []

    def fake_inference_context(device, precision):
        from contextlib import nullcontext

        calls.append(precision)
        return nullcontext()

    monkeypatch.setattr(rrv, "inference_context", fake_inference_context)
    _run_step()  # no precision override
    assert calls == ["fp32"]


def test_build_startup_banner_prints_precision():
    banner = rrv.build_startup_banner(
        checkpoint="ckpt", device_name="cuda", chunk_size=10, n_action_steps=10, num_steps=10,
        camera_topic="/camera/left/image_raw", state_fields=("left_velocity_turns_s",),
        instruction="go", require_deadman=False, max_linear_velocity=0.3, max_angular_velocity=0.8,
        command_timeout_s=0.5, dry_run=False, precision="fp16",
    )
    assert "precision: fp16" in banner


# =============================================================================
# torch.compile CLI (Part 9/10) + validate_args rejection without --dry-run
# =============================================================================


def test_compile_cli_defaults_to_false():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8",
    ])
    assert args.compile is False


def test_compile_cli_accepts_flag():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8", "--compile",
    ])
    assert args.compile is True


def test_compile_mode_cli_defaults_to_reduce_overhead():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8",
    ])
    assert args.compile_mode == "reduce-overhead"


def test_validate_args_rejects_compile_non_dry_run_without_require_deadman():
    # Part 5/7: --compile + non-dry-run + no --require-deadman must be rejected --
    # compiled live motion is never allowed without a deadman gate.
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8", "--compile",
    ])
    errors = rrv.validate_args(args)
    assert any("--require-deadman" in e for e in errors)


def test_validate_args_allows_compile_with_dry_run():
    # --compile + --dry-run is always allowed, with or without deadman -- warmup runs
    # under permanently forced-zero output (Part 6).
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8", "--compile", "--dry-run",
    ])
    assert rrv.validate_args(args) == []


def test_validate_args_allows_compile_non_dry_run_with_require_deadman():
    # Part 7: --compile + non-dry-run + --require-deadman (+ a configured button index) is
    # the one allowed non-dry-run compiled configuration.
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8", "--compile",
        "--require-deadman", "--deadman-button-index", "5",
    ])
    assert rrv.validate_args(args) == []


def test_compile_warmup_calls_cli_defaults_to_five():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8",
    ])
    assert args.compile_warmup_calls == 5


def test_compile_warmup_calls_cli_accepts_override():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8", "--compile-warmup-calls", "8",
    ])
    assert args.compile_warmup_calls == 8


def test_validate_args_rejects_non_positive_compile_warmup_calls():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8", "--compile-warmup-calls", "0",
    ])
    assert any("compile-warmup-calls" in e for e in rrv.validate_args(args))


def test_build_startup_banner_prints_compile_disabled_by_default():
    banner = rrv.build_startup_banner(
        checkpoint="ckpt", device_name="cuda", chunk_size=10, n_action_steps=10, num_steps=10,
        camera_topic="/camera/left/image_raw", state_fields=("left_velocity_turns_s",),
        instruction="go", require_deadman=False, max_linear_velocity=0.3, max_angular_velocity=0.8,
        command_timeout_s=0.5, dry_run=False,
    )
    assert "torch.compile: disabled" in banner
    assert "compile mode" not in banner


def test_build_startup_banner_prints_compile_enabled_and_mode():
    banner = rrv.build_startup_banner(
        checkpoint="ckpt", device_name="cuda", chunk_size=10, n_action_steps=10, num_steps=10,
        camera_topic="/camera/left/image_raw", state_fields=("left_velocity_turns_s",),
        instruction="go", require_deadman=False, max_linear_velocity=0.3, max_angular_velocity=0.8,
        command_timeout_s=0.5, dry_run=True, compile_enabled=True, compile_mode="max-autotune",
    )
    assert "torch.compile: enabled" in banner
    assert "compile mode: max-autotune" in banner


def test_build_startup_banner_prints_compile_warmup_calls_only_when_enabled():
    disabled_banner = rrv.build_startup_banner(
        checkpoint="ckpt", device_name="cuda", chunk_size=10, n_action_steps=10, num_steps=10,
        camera_topic="/camera/left/image_raw", state_fields=("left_velocity_turns_s",),
        instruction="go", require_deadman=False, max_linear_velocity=0.3, max_angular_velocity=0.8,
        command_timeout_s=0.5, dry_run=True,
    )
    assert "warmup calls" not in disabled_banner

    enabled_banner = rrv.build_startup_banner(
        checkpoint="ckpt", device_name="cuda", chunk_size=10, n_action_steps=10, num_steps=10,
        camera_topic="/camera/left/image_raw", state_fields=("left_velocity_turns_s",),
        instruction="go", require_deadman=True, max_linear_velocity=0.3, max_angular_velocity=0.8,
        command_timeout_s=0.5, dry_run=False, compile_enabled=True, compile_warmup_calls=7,
    )
    assert "warmup calls required to arm: 7" in enabled_banner


# =============================================================================
# Compile-warmup/arming state machine (Part 1-13 of the compile-warmup task).
# None of these require CUDA/torch.compile/ROS2 -- they exercise
# run_control_step's pure state-machine logic directly via _run_step(),
# reusing FakeSafetyNode's real vla.deployment decision functions exactly
# like every other safety test in this file.
# =============================================================================


def test_compiled_dry_run_always_zero_regardless_of_warmup_progress():
    # Required test 1. Part 6: compiled dry-run must publish zero forever, even once
    # warmup_good_count would otherwise be enough to arm.
    for wgc in (0, 2, rrv.DEFAULT_COMPILE_WARMUP_CALLS, rrv.DEFAULT_COMPILE_WARMUP_CALLS + 3):
        log, _, _ = _run_step(compile_enabled=True, dry_run=True, warmup_good_count=wgc)
        assert log.safe_v == 0.0 and log.safe_omega == 0.0
        assert log.safety_reason == "emergency_stop"
        assert log.control_state == rrv.CONTROL_STATE_DRY_RUN


def test_first_hundred_second_compile_call_never_arms():
    # Required test 3/10 -- the central safety requirement. Frame/state arrive at t=100.0;
    # `now_fn` simulates the post-inference clock reading 100s later (as if the first
    # compiled predict_action_chunk() call itself took ~100s), which is exactly the
    # real observed Jetson first-compiled-call behavior (~101s). Expected: output zero,
    # state stays compile_warmup, good count stays 0, no motion path executed.
    log, _, _ = _run_step(compile_enabled=True, dry_run=False, warmup_good_count=0, now_fn=lambda: 200.0)
    assert log.safe_v == 0.0 and log.safe_omega == 0.0
    assert log.control_state == rrv.CONTROL_STATE_COMPILE_WARMUP
    assert log.warmup_good_count == 0


def test_stale_observation_to_command_age_resets_warmup_counter():
    # Required test 4/11 -- mirrors a real observed Jetson sample: command_timeout=0.5,
    # observation_to_command_age=0.509. Must not count as healthy; counter resets.
    log, _, _ = _run_step(compile_enabled=True, dry_run=False, warmup_good_count=3, now_fn=lambda: 100.509)
    assert log.warmup_good_count == 0
    assert log.control_state == rrv.CONTROL_STATE_COMPILE_WARMUP
    assert log.safe_v == 0.0 and log.safe_omega == 0.0


def test_n_consecutive_healthy_calls_arm():
    # Required test 5/12: 5 consecutive healthy calls (fresh ages, all finite) -> ARMED
    # only on the 5th; every call before that still forces zero output.
    ages = [0.40, 0.42, 0.39, 0.44, 0.41]
    required = 5
    warmup_good_count = 0
    for i, age in enumerate(ages):
        log, _, _ = _run_step(
            compile_enabled=True, dry_run=False, warmup_good_count=warmup_good_count,
            warmup_required_count=required, now_fn=lambda age=age: 100.0 + age,
        )
        warmup_good_count = log.warmup_good_count
        if i < len(ages) - 1:
            assert log.control_state == rrv.CONTROL_STATE_COMPILE_WARMUP
            assert log.safe_v == 0.0 and log.safe_omega == 0.0
        else:
            assert log.control_state == rrv.CONTROL_STATE_ARMED
    assert warmup_good_count == required


def test_no_nonzero_output_before_arming_even_with_large_raw_action():
    # Required test 6: a large raw model output must still publish exactly zero pre-arming.
    def huge_chunk(batch, noise):
        import torch

        chunk = torch.full((1, 10, 2), 9.0)
        chunk[:, 0, 0] = 5.0
        chunk[:, 0, 1] = -5.0
        return chunk

    log, _, _ = _run_step(compile_enabled=True, dry_run=False, warmup_good_count=0, policy=FakePolicy(chunk_fn=huge_chunk))
    assert log.raw_v == pytest.approx(5.0) and log.raw_omega == pytest.approx(-5.0)
    assert log.safe_v == 0.0 and log.safe_omega == 0.0
    assert log.control_state == rrv.CONTROL_STATE_COMPILE_WARMUP


def test_deadman_still_gates_after_arming():
    # Required test 7: ARMED does not bypass the existing deadman gate.
    log, _, _ = _run_step(
        compile_enabled=True, dry_run=False, warmup_good_count=rrv.DEFAULT_COMPILE_WARMUP_CALLS,
        deadman_enabled=False,
    )
    assert log.control_state == rrv.CONTROL_STATE_ARMED
    assert log.safety_reason == "deadman_released"
    assert log.safe_v == 0.0 and log.safe_omega == 0.0


def test_stale_input_after_arming_still_forces_zero():
    # Required test 8: ARMED is never latched as permission to ignore a later stale input.
    log, _, _ = _run_step(
        compile_enabled=True, dry_run=False, warmup_good_count=rrv.DEFAULT_COMPILE_WARMUP_CALLS,
        now_fn=lambda: 101.0,
    )
    assert log.control_state == rrv.CONTROL_STATE_ARMED
    assert log.safety_reason == "stale_data"
    assert log.safe_v == 0.0 and log.safe_omega == 0.0


def test_invalid_output_after_arming_still_forces_zero():
    # Required test 9: ARMED is never latched as permission to ignore a non-finite output.
    def nan_chunk(batch, noise):
        import torch

        return torch.full((1, 10, 2), float("nan"))

    log, _, _ = _run_step(
        compile_enabled=True, dry_run=False, warmup_good_count=rrv.DEFAULT_COMPILE_WARMUP_CALLS,
        policy=FakePolicy(chunk_fn=nan_chunk),
    )
    assert log.control_state == rrv.CONTROL_STATE_ARMED
    assert log.safety_reason == "invalid_output"
    assert log.safe_v == 0.0 and log.safe_omega == 0.0


def test_armed_healthy_fresh_call_passes_through_to_safety_wrapper():
    # Sanity counterpart to the above: once armed, a genuinely healthy call DOES publish
    # the (clamped) model output via the real, unmodified SafetyWrapper decision.
    log, _, _ = _run_step(compile_enabled=True, dry_run=False, warmup_good_count=rrv.DEFAULT_COMPILE_WARMUP_CALLS)
    assert log.control_state == rrv.CONTROL_STATE_ARMED
    assert log.safety_reason == "ok"


def test_non_compile_control_state_unchanged_behavior():
    # Required test 12/13: compile_enabled defaults to False -- the new control_state/
    # warmup fields are purely diagnostic labels here and must not gate anything.
    armed_log, _, _ = _run_step(dry_run=False)
    assert armed_log.control_state == rrv.CONTROL_STATE_ARMED
    assert armed_log.safety_reason == "ok"  # unchanged: published immediately, no warmup gate

    dry_run_log, _, _ = _run_step(dry_run=True)
    assert dry_run_log.control_state == rrv.CONTROL_STATE_DRY_RUN
    assert dry_run_log.safety_reason == "emergency_stop"


def test_waiting_for_inputs_control_state_before_first_observation():
    # A camera/state source pair that has never produced a sample yet.
    log, _, _ = _run_step(
        camera_source=ReplayCameraSource(name="front_left", frames=[]),
        state_source=ReplayStateSource(samples=[]),
    )
    assert log.control_state == rrv.CONTROL_STATE_WAITING_FOR_INPUTS
    assert log.safe_v == 0.0 and log.safe_omega == 0.0


def test_warmup_health_ignores_deadman_state_when_otherwise_healthy():
    # Required tests 1/2: deadman state must NOT affect whether a warmup call is
    # healthy -- the real bug being fixed here (a released deadman was previously
    # incorrectly resetting the warmup counter).
    for deadman in (True, False):
        log, _, _ = _run_step(compile_enabled=True, dry_run=False, warmup_good_count=0, deadman_enabled=deadman)
        assert log.warmup_good_count == 1, f"deadman={deadman} must not change warmup health"
        assert log.control_state == rrv.CONTROL_STATE_COMPILE_WARMUP
        assert log.safe_v == 0.0 and log.safe_omega == 0.0  # still forced zero pre-arming either way


def test_warmup_counter_resets_on_stale_input_regardless_of_deadman():
    # Required tests 3/4.
    for deadman in (True, False):
        log, _, _ = _run_step(
            compile_enabled=True, dry_run=False, warmup_good_count=3, deadman_enabled=deadman,
            now_fn=lambda: 101.0,
        )
        assert log.warmup_good_count == 0, f"deadman={deadman}: stale input must still reset the counter"


def test_warmup_counter_resets_on_non_finite_output_regardless_of_deadman():
    # Required test 5.
    def nan_chunk(batch, noise):
        import torch

        return torch.full((1, 10, 2), float("nan"))

    for deadman in (True, False):
        log, _, _ = _run_step(
            compile_enabled=True, dry_run=False, warmup_good_count=3, deadman_enabled=deadman,
            policy=FakePolicy(chunk_fn=nan_chunk),
        )
        assert log.warmup_good_count == 0, f"deadman={deadman}: non-finite output must still reset the counter"


def test_five_healthy_calls_with_deadman_released_throughout_still_arms():
    # Required test 6: compile/runtime warmup must complete even if the operator never
    # holds the deadman at all during warmup.
    ages = [0.40, 0.42, 0.39, 0.44, 0.41]
    warmup_good_count = 0
    log = None
    for age in ages:
        log, _, _ = _run_step(
            compile_enabled=True, dry_run=False, warmup_good_count=warmup_good_count,
            deadman_enabled=False, now_fn=lambda age=age: 100.0 + age,
        )
        warmup_good_count = log.warmup_good_count
    assert warmup_good_count == 5
    assert log.control_state == rrv.CONTROL_STATE_ARMED


def test_releasing_deadman_after_arming_does_not_reset_warmup_count():
    # Required test 9.
    log, _, _ = _run_step(
        compile_enabled=True, dry_run=False, warmup_good_count=rrv.DEFAULT_COMPILE_WARMUP_CALLS,
        deadman_enabled=False,
    )
    assert log.warmup_good_count == rrv.DEFAULT_COMPILE_WARMUP_CALLS
    assert log.control_state == rrv.CONTROL_STATE_ARMED
    # Output is still zero -- but via the deadman gate on the REAL publish path, not a
    # de-armed/reset-to-warmup state.
    assert log.safety_reason == "deadman_released"
    assert log.safe_v == 0.0 and log.safe_omega == 0.0


def test_deadman_re_engaged_after_arming_resumes_model_output_immediately():
    # Required test 10: once armed, re-engaging the deadman with fresh data resumes the
    # real model-command path immediately -- no re-warmup required.
    log, _, _ = _run_step(
        compile_enabled=True, dry_run=False, warmup_good_count=rrv.DEFAULT_COMPILE_WARMUP_CALLS,
        deadman_enabled=True,
    )
    assert log.control_state == rrv.CONTROL_STATE_ARMED
    assert log.safety_reason == "ok"
    assert log.warmup_good_count == rrv.DEFAULT_COMPILE_WARMUP_CALLS


def test_publish_model_output_still_enforces_deadman_by_default():
    # Required test 12: the real publication path's deadman enforcement is unaffected --
    # only the side-effect-free warmup health check (evaluate_model_health) ignores it.
    safety = FakeSafetyNode(SAFETY_CONFIG)
    safety.note_camera_received(timestamp=100.0)
    safety.note_state_received(timestamp=100.0)
    safety.set_deadman(False)
    result = safety.publish_model_output(0.5, 0.5, now=100.0)
    assert result.reason == "deadman_released"
    assert result.linear_velocity == 0.0 and result.angular_velocity == 0.0


def test_velocity_clamp_behavior_unchanged():
    # Required test 14: enforce_deadman's addition to compute_safe_twist must not affect
    # clamp behavior at all.
    result = compute_safe_twist(
        5.0, -5.0, now=100.0,
        watchdog=WatchdogInputs(camera_timestamp=100.0, state_timestamp=100.0, model_output_timestamp=100.0, deadman_enabled=True),
        config=SAFETY_CONFIG,
    )
    assert result.reason == "ok"
    assert result.linear_velocity == pytest.approx(SAFETY_CONFIG.max_linear_velocity)
    assert result.angular_velocity == pytest.approx(-SAFETY_CONFIG.max_angular_velocity)


def test_csv_includes_control_state_and_warmup_progress(tmp_path):
    # Required test 11.
    assert "control_state" in rrv.CSV_FIELDS
    assert "warmup_good_count" in rrv.CSV_FIELDS
    assert "warmup_required_count" in rrv.CSV_FIELDS

    handle, writer = rrv.open_csv_logger(tmp_path / "log.csv")
    log, _, _ = _run_step(compile_enabled=True, dry_run=False, warmup_good_count=2)
    rrv.write_csv_row(writer, log)
    handle.close()
    import csv as csv_module

    with (tmp_path / "log.csv").open(newline="", encoding="utf-8") as f:
        reader = csv_module.DictReader(f)
        rows = list(reader)
    assert rows[0]["control_state"] == rrv.CONTROL_STATE_COMPILE_WARMUP
    assert rows[0]["warmup_good_count"] == "3"
    assert rows[0]["warmup_required_count"] == str(rrv.DEFAULT_COMPILE_WARMUP_CALLS)


# =============================================================================
# checkpoint/recipe horizon + contract mismatch rejection
# =============================================================================


def test_validate_checkpoint_horizon_accepts_matching_config():
    recipe = rrv.load_training_recipe()
    rrv.validate_checkpoint_horizon(FakePolicyConfig(10, 10), recipe)


def test_validate_checkpoint_horizon_rejects_mismatch():
    recipe = rrv.load_training_recipe()
    with pytest.raises(ValueError, match="horizon mismatch"):
        rrv.validate_checkpoint_horizon(FakePolicyConfig(chunk_size=50, n_action_steps=50), recipe)


def test_validate_checkpoint_contract_accepts_exact_match():
    rrv.validate_checkpoint_contract(
        FakePolicyConfig(), expected_image_key="observation.images.front", expected_state_key="observation.state",
    )


def test_validate_checkpoint_contract_rejects_extra_input():
    config = FakePolicyConfig(input_features={
        "observation.images.front": object(), "observation.state": object(), "observation.images.front_right": object(),
    })
    with pytest.raises(ValueError, match="contract mismatch"):
        rrv.validate_checkpoint_contract(config, expected_image_key="observation.images.front", expected_state_key="observation.state")


def test_validate_checkpoint_contract_rejects_missing_state():
    config = FakePolicyConfig(input_features={"observation.images.front": object()})
    with pytest.raises(ValueError, match="contract mismatch"):
        rrv.validate_checkpoint_contract(config, expected_image_key="observation.images.front", expected_state_key="observation.state")


# =============================================================================
# batch construction / state ordering / image conversion
# =============================================================================


def test_image_to_chw_float_tensor_shape_and_range():
    import numpy as np

    image = (np.random.rand(8, 16, 3) * 255).astype("uint8")
    tensor = rrv.image_to_chw_float_tensor(image)
    assert tuple(tensor.shape) == (3, 8, 16)
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0


def test_extract_state_values_looks_up_by_name_not_dict_order():
    # Fields given in REVERSED insertion order vs. STATE_ORDER -- a positional bug
    # would silently swap left/right.
    fields = {"right_velocity_turns_s": 1.0, "left_velocity_turns_s": 2.0}
    assert rrv.extract_state_values(fields, STATE_ORDER) == [2.0, 1.0]


def test_extract_state_values_missing_field_raises():
    with pytest.raises(ValueError, match="missing"):
        rrv.extract_state_values({"left_velocity_turns_s": 1.0}, STATE_ORDER)


def test_build_live_batch_uses_real_lerobot_keys_and_batch_dim_one():
    import numpy as np

    batch = rrv.build_live_batch(np.zeros((4, 4, 3), dtype="uint8"), [0.1, -0.2], "go")
    assert set(batch.keys()) == {"observation.images.front", "observation.state", "task"}
    assert batch["observation.images.front"].shape[0] == 1
    assert batch["observation.state"].shape == (1, 2)
    assert batch["task"] == ["go"]


# =============================================================================
# first-action-only selection + postprocessor application
# =============================================================================


def test_select_first_action_takes_only_offset_zero():
    import torch

    chunk = torch.zeros((1, 5, 2))
    chunk[:, 0, :] = torch.tensor([1.0, 2.0])
    chunk[:, 1:, :] = 9.0
    first = rrv.select_first_action(chunk)
    assert torch.equal(first, torch.tensor([[1.0, 2.0]]))


def test_run_control_step_applies_postprocessor_before_extracting_scalars():
    def scaling_postprocessor(tensor):
        return tensor * 10.0

    log, _, _ = _run_step(postprocessor=scaling_postprocessor)
    assert log.raw_v == pytest.approx(10.0)
    assert log.raw_omega == pytest.approx(20.0)


# =============================================================================
# fixed noise reproducibility
# =============================================================================


def test_fixed_noise_mode_is_reproducible_across_calls():
    policy = FakePolicy()
    log1, _, _ = _run_step(policy=policy, noise_mode="fixed", noise_seed=42)
    log2, _, _ = _run_step(policy=policy, noise_mode="fixed", noise_seed=42)
    noise1, noise2 = policy.calls[0]["noise"], policy.calls[1]["noise"]
    import torch

    assert torch.equal(noise1, noise2)


def test_random_noise_mode_passes_no_noise_argument():
    policy = FakePolicy()
    _run_step(policy=policy, noise_mode="random")
    assert policy.calls[0]["noise"] is None


# =============================================================================
# dry-run always produces zero command authority
# =============================================================================


def test_dry_run_always_publishes_zero_regardless_of_model_output():
    def huge_chunk(batch, noise):
        import torch

        return torch.full((1, 10, 2), 999.0)

    safety = FakeSafetyNode(SAFETY_CONFIG)
    log, _, _ = _run_step(policy=FakePolicy(chunk_fn=huge_chunk), dry_run=True, safety=safety, deadman_enabled=True)
    assert log.safe_v == 0.0 and log.safe_omega == 0.0
    assert log.safety_reason == "emergency_stop"
    # the model's raw (pre-safety) prediction is still logged for diagnostics...
    assert log.raw_v == pytest.approx(999.0)
    # ...but nothing resembling it was ever published.
    assert all(p.linear_velocity == 0.0 and p.angular_velocity == 0.0 for p in safety.published)


# =============================================================================
# stale camera / stale state / deadman / invalid output -> zero
# =============================================================================


def test_stale_camera_forces_zero():
    # Camera never produces a frame at all -- note_camera_received() is never called,
    # so the real watchdog in vla.deployment sees camera_timestamp=None forever.
    safety = FakeSafetyNode(SAFETY_CONFIG)
    log, last_frame, last_state = _run_step(
        camera_source=ReplayCameraSource(name="front_left", frames=[]),
        state_source=ReplayStateSource(samples=[_state(100.0)]),
        safety=safety,
    )
    # No camera frame has EVER arrived -> no inference is even attempted; the step
    # publishes an unconditional safe-zero.
    assert log.safe_v == 0.0 and log.safe_omega == 0.0


def test_stale_camera_after_first_sample_forces_zero_on_a_later_step():
    safety = FakeSafetyNode(SAFETY_CONFIG)
    camera = ReplayCameraSource(name="front_left", frames=[_frame(0.0)])  # only ONE frame ever
    state = ReplayStateSource(samples=[_state(0.0), _state(100.0)])
    log1, last_frame, last_state = rrv.run_control_step(
        step_index=0, camera_source=camera, state_source=state, policy=FakePolicy(),
        preprocessor=identity_preprocessor, postprocessor=identity_postprocessor,
        device=__import__("torch").device("cpu"), instruction="go", state_field_order=STATE_ORDER,
        safety=safety, deadman_enabled=True, dry_run=False, noise_mode="fixed", noise_seed=42,
        last_frame=None, last_state=None, now_fn=lambda: 0.0,
    )
    assert log1.safety_reason == "ok"
    # Now at t=100 (well past the 0.5s command_timeout_s) with no new camera frame.
    log2, _, _ = rrv.run_control_step(
        step_index=1, camera_source=camera, state_source=state, policy=FakePolicy(),
        preprocessor=identity_preprocessor, postprocessor=identity_postprocessor,
        device=__import__("torch").device("cpu"), instruction="go", state_field_order=STATE_ORDER,
        safety=safety, deadman_enabled=True, dry_run=False, noise_mode="fixed", noise_seed=42,
        last_frame=last_frame, last_state=last_state, now_fn=lambda: 100.0,
    )
    assert log2.safety_reason == "stale_data"
    assert log2.safe_v == 0.0 and log2.safe_omega == 0.0


def test_stale_state_forces_zero():
    safety = FakeSafetyNode(SAFETY_CONFIG)
    log, _, _ = _run_step(
        camera_source=ReplayCameraSource(name="front_left", frames=[_frame(100.0)]),
        state_source=ReplayStateSource(samples=[]),
        safety=safety,
    )
    assert log.safe_v == 0.0 and log.safe_omega == 0.0


def test_deadman_false_forces_zero():
    safety = FakeSafetyNode(SAFETY_CONFIG)
    log, _, _ = _run_step(safety=safety, deadman_enabled=False)
    assert log.safety_reason == "deadman_released"
    assert log.safe_v == 0.0 and log.safe_omega == 0.0


def test_invalid_model_output_forces_zero():
    def nan_chunk(batch, noise):
        import torch

        return torch.full((1, 10, 2), float("nan"))

    log, _, _ = _run_step(policy=FakePolicy(chunk_fn=nan_chunk))
    assert log.safety_reason == "invalid_output"
    assert log.safe_v == 0.0 and log.safe_omega == 0.0


# =============================================================================
# deadman mapping (pure)
# =============================================================================


def test_deadman_enabled_from_joy_fields_threshold():
    assert rrv.deadman_enabled_from_joy_fields({"rb_deadman": 1.0}, threshold=0.5) is True
    assert rrv.deadman_enabled_from_joy_fields({"rb_deadman": 0.0}, threshold=0.5) is False
    assert rrv.deadman_enabled_from_joy_fields({}, threshold=0.5) is False


def test_read_latest_deadman_fails_safe_when_no_sample_cached():
    class _FakeBridge:
        def latest(self, key):
            return None

    from vla.teleop.ros2_sources import JoyMapping

    assert rrv.read_latest_deadman(_FakeBridge(), "joy:deadman", JoyMapping(deadman_button=5)) is False


# =============================================================================
# Ctrl-C / exception shutdown path requests emergency stop
# =============================================================================


def test_run_loop_publishes_emergency_stop_on_normal_completion():
    import torch

    safety = FakeSafetyNode(SAFETY_CONFIG)
    code = rrv.run_loop(
        camera_source=ReplayCameraSource(name="front_left", frames=[_frame(0.0)] * 5),
        state_source=ReplayStateSource(samples=[_state(0.0)] * 5),
        policy=FakePolicy(), preprocessor=identity_preprocessor, postprocessor=identity_postprocessor,
        device=torch.device("cpu"), instruction_holder=rrv.InstructionHolder("go"),
        state_field_order=STATE_ORDER, safety=safety, deadman_source=None, dry_run=False,
        noise_mode="fixed", noise_seed=42, rate_hz=1000.0, max_steps=3, console_log_interval=0,
        now_fn=lambda: 0.0, sleep_fn=lambda s: None,
    )
    assert code == 0
    assert safety.published[-1].reason == "emergency_stop"


def test_run_loop_publishes_emergency_stop_and_reraises_on_exception():
    import torch

    class ExplodingPolicy(FakePolicy):
        def predict_action_chunk(self, batch, noise=None):
            raise RuntimeError("model exploded")

    safety = FakeSafetyNode(SAFETY_CONFIG)
    with pytest.raises(RuntimeError, match="model exploded"):
        rrv.run_loop(
            camera_source=ReplayCameraSource(name="front_left", frames=[_frame(0.0)] * 5),
            state_source=ReplayStateSource(samples=[_state(0.0)] * 5),
            policy=ExplodingPolicy(), preprocessor=identity_preprocessor, postprocessor=identity_postprocessor,
            device=torch.device("cpu"), instruction_holder=rrv.InstructionHolder("go"),
            state_field_order=STATE_ORDER, safety=safety, deadman_source=None, dry_run=False,
            noise_mode="fixed", noise_seed=42, rate_hz=1000.0, max_steps=None, console_log_interval=0,
            now_fn=lambda: 0.0, sleep_fn=lambda s: None,
        )
    assert safety.published[-1].reason == "emergency_stop"


# =============================================================================
# CSV logging
# =============================================================================


def test_write_csv_row_matches_declared_fields(tmp_path):
    handle, writer = rrv.open_csv_logger(tmp_path / "log.csv")
    log, _, _ = _run_step()
    rrv.write_csv_row(writer, log)
    handle.close()
    import csv as csv_module

    with (tmp_path / "log.csv").open(newline="", encoding="utf-8") as f:
        reader = csv_module.DictReader(f)
        assert reader.fieldnames == list(rrv.CSV_FIELDS)
        rows = list(reader)
    assert len(rows) == 1


# =============================================================================
# clock-domain regression (real Jetson bug: camera/state timestamps are
# time.monotonic()-based from Ros2TeleopBridge, but `now_fn` previously
# defaulted to time.time() -- comparing the two produced ~epoch-sized
# camera_age_s/state_age_s and, outside --dry-run, would make
# compute_safe_twist() classify every fresh sample as permanently stale.
# =============================================================================


def test_run_control_step_default_now_fn_is_monotonic_not_wall_clock():
    import time as time_module

    assert rrv.run_control_step.__kwdefaults__["now_fn"] is time_module.monotonic


def test_run_loop_default_now_fn_is_monotonic_not_wall_clock():
    import time as time_module

    assert rrv.run_loop.__kwdefaults__["now_fn"] is time_module.monotonic


def test_camera_and_state_age_are_small_and_correct_under_monotonic_like_timestamps():
    # The exact shape of the real bug report: timestamps close together on a
    # monotonic-style clock, not epoch time.
    log, _, _ = _run_step(
        camera_source=ReplayCameraSource(name="front_left", frames=[_frame(1000.075)]),
        state_source=ReplayStateSource(samples=[_state(1000.090)]),
        now_fn=lambda: 1000.100,
    )
    assert log.camera_age_s == pytest.approx(0.025, abs=1e-9)
    assert log.state_age_s == pytest.approx(0.010, abs=1e-9)


def test_fresh_monotonic_camera_and_state_pass_the_stale_watchdog():
    safety = FakeSafetyNode(SAFETY_CONFIG)  # command_timeout_s=0.5
    log, _, _ = _run_step(
        camera_source=ReplayCameraSource(name="front_left", frames=[_frame(1000.075)]),
        state_source=ReplayStateSource(samples=[_state(1000.090)]),
        now_fn=lambda: 1000.100,
        safety=safety,
    )
    assert log.safety_reason == "ok"


def test_camera_timestamp_older_than_command_timeout_is_stale_under_monotonic_clock():
    safety = FakeSafetyNode(SAFETY_CONFIG)  # command_timeout_s=0.5
    log, _, _ = _run_step(
        camera_source=ReplayCameraSource(name="front_left", frames=[_frame(1000.0)]),
        state_source=ReplayStateSource(samples=[_state(1000.090)]),
        now_fn=lambda: 1001.0,  # 1s after the camera frame -- past the 0.5s timeout
        safety=safety,
    )
    assert log.safety_reason == "stale_data"
    assert log.safe_v == 0.0 and log.safe_omega == 0.0


def test_step_log_timestamp_is_wall_clock_not_monotonic():
    # StepLog.timestamp is the human-readable/CSV-logged field -- it must come from
    # wall_time_fn, never from the monotonic now_fn used for age/watchdog math.
    log, _, _ = _run_step(now_fn=lambda: 5.0, wall_time_fn=lambda: 1_700_000_000.0)
    assert log.timestamp == 1_700_000_000.0
    assert log.camera_age_s is not None and log.camera_age_s < 1000  # driven by now_fn, not wall_time_fn


def test_dry_run_still_logs_raw_prediction_and_forces_zero_under_monotonic_clock():
    # Part 15/Part 6 item 6: dry-run behavior must be unchanged by the clock-domain fix.
    def huge_chunk(batch, noise):
        import torch

        return torch.full((1, 10, 2), 999.0)

    log, _, _ = _run_step(
        policy=FakePolicy(chunk_fn=huge_chunk),
        camera_source=ReplayCameraSource(name="front_left", frames=[_frame(1000.075)]),
        state_source=ReplayStateSource(samples=[_state(1000.090)]),
        now_fn=lambda: 1000.100,
        dry_run=True,
    )
    assert log.raw_v == pytest.approx(999.0)
    assert log.safe_v == 0.0 and log.safe_omega == 0.0
    assert log.safety_reason == "emergency_stop"


def test_run_loop_emergency_stop_on_exception_still_holds_with_monotonic_default():
    # Re-confirms item 7 (Ctrl-C/exception -> emergency stop) specifically against the
    # NEW real default now_fn (time.monotonic), not just an injected fake clock.
    import torch

    class ExplodingPolicy(FakePolicy):
        def predict_action_chunk(self, batch, noise=None):
            raise RuntimeError("model exploded")

    safety = FakeSafetyNode(SAFETY_CONFIG)
    with pytest.raises(RuntimeError, match="model exploded"):
        rrv.run_loop(
            camera_source=ReplayCameraSource(name="front_left", frames=[_frame(0.0)] * 5),
            state_source=ReplayStateSource(samples=[_state(0.0)] * 5),
            policy=ExplodingPolicy(), preprocessor=identity_preprocessor, postprocessor=identity_postprocessor,
            device=torch.device("cpu"), instruction_holder=rrv.InstructionHolder("go"),
            state_field_order=STATE_ORDER, safety=safety, deadman_source=None, dry_run=False,
            noise_mode="fixed", noise_seed=42, rate_hz=1000.0, max_steps=None, console_log_interval=0,
            sleep_fn=lambda s: None,  # now_fn/wall_time_fn left at their real defaults on purpose
        )
    assert safety.published[-1].reason == "emergency_stop"


# =============================================================================
# post-inference freshness regression (real Jetson bug: `now` for the
# watchdog/safety decision was captured BEFORE policy.predict_action_chunk(),
# then reused after a multi-second inference call -- a frame fresh at
# inference START could still be published as "fresh" after inference spent
# seconds running. `now_fn` must now be called AFTER inference/postprocessing.
# =============================================================================


class _FakeClock:
    """A controllable monotonic-like clock: `now_fn` reads `.value`;
    `.advance(dt)` simulates time passing (e.g. inside a slow fake
    inference call) -- lets a test prove `now_fn()` is called at the right
    MOMENT, not just that the age arithmetic is correct given a fixed value."""

    def __init__(self, start: float):
        self.value = start

    def now(self) -> float:
        return self.value

    def advance(self, dt: float) -> None:
        self.value += dt


def _slow_policy(clock: "_FakeClock", advance_s: float, action=(0.1, 0.1)) -> FakePolicy:
    def chunk_fn(batch, noise):
        import torch

        clock.advance(advance_s)  # simulate real inference wall-clock time elapsing
        chunk = torch.zeros((1, 10, 2))
        chunk[:, 0, :] = torch.tensor(list(action))
        return chunk

    return FakePolicy(chunk_fn=chunk_fn)


def test_post_inference_age_reflects_time_spent_in_inference():
    # Required test 1: camera=1000.00, state=1000.02, inference ~2s starting ~1000.05.
    clock = _FakeClock(start=1000.05)
    log, _, _ = _run_step(
        policy=_slow_policy(clock, advance_s=2.0),
        camera_source=ReplayCameraSource(name="front_left", frames=[_frame(1000.00)]),
        state_source=ReplayStateSource(samples=[_state(1000.02)]),
        now_fn=clock.now,
    )
    # The OLD bug would have reported ~0.05/~0.03 (now_fn called before inference).
    assert log.camera_age_s == pytest.approx(2.05, abs=1e-6)
    assert log.state_age_s == pytest.approx(2.03, abs=1e-6)
    assert log.observation_to_command_age_s == pytest.approx(2.05, abs=1e-6)


def test_safety_now_is_post_inference_not_pre_inference():
    # Required test 2: the `now` passed to safety.publish_model_output(...) must be the
    # POST-inference value, not whatever now_fn() returned before inference started.
    clock = _FakeClock(start=1000.05)
    safety = FakeSafetyNode(SAFETY_CONFIG)
    _run_step(
        policy=_slow_policy(clock, advance_s=2.0),
        camera_source=ReplayCameraSource(name="front_left", frames=[_frame(1000.00)]),
        state_source=ReplayStateSource(samples=[_state(1000.02)]),
        now_fn=clock.now,
        safety=safety,
    )
    assert safety.last_now == pytest.approx(1002.05, abs=1e-6)


def test_stale_command_rejected_when_inference_exceeds_command_timeout():
    # Required test 3: command_timeout_s=0.5 (SAFETY_CONFIG), simulated 2s inference ->
    # the real vla.deployment safety logic must reject the command as stale.
    clock = _FakeClock(start=1000.05)
    safety = FakeSafetyNode(SAFETY_CONFIG)
    log, _, _ = _run_step(
        policy=_slow_policy(clock, advance_s=2.0),
        camera_source=ReplayCameraSource(name="front_left", frames=[_frame(1000.00)]),
        state_source=ReplayStateSource(samples=[_state(1000.02)]),
        now_fn=clock.now,
        safety=safety,
    )
    assert log.safety_reason == "stale_data"
    assert log.safe_v == 0.0 and log.safe_omega == 0.0


def test_fast_inference_still_passes_the_stale_watchdog():
    # Required test 4: fast inference (e.g. GPU, not Jetson) -- post-inference ages are
    # still comfortably fresh and must NOT be incorrectly rejected.
    clock = _FakeClock(start=1000.00)
    safety = FakeSafetyNode(SAFETY_CONFIG)
    log, _, _ = _run_step(
        policy=_slow_policy(clock, advance_s=0.03),  # camera_age ~0.08s, state_age ~0.05s after
        camera_source=ReplayCameraSource(name="front_left", frames=[_frame(999.95)]),
        state_source=ReplayStateSource(samples=[_state(999.98)]),
        now_fn=clock.now,
        safety=safety,
    )
    assert log.camera_age_s == pytest.approx(0.08, abs=1e-6)
    assert log.state_age_s == pytest.approx(0.05, abs=1e-6)
    assert log.safety_reason == "ok"


def test_dry_run_reports_post_inference_ages_while_still_forcing_zero():
    # Required test 5: even in --dry-run, the logged ages must be the real post-inference
    # values (this is how a slow Jetson is diagnosed) while the published command stays zero.
    clock = _FakeClock(start=1000.05)
    log, _, _ = _run_step(
        policy=_slow_policy(clock, advance_s=2.0, action=(999.0, 999.0)),
        camera_source=ReplayCameraSource(name="front_left", frames=[_frame(1000.00)]),
        state_source=ReplayStateSource(samples=[_state(1000.02)]),
        now_fn=clock.now,
        dry_run=True,
    )
    assert log.raw_v == pytest.approx(999.0)
    assert log.safe_v == 0.0 and log.safe_omega == 0.0
    assert log.safety_reason == "emergency_stop"
    assert log.camera_age_s == pytest.approx(2.05, abs=1e-6)
    assert log.state_age_s == pytest.approx(2.03, abs=1e-6)
    assert log.observation_to_command_age_s == pytest.approx(2.05, abs=1e-6)


def test_observation_to_command_age_s_is_in_csv_fields_and_written(tmp_path):
    # Required test 6.
    assert "observation_to_command_age_s" in rrv.CSV_FIELDS
    handle, writer = rrv.open_csv_logger(tmp_path / "log.csv")
    log, _, _ = _run_step()
    rrv.write_csv_row(writer, log)
    handle.close()
    import csv as csv_module

    with (tmp_path / "log.csv").open(newline="", encoding="utf-8") as f:
        reader = csv_module.DictReader(f)
        rows = list(reader)
    assert "observation_to_command_age_s" in reader.fieldnames
    assert rows[0]["observation_to_command_age_s"] != ""


def test_format_console_line_includes_observation_to_command_age():
    # Required test 7.
    log, _, _ = _run_step()
    line = rrv.format_console_line(log)
    assert "obs_to_cmd_age=" in line


def test_run_loop_emergency_stop_on_exception_with_slow_fake_policy():
    # Required test 8 (re-confirmed against this change specifically): Ctrl-C/exception
    # shutdown must still publish an emergency stop even with the new post-inference timing.
    import torch

    class ExplodingSlowPolicy(FakePolicy):
        def predict_action_chunk(self, batch, noise=None):
            raise RuntimeError("model exploded mid-inference")

    safety = FakeSafetyNode(SAFETY_CONFIG)
    with pytest.raises(RuntimeError, match="model exploded mid-inference"):
        rrv.run_loop(
            camera_source=ReplayCameraSource(name="front_left", frames=[_frame(0.0)] * 5),
            state_source=ReplayStateSource(samples=[_state(0.0)] * 5),
            policy=ExplodingSlowPolicy(), preprocessor=identity_preprocessor, postprocessor=identity_postprocessor,
            device=torch.device("cpu"), instruction_holder=rrv.InstructionHolder("go"),
            state_field_order=STATE_ORDER, safety=safety, deadman_source=None, dry_run=False,
            noise_mode="fixed", noise_seed=42, rate_hz=1000.0, max_steps=None, console_log_interval=0,
            now_fn=lambda: 0.0, sleep_fn=lambda s: None,
        )
    assert safety.published[-1].reason == "emergency_stop"


# =============================================================================
# Receding-horizon action execution (Part 1-20 of the temporal-execution
# task). SmolVLA remains the sole source of [v, omega] throughout -- nothing
# here computes steering; these tests only exercise sequencing, staleness,
# instruction/deadman invalidation, and the gain/deadband/EMA pipeline.
#
# run_receding_horizon_control_step is driven directly with a REAL
# InferenceWorker whose process_one() is called synchronously, exactly when
# the test wants an inference to "complete" -- deterministic, no real-thread
# timing races. A small number of end-to-end tests at the bottom exercise
# run_loop_receding_horizon with the real background thread, bounded to a
# handful of fast steps.
# =============================================================================


def _chunk_fn_for(pairs):
    def _fn(batch, noise):
        import torch

        chunk = torch.zeros((1, len(pairs), 2))
        for i, (v, omega) in enumerate(pairs):
            chunk[0, i, 0] = v
            chunk[0, i, 1] = omega
        return chunk

    return _fn


def _alternating_chunk_fn(variants):
    calls = {"n": 0}

    def _fn(batch, noise):
        pairs = variants[min(calls["n"], len(variants) - 1)]
        calls["n"] += 1
        return _chunk_fn_for(pairs)(batch, noise)

    return _fn


def _make_worker(policy, *, horizon=3, now_fn=lambda: 100.05):
    import torch

    return rrv.InferenceWorker(rrv.build_inference_fn(
        policy=policy, preprocessor=identity_preprocessor, postprocessor=identity_postprocessor,
        device=torch.device("cpu"), noise_mode="fixed", noise_seed=42, precision="fp32",
        horizon=horizon, now_fn=now_fn, chunk_generation_counter=[0],
    ))


def _rh_step(*, step, worker, executor_state, ema_state, instruction_holder, last_instr_gen,
             last_frame, last_state, safety, deadman_enabled=True, dry_run=False, now=100.05, max_plan_age_s=0.5,
             linear_gain=1.0, angular_gain=1.0, linear_deadband=0.0, angular_deadband=0.0, ema_alpha=1.0,
             horizon=3, camera_source=None, state_source=None, plan_generation=0):
    # `safety` is REQUIRED (no internal construction) -- the SAME instance must be threaded
    # across every tick within one test, exactly like the real run_loop_receding_horizon loop
    # (a fresh FakeSafetyNode per tick would reset its camera/state-timestamp watchdog state
    # every call, which is not representative of the real control loop and was caught, while
    # writing these tests, masking a staleness-related assertion). `plan_generation` must be
    # threaded the same way (it is bumped internally on deadman release/instruction change).
    camera_source = camera_source if camera_source is not None else ReplayCameraSource(name="front_left", frames=[])
    state_source = state_source if state_source is not None else ReplayStateSource(samples=[])
    return rrv.run_receding_horizon_control_step(
        step_index=step, camera_source=camera_source, state_source=state_source,
        state_field_order=STATE_ORDER, safety=safety, deadman_enabled=deadman_enabled,
        dry_run=dry_run, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instruction_generation=last_instr_gen,
        plan_generation=plan_generation, last_frame=last_frame, last_state=last_state,
        max_plan_age_s=max_plan_age_s, linear_gain=linear_gain, angular_gain=angular_gain,
        linear_deadband=linear_deadband, angular_deadband=angular_deadband, ema_alpha=ema_alpha,
        horizon=horizon, now_fn=lambda: now, wall_time_fn=lambda: now,
    )


def test_receding_horizon_consumes_three_actions_in_order_then_underruns():
    policy = FakePolicy(chunk_fn=_chunk_fn_for([(0.1, 0.0), (0.2, 0.1), (0.3, 0.2)]))
    worker = _make_worker(policy)
    camera_source = ReplayCameraSource(name="front_left", frames=[_frame(100.0)])
    state_source = ReplayStateSource(samples=[_state(100.0)])
    executor_state = rrv.ExecutorState()
    ema_state = rrv.EmaState()
    instruction_holder = rrv.InstructionHolder("go")
    safety = FakeSafetyNode(SAFETY_CONFIG)
    last_frame = last_state = None
    last_instr_gen = -1
    plan_generation = 0
    results = []
    for step in range(5):
        log, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
            step=step, worker=worker, executor_state=executor_state, ema_state=ema_state,
            instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
            last_frame=last_frame, last_state=last_state, plan_generation=plan_generation,
            camera_source=camera_source if step == 0 else ReplayCameraSource(name="front_left", frames=[]),
            state_source=state_source if step == 0 else ReplayStateSource(samples=[]),
        )
        results.append(log)
        if step == 0:
            worker.process_one()  # complete the one submission -- available starting next tick
    # tick0: no plan yet; ticks1-3: a0,a1,a2 in order; tick4: buffer underrun.
    assert results[0].buffer_empty is True and results[0].raw_v == 0.0
    expected = [(0.1, 0.0), (0.2, 0.1), (0.3, 0.2)]
    for result, (exp_v, exp_omega) in zip(results[1:4], expected):
        assert result.raw_v == pytest.approx(exp_v)
        assert result.raw_omega == pytest.approx(exp_omega)
    assert results[4].buffer_empty is True and results[4].raw_v == 0.0 and results[4].raw_omega == 0.0
    assert results[2].action_index == 1
    assert results[1].horizon_actions == 3


def test_receding_horizon_new_chunk_preempts_remaining_old_actions():
    policy = FakePolicy(chunk_fn=_alternating_chunk_fn([
        [(0.1, 0.0), (0.2, 0.1), (0.3, 0.2)],
        [(9.0, 9.0), (9.1, 9.1), (9.2, 9.2)],
    ]))
    worker = _make_worker(policy)
    camera_source = ReplayCameraSource(name="front_left", frames=[_frame(100.0)])
    state_source = ReplayStateSource(samples=[_state(100.0)])
    executor_state = rrv.ExecutorState()
    ema_state = rrv.EmaState()
    instruction_holder = rrv.InstructionHolder("go")
    safety = FakeSafetyNode(SAFETY_CONFIG)
    last_frame = last_state = None
    last_instr_gen = -1
    plan_generation = 0

    # tick0: submit #1, not processed.
    log0, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=0, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, camera_source=camera_source, state_source=state_source,
        plan_generation=plan_generation,
    )
    worker.process_one()  # produces plan A (variant 0)

    # tick1: adopts plan A, consumes a0=(0.1,0.0); resubmits #2.
    log1, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=1, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    assert (log1.raw_v, log1.raw_omega) == pytest.approx((0.1, 0.0))
    worker.process_one()  # produces plan B (variant 1)

    # tick2: plan B REPLACES plan A's remaining actions -- jumps to plan B's a0, never plan A's a1.
    log2, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=2, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    assert (log2.raw_v, log2.raw_omega) == pytest.approx((9.0, 9.0))
    assert log2.chunk_generation == 2


def test_receding_horizon_stale_plan_produces_zero():
    policy = FakePolicy(chunk_fn=_chunk_fn_for([(0.5, 0.5), (0.5, 0.5)]))
    worker = _make_worker(policy, horizon=2, now_fn=lambda: 100.05)
    camera_source = ReplayCameraSource(name="front_left", frames=[_frame(100.0)])
    state_source = ReplayStateSource(samples=[_state(100.0)])
    executor_state = rrv.ExecutorState()
    ema_state = rrv.EmaState()
    instruction_holder = rrv.InstructionHolder("go")
    # A deliberately LOOSE command_timeout (5s) so the real camera/state watchdog does NOT
    # itself complain at the 1s gap used below -- isolating that it is the SEPARATE,
    # stricter --max-plan-age check (0.5s) that forces zero here, not the existing watchdog.
    safety = FakeSafetyNode(SafetyWrapperConfig(max_linear_velocity=1.0, max_angular_velocity=1.0, command_timeout_s=5.0))

    log0, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=0, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=-1, safety=safety,
        last_frame=None, last_state=None, camera_source=camera_source, state_source=state_source, now=100.0,
        horizon=2,
    )
    worker.process_one()

    # A full second later -- the plan's observation_timestamp (100.0) is now far stale
    # relative to --max-plan-age 0.5, even though the real camera/state watchdog (same
    # `safety` instance, loose 5s timeout) would NOT itself complain -- confirming plan-age
    # staleness is a genuinely separate check, not a duplicate of the existing watchdog.
    log1, *_ = _rh_step(
        step=1, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
        now=101.0, max_plan_age_s=0.5, horizon=2,
    )
    assert (log1.raw_v, log1.raw_omega) == (0.0, 0.0)
    assert log1.safety_reason == "ok"  # the SafetyWrapper is fine with a deliberate (0,0) command
    assert log1.plan_age_s == pytest.approx(1.0)
    assert log1.action_index == 0  # nothing was ever consumed -- it went stale before being used


def test_receding_horizon_instruction_change_invalidates_old_chunk():
    policy = FakePolicy(chunk_fn=_chunk_fn_for([(0.7, 0.7), (0.7, 0.7), (0.7, 0.7)]))
    worker = _make_worker(policy)
    camera_source = ReplayCameraSource(name="front_left", frames=[_frame(100.0)])
    state_source = ReplayStateSource(samples=[_state(100.0)])
    executor_state = rrv.ExecutorState()
    ema_state = rrv.EmaState()
    instruction_holder = rrv.InstructionHolder("drive to the red shoe")
    safety = FakeSafetyNode(SAFETY_CONFIG)

    log0, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=0, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=-1, safety=safety,
        last_frame=None, last_state=None, camera_source=camera_source, state_source=state_source,
    )
    worker.process_one()

    instruction_holder.set("drive to the blue can")  # bumps the generation
    log1, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=1, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    # The plan predicted under the OLD instruction must never execute under the new one.
    assert (log1.raw_v, log1.raw_omega) == (0.0, 0.0)
    assert log1.instruction == "drive to the blue can"


def test_receding_horizon_deadman_release_clears_execution_state():
    policy = FakePolicy(chunk_fn=_chunk_fn_for([(0.8, 0.8), (0.8, 0.8), (0.8, 0.8)]))
    worker = _make_worker(policy)
    camera_source = ReplayCameraSource(name="front_left", frames=[_frame(100.0)])
    state_source = ReplayStateSource(samples=[_state(100.0)])
    executor_state = rrv.ExecutorState()
    ema_state = rrv.EmaState()
    instruction_holder = rrv.InstructionHolder("go")
    safety = FakeSafetyNode(SAFETY_CONFIG)

    log0, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=0, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=-1, safety=safety,
        last_frame=None, last_state=None, camera_source=camera_source, state_source=state_source,
    )
    worker.process_one()
    log1, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=1, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    assert (log1.raw_v, log1.raw_omega) == pytest.approx((0.8, 0.8))  # a0 consumed, 2 actions remain in the buffer

    # Release the deadman -- even though 2 actions remain buffered, they must never execute.
    log2, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=2, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, deadman_enabled=False, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    assert (log2.raw_v, log2.raw_omega) == (0.0, 0.0)
    assert log2.safe_v == 0.0 and log2.safe_omega == 0.0

    # Re-engage the deadman immediately after -- must require a FRESH plan, not resume the
    # old one's remaining a1/a2.
    log3, *_ = _rh_step(
        step=3, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, deadman_enabled=True, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    assert (log3.raw_v, log3.raw_omega) == (0.0, 0.0)


# =============================================================================
# Deadman re-arm bugfix: a plan adopted/completed around a release must never
# become executable, even if the underlying inference call started before
# release and only finishes during release or after re-engagement. See
# docs/vla.md's "Bugfix: receding-horizon deadman re-arm semantics" section.
# =============================================================================


def test_receding_horizon_release_discards_an_already_completed_plan():
    """A: plan available -> deadman released -> plan discarded."""
    policy = FakePolicy(chunk_fn=_chunk_fn_for([(0.8, 0.8), (0.8, 0.8), (0.8, 0.8)]))
    worker = _make_worker(policy)
    camera_source = ReplayCameraSource(name="front_left", frames=[_frame(100.0)])
    state_source = ReplayStateSource(samples=[_state(100.0)])
    executor_state = rrv.ExecutorState()
    ema_state = rrv.EmaState()
    instruction_holder = rrv.InstructionHolder("go")
    safety = FakeSafetyNode(SAFETY_CONFIG)

    # tick0: submit, then complete it -- a plan P is sitting ready, unconsumed.
    log0, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=0, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=-1, safety=safety,
        last_frame=None, last_state=None, camera_source=camera_source, state_source=state_source,
    )
    worker.process_one()
    assert worker.has_pending_observation() is False

    # tick1: release the deadman BEFORE ever adopting plan P.
    log1, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=1, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, deadman_enabled=False, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    assert (log1.raw_v, log1.raw_omega) == (0.0, 0.0)

    # tick2: re-engage immediately. Plan P was discarded at tick1 -- it must never surface,
    # even though no NEW plan has completed yet.
    log2, *_ = _rh_step(
        step=2, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, deadman_enabled=True, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    assert (log2.raw_v, log2.raw_omega) == (0.0, 0.0)


def test_receding_horizon_inference_completing_during_release_is_discarded():
    """B: inference completes WHILE deadman released -> result discarded."""
    policy = FakePolicy(chunk_fn=_chunk_fn_for([(0.8, 0.8), (0.8, 0.8), (0.8, 0.8)]))
    worker = _make_worker(policy)
    camera_source = ReplayCameraSource(name="front_left", frames=[_frame(100.0)])
    state_source = ReplayStateSource(samples=[_state(100.0)])
    executor_state = rrv.ExecutorState()
    ema_state = rrv.EmaState()
    instruction_holder = rrv.InstructionHolder("go")
    safety = FakeSafetyNode(SAFETY_CONFIG)

    # tick0: submit while engaged -- NOT processed yet (simulates inference still in flight).
    log0, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=0, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=-1, safety=safety,
        last_frame=None, last_state=None, camera_source=camera_source, state_source=state_source,
    )

    # tick1: release the deadman -- the in-flight call (started before release) is still
    # running in the background; nothing is submitted/adopted this tick.
    log1, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=1, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, deadman_enabled=False, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    assert (log1.raw_v, log1.raw_omega) == (0.0, 0.0)

    # Simulate the pre-release inference call finishing NOW, mid-release.
    worker.process_one()
    assert worker.has_pending_observation() is False

    # tick2: still released -- the just-completed plan must be discarded, not merely ignored.
    log2, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=2, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, deadman_enabled=False, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    assert (log2.raw_v, log2.raw_omega) == (0.0, 0.0)

    # tick3: re-engage. The discarded plan must never appear, even now.
    log3, *_ = _rh_step(
        step=3, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, deadman_enabled=True, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    assert (log3.raw_v, log3.raw_omega) == (0.0, 0.0)


def test_receding_horizon_rearm_requires_fresh_post_reengage_plan():
    """C: deadman re-engaged -> zero until a NEW post-reengage inference completes."""
    policy = FakePolicy(chunk_fn=_chunk_fn_for([(0.8, 0.8), (0.8, 0.8), (0.8, 0.8)]))
    worker = _make_worker(policy)
    camera_source = ReplayCameraSource(name="front_left", frames=[_frame(100.0)])
    state_source = ReplayStateSource(samples=[_state(100.0)])
    executor_state = rrv.ExecutorState()
    ema_state = rrv.EmaState()
    instruction_holder = rrv.InstructionHolder("go")
    safety = FakeSafetyNode(SAFETY_CONFIG)

    log0, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=0, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=-1, safety=safety,
        last_frame=None, last_state=None, camera_source=camera_source, state_source=state_source,
    )

    # Release, then re-engage -- no new inference has completed yet.
    log1, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=1, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, deadman_enabled=False, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    log2, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=2, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, deadman_enabled=True, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    assert (log2.raw_v, log2.raw_omega) == (0.0, 0.0)  # re-engaged, but no fresh plan yet

    # Complete the fresh, post-reengage inference submitted at tick2.
    worker.process_one()

    log3, *_ = _rh_step(
        step=3, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, deadman_enabled=True, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    assert (log3.raw_v, log3.raw_omega) == pytest.approx((0.8, 0.8))  # now adopted -- motion resumes


def test_receding_horizon_first_post_reengage_action_is_index_zero_of_new_chunk():
    """D: the first post-reengage action must be action 0 from the NEW chunk,
    never a continuation of the old plan's action index."""
    policy = FakePolicy(chunk_fn=_alternating_chunk_fn([
        [(0.8, 0.8), (0.8, 0.8), (0.8, 0.8)],
        [(9.0, 9.0), (9.1, 9.1), (9.2, 9.2)],
    ]))
    worker = _make_worker(policy)
    camera_source = ReplayCameraSource(name="front_left", frames=[_frame(100.0)])
    state_source = ReplayStateSource(samples=[_state(100.0)])
    executor_state = rrv.ExecutorState()
    ema_state = rrv.EmaState()
    instruction_holder = rrv.InstructionHolder("go")
    safety = FakeSafetyNode(SAFETY_CONFIG)

    log0, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=0, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=-1, safety=safety,
        last_frame=None, last_state=None, camera_source=camera_source, state_source=state_source,
    )
    worker.process_one()  # plan A (variant 0) ready

    # Adopt plan A's a0 -- action_index advances to 1, two actions remain buffered.
    log1, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=1, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    assert log1.action_index == 0 and executor_state.action_index == 1

    # Release, then re-engage.
    log2, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=2, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, deadman_enabled=False, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    log3, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=3, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, deadman_enabled=True, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    worker.process_one()  # plan B (variant 1) -- the fresh, post-reengage chunk

    log4, *_ = _rh_step(
        step=4, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, deadman_enabled=True, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    # Plan B's own a0 -- never plan A's a1/a2, and never plan B at a nonzero index.
    assert (log4.raw_v, log4.raw_omega) == pytest.approx((9.0, 9.0))
    assert log4.action_index == 0


def test_receding_horizon_old_buffered_actions_never_resurface_after_rearm():
    """E: old plan a1/a2 must never execute after re-engagement, even across
    many subsequent ticks with no new plan ever completing."""
    policy = FakePolicy(chunk_fn=_chunk_fn_for([(0.8, 0.8), (0.8, 0.8), (0.8, 0.8)]))
    worker = _make_worker(policy)
    camera_source = ReplayCameraSource(name="front_left", frames=[_frame(100.0)])
    state_source = ReplayStateSource(samples=[_state(100.0)])
    executor_state = rrv.ExecutorState()
    ema_state = rrv.EmaState()
    instruction_holder = rrv.InstructionHolder("go")
    safety = FakeSafetyNode(SAFETY_CONFIG)

    log0, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=0, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=-1, safety=safety,
        last_frame=None, last_state=None, camera_source=camera_source, state_source=state_source,
    )
    worker.process_one()

    # Consume a0 -- a1=(0.8,0.8)/a2=(0.8,0.8) remain buffered (action_index=1).
    log1, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=1, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    assert executor_state.action_index == 1

    log2, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=2, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, deadman_enabled=False, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    assert executor_state.plan is None and executor_state.action_index == 0  # fully discarded

    # Many subsequent re-engaged ticks, never completing a new inference -- a1/a2 must never
    # resurface, regardless of how long the loop keeps running.
    for step in range(3, 8):
        log, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
            step=step, worker=worker, executor_state=executor_state, ema_state=ema_state,
            instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
            last_frame=last_frame, last_state=last_state, deadman_enabled=True, plan_generation=plan_generation,
            camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
        )
        assert (log.raw_v, log.raw_omega) == (0.0, 0.0)


def test_receding_horizon_dry_run_always_zero_even_with_an_available_plan():
    policy = FakePolicy(chunk_fn=_chunk_fn_for([(0.9, 0.9), (0.9, 0.9), (0.9, 0.9)]))
    worker = _make_worker(policy)
    camera_source = ReplayCameraSource(name="front_left", frames=[_frame(100.0)])
    state_source = ReplayStateSource(samples=[_state(100.0)])
    executor_state = rrv.ExecutorState()
    ema_state = rrv.EmaState()
    instruction_holder = rrv.InstructionHolder("go")
    safety = FakeSafetyNode(SAFETY_CONFIG)

    log0, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=0, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=-1, safety=safety,
        last_frame=None, last_state=None, camera_source=camera_source, state_source=state_source, dry_run=True,
    )
    worker.process_one()
    log1, *_ = _rh_step(
        step=1, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, dry_run=True, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
    )
    assert log1.raw_v == pytest.approx(0.9)  # the raw/diagnostic value is still logged
    assert log1.safe_v == 0.0 and log1.safe_omega == 0.0  # but never published as nonzero
    assert log1.safety_reason == "emergency_stop"
    assert log1.control_state == rrv.CONTROL_STATE_DRY_RUN


def test_receding_horizon_pipeline_applies_gain_and_deadband_and_logs_all_stages():
    policy = FakePolicy(chunk_fn=_chunk_fn_for([(0.01, 0.2)]))
    worker = _make_worker(policy, horizon=1)
    camera_source = ReplayCameraSource(name="front_left", frames=[_frame(100.0)])
    state_source = ReplayStateSource(samples=[_state(100.0)])
    executor_state = rrv.ExecutorState()
    ema_state = rrv.EmaState()
    instruction_holder = rrv.InstructionHolder("go")
    safety = FakeSafetyNode(SAFETY_CONFIG)

    log0, last_frame, last_state, executor_state, ema_state, last_instr_gen, plan_generation = _rh_step(
        step=0, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=-1, safety=safety,
        last_frame=None, last_state=None, camera_source=camera_source, state_source=state_source, horizon=1,
    )
    worker.process_one()
    log1, *_ = _rh_step(
        step=1, worker=worker, executor_state=executor_state, ema_state=ema_state,
        instruction_holder=instruction_holder, last_instr_gen=last_instr_gen, safety=safety,
        last_frame=last_frame, last_state=last_state, horizon=1, plan_generation=plan_generation,
        camera_source=ReplayCameraSource(name="front_left", frames=[]), state_source=ReplayStateSource(samples=[]),
        linear_gain=2.0, linear_deadband=0.015,
    )
    assert log1.raw_chunk_v == pytest.approx(0.01)
    assert log1.gained_v == pytest.approx(0.02)  # 0.01 * 2.0
    assert log1.deadband_v == pytest.approx(0.02)  # above the 0.015 threshold -- survives
    assert log1.filtered_v == pytest.approx(0.02)  # alpha=1.0 passthrough
    assert log1.gained_omega == pytest.approx(0.2)
    assert log1.deadband_omega == pytest.approx(0.2)


# =============================================================================
# CLI defaults/validation for the new flags
# =============================================================================


def test_action_execution_mode_cli_defaults_to_first_action():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8",
    ])
    assert args.action_execution_mode == rrv.ACTION_EXECUTION_MODE_FIRST_ACTION


def test_action_execution_mode_cli_accepts_receding_horizon():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8",
        "--action-execution-mode", "receding_horizon",
    ])
    assert args.action_execution_mode == rrv.ACTION_EXECUTION_MODE_RECEDING_HORIZON


def test_new_flag_defaults_preserve_current_behavior():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8",
    ])
    assert args.receding_horizon_actions == rrv.DEFAULT_RECEDING_HORIZON_ACTIONS
    assert args.max_plan_age == rrv.DEFAULT_MAX_PLAN_AGE_S
    assert args.action_ema_alpha == 1.0
    assert args.linear_command_deadband == 0.0
    assert args.angular_command_deadband == 0.0
    assert args.linear_action_gain == 1.0
    assert args.angular_action_gain == 1.0


def test_validate_args_rejects_out_of_range_receding_horizon_actions():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8",
        "--receding-horizon-actions", "99",
    ])
    assert any("receding-horizon-actions" in e for e in rrv.validate_args(args))


def test_validate_args_rejects_ema_alpha_out_of_range():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8",
        "--action-ema-alpha", "1.5",
    ])
    assert any("action-ema-alpha" in e for e in rrv.validate_args(args))


def test_validate_args_rejects_negative_deadbands():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8",
        "--linear-command-deadband", "-0.1",
    ])
    assert any("linear-command-deadband" in e for e in rrv.validate_args(args))


def test_validate_args_accepts_default_action_flags():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8",
    ])
    assert rrv.validate_args(args) == []


# =============================================================================
# End-to-end run_loop_receding_horizon with the REAL background worker thread
# -- bounded to a handful of fast steps; not asserting exact per-tick
# ordering (that is covered deterministically above), only clean start/stop.
# =============================================================================


def test_run_loop_receding_horizon_end_to_end_with_real_worker_thread():
    import torch

    policy = FakePolicy(chunk_fn=_chunk_fn_for([(0.1, 0.1), (0.1, 0.1), (0.1, 0.1)]))
    safety = FakeSafetyNode(SAFETY_CONFIG)
    code = rrv.run_loop_receding_horizon(
        camera_source=ReplayCameraSource(name="front_left", frames=[_frame(0.0)] * 50),
        state_source=ReplayStateSource(samples=[_state(0.0)] * 50),
        policy=policy, preprocessor=identity_preprocessor, postprocessor=identity_postprocessor,
        device=torch.device("cpu"), instruction_holder=rrv.InstructionHolder("go"),
        state_field_order=STATE_ORDER, safety=safety, deadman_source=None, dry_run=False,
        noise_mode="fixed", noise_seed=42, rate_hz=20.0, max_steps=8, console_log_interval=0,
        receding_horizon_actions=3, max_plan_age_s=2.0,
    )
    assert code == 0
    assert safety.published[-1].reason == "emergency_stop"  # shutdown always forces zero


def test_run_loop_receding_horizon_dry_run_end_to_end():
    import torch

    policy = FakePolicy(chunk_fn=_chunk_fn_for([(0.9, 0.9), (0.9, 0.9), (0.9, 0.9)]))
    safety = FakeSafetyNode(SAFETY_CONFIG)
    code = rrv.run_loop_receding_horizon(
        camera_source=ReplayCameraSource(name="front_left", frames=[_frame(0.0)] * 50),
        state_source=ReplayStateSource(samples=[_state(0.0)] * 50),
        policy=policy, preprocessor=identity_preprocessor, postprocessor=identity_postprocessor,
        device=torch.device("cpu"), instruction_holder=rrv.InstructionHolder("go"),
        state_field_order=STATE_ORDER, safety=safety, deadman_source=None, dry_run=True,
        noise_mode="fixed", noise_seed=42, rate_hz=20.0, max_steps=8, console_log_interval=0,
        receding_horizon_actions=3, max_plan_age_s=2.0,
    )
    assert code == 0
    assert all(r.reason == "emergency_stop" for r in safety.published)


# =============================================================================
# Telemetry server integration (Part 8/9/22/23 of the live-dashboard task) --
# a FakeTelemetryServer here, never a real socket: this file's own job is
# just "run_loop/run_loop_receding_horizon call .publish(log) once per
# iteration, and never otherwise depend on it." Socket/protocol correctness
# itself is tests/vla/test_telemetry_socket.py's job.
# =============================================================================


class FakeTelemetryServer:
    def __init__(self):
        self.published: list = []

    def publish(self, log) -> None:
        self.published.append(log)


def test_run_loop_publishes_to_telemetry_server_each_step():
    import torch

    safety = FakeSafetyNode(SAFETY_CONFIG)
    telemetry = FakeTelemetryServer()
    code = rrv.run_loop(
        camera_source=ReplayCameraSource(name="front_left", frames=[_frame(0.0)] * 5),
        state_source=ReplayStateSource(samples=[_state(0.0)] * 5),
        policy=FakePolicy(), preprocessor=identity_preprocessor, postprocessor=identity_postprocessor,
        device=torch.device("cpu"), instruction_holder=rrv.InstructionHolder("go"),
        state_field_order=STATE_ORDER, safety=safety, deadman_source=None, dry_run=False,
        noise_mode="fixed", noise_seed=42, rate_hz=1000.0, max_steps=4, console_log_interval=0,
        now_fn=lambda: 0.0, sleep_fn=lambda s: None, telemetry_server=telemetry,
    )
    assert code == 0
    assert len(telemetry.published) == 4
    assert all(isinstance(log, rrv.StepLog) for log in telemetry.published)


def test_run_loop_with_no_telemetry_server_is_unaffected():
    """telemetry_server defaults to None -- this is the existing behavior
    this feature must preserve byte-for-byte when the flag is not used."""
    import torch

    safety = FakeSafetyNode(SAFETY_CONFIG)
    code = rrv.run_loop(
        camera_source=ReplayCameraSource(name="front_left", frames=[_frame(0.0)] * 5),
        state_source=ReplayStateSource(samples=[_state(0.0)] * 5),
        policy=FakePolicy(), preprocessor=identity_preprocessor, postprocessor=identity_postprocessor,
        device=torch.device("cpu"), instruction_holder=rrv.InstructionHolder("go"),
        state_field_order=STATE_ORDER, safety=safety, deadman_source=None, dry_run=False,
        noise_mode="fixed", noise_seed=42, rate_hz=1000.0, max_steps=3, console_log_interval=0,
        now_fn=lambda: 0.0, sleep_fn=lambda s: None,
    )
    assert code == 0
    assert safety.published[-1].reason == "emergency_stop"


def test_run_loop_receding_horizon_publishes_to_telemetry_server_each_step():
    import torch

    policy = FakePolicy(chunk_fn=_chunk_fn_for([(0.1, 0.1), (0.1, 0.1), (0.1, 0.1)]))
    safety = FakeSafetyNode(SAFETY_CONFIG)
    telemetry = FakeTelemetryServer()
    code = rrv.run_loop_receding_horizon(
        camera_source=ReplayCameraSource(name="front_left", frames=[_frame(0.0)] * 50),
        state_source=ReplayStateSource(samples=[_state(0.0)] * 50),
        policy=policy, preprocessor=identity_preprocessor, postprocessor=identity_postprocessor,
        device=torch.device("cpu"), instruction_holder=rrv.InstructionHolder("go"),
        state_field_order=STATE_ORDER, safety=safety, deadman_source=None, dry_run=False,
        noise_mode="fixed", noise_seed=42, rate_hz=20.0, max_steps=6, console_log_interval=0,
        receding_horizon_actions=3, max_plan_age_s=2.0, telemetry_server=telemetry,
    )
    assert code == 0
    assert len(telemetry.published) == 6


def test_cli_telemetry_flags_default_disabled():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8",
    ])
    assert args.telemetry_server is False
    assert args.telemetry_host == rrv.DEFAULT_TELEMETRY_HOST
    assert args.telemetry_port == rrv.DEFAULT_TELEMETRY_PORT


def test_cli_telemetry_flags_accepted():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8",
        "--telemetry-server", "--telemetry-host", "0.0.0.0", "--telemetry-port", "9999",
    ])
    assert args.telemetry_server is True
    assert args.telemetry_host == "0.0.0.0"
    assert args.telemetry_port == 9999


def test_validate_args_rejects_out_of_range_telemetry_port_only_when_enabled():
    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8",
        "--telemetry-port", "0",
    ])
    assert rrv.validate_args(args) == []  # telemetry disabled -- an unused bad port is not an error

    args, _ = rrv.parse_args([
        "--checkpoint", "x", "--instruction", "go",
        "--max-linear-velocity", "0.3", "--max-angular-velocity", "0.8",
        "--telemetry-server", "--telemetry-port", "0",
    ])
    assert any("telemetry-port" in e for e in rrv.validate_args(args))


def test_build_startup_banner_reports_telemetry_disabled_by_default():
    banner = rrv.build_startup_banner(
        checkpoint="ckpt", device_name="cpu", chunk_size=10, n_action_steps=10, num_steps=10,
        camera_topic="/camera", state_fields=STATE_ORDER, instruction="go", require_deadman=False,
        max_linear_velocity=0.3, max_angular_velocity=0.8, command_timeout_s=0.5, dry_run=False,
    )
    assert "dashboard server: disabled" in banner


def test_build_startup_banner_reports_telemetry_enabled_with_host_port():
    banner = rrv.build_startup_banner(
        checkpoint="ckpt", device_name="cpu", chunk_size=10, n_action_steps=10, num_steps=10,
        camera_topic="/camera", state_fields=STATE_ORDER, instruction="go", require_deadman=False,
        max_linear_velocity=0.3, max_angular_velocity=0.8, command_timeout_s=0.5, dry_run=False,
        telemetry_enabled=True, telemetry_host="0.0.0.0", telemetry_port=8765,
    )
    assert "dashboard server: listening on 0.0.0.0:8765" in banner
    assert "WARNING" in banner  # 0.0.0.0 is explicitly called out, never a silent wide-open bind


def test_build_startup_banner_no_warning_for_localhost_telemetry():
    banner = rrv.build_startup_banner(
        checkpoint="ckpt", device_name="cpu", chunk_size=10, n_action_steps=10, num_steps=10,
        camera_topic="/camera", state_fields=STATE_ORDER, instruction="go", require_deadman=False,
        max_linear_velocity=0.3, max_angular_velocity=0.8, command_timeout_s=0.5, dry_run=False,
        telemetry_enabled=True, telemetry_host="127.0.0.1", telemetry_port=8765,
    )
    assert "dashboard server: listening on 127.0.0.1:8765" in banner
    assert "WARNING" not in banner
