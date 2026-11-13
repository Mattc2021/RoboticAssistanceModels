"""Live closed-loop SmolVLA runner for the physical rover.

Loads a trained checkpoint, reads the live front_left camera + ODrive state
over ROS2, runs ONE inference step at a time (observe -> infer -> execute
first action -> observe again -- never the whole predicted chunk open-loop),
passes the result through the existing safety wrapper
(src/vla/deployment.py), and publishes ONLY to /cmd_vel_vla. Never publishes
to /cmd_vel or /cmd_vel_joy, never edits twist_mux, never enables autonomous
motion by itself -- starting this script does not make the rover move
unless a human has also wired /cmd_vel_vla into twist_mux at a priority
below the joystick.

This module must NOT modify training behavior: it only imports
reload_policy_for_inference (inference-only loading) and never touches
src/vla/training.py.

Reuses, rather than reimplements:
    vla.policy.reload_policy_for_inference    -- checkpoint loading
    vla.teleop.config.load_teleop_config       -- ODrive/camera ROS2 topics
    vla.teleop.ros2_sources.{Ros2CameraSource, Ros2OdriveTelemetrySource,
                             VlaSafetyNode, JoyMapping, joy_to_fields}
    vla.deployment.SafetyWrapperConfig         -- the safety decision logic
    vla.evaluation.generate_fixed_noise        -- reproducible noise
    vla.inference.inference_context            -- optional FP16 autocast around
                                                   predict_action_chunk() only --
                                                   never policy.half(), never a
                                                   second FP16 implementation
    vla.inference.compile_policy_for_inference -- optional torch.compile of
                                                   VLAFlowMatching.denoise_step,
                                                   the SAME helper the Jetson
                                                   benchmark uses -- no second
                                                   compilation implementation
    VlaSafetyNode.evaluate_model_health        -- side-effect-free, DEADMAN-
                                                   INDEPENDENT health check
                                                   (finite + freshness only),
                                                   used ONLY to decide whether
                                                   a compile-warmup call counts
                                                   toward arming; never a
                                                   second/divergent freshness
                                                   implementation. Actual
                                                   motion publication always
                                                   goes through
                                                   publish_model_output, which
                                                   always enforces deadman.
    vla.deployment.REASON_OK                   -- the warmup health check
                                                   compares against this
                                                   constant, never a hardcoded
                                                   "ok" string
    vla.recipe.load_training_recipe            -- chunk_size/n_action_steps/
                                                   inference_num_steps + the
                                                   input/output contract path
    vla.lerobot_adapter.{IMAGE_KEY, STATE_KEY} -- the REAL LeRobot feature
                                                   keys a trained checkpoint
                                                   actually expects

Note on the live batch's image key: the written dataset (see
src/vla/lerobot_writer.py's IMAGE_KEY) stores the single front camera under
the LeRobot feature key "observation.images.front", NOT
"observation.images.front_left" -- confirmed against a real checkpoint's
config.json (input_features) and with a real end-to-end smoke test against
a real trained checkpoint before this file was written. This runner uses
the real key, not a guessed one.

Usage (dry run, the first mode to actually run on the Jetson):
    python scripts/run_rover_vla.py \\
        --checkpoint outputs/vla/training/<run>/checkpoint_step_17500 \\
        --instruction "find the red shoe" \\
        --max-linear-velocity 0.3 --max-angular-velocity 0.8 \\
        --dry-run

Usage (supervised live, deadman required -- see docs/vla.md's deployment
section for the full required sequence before this is safe to run):
    python scripts/run_rover_vla.py \\
        --checkpoint outputs/vla/training/<run>/checkpoint_step_17500 \\
        --instruction "find the red shoe" \\
        --max-linear-velocity 0.3 --max-angular-velocity 0.8 \\
        --require-deadman --deadman-button-index 5

Usage (compiled, supervised live -- --compile + non-dry-run REQUIRES
--require-deadman; compilation/warmup runs under forced-zero output and
only arms after --compile-warmup-calls consecutive healthy calls, see the
compile-warmup/arming state machine below):
    python scripts/run_rover_vla.py \\
        --checkpoint outputs/vla/training/<run>/checkpoint_step_17500 \\
        --instruction "find the red shoe" \\
        --max-linear-velocity 0.3 --max-angular-velocity 0.8 \\
        --precision fp16 --compile --compile-mode reduce-overhead \\
        --compile-warmup-calls 5 --require-deadman --deadman-button-index 5
"""
from __future__ import annotations

import argparse
import csv
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla.config import load_vla_config  # noqa: E402
from vla.deployment import REASON_OK, SafetyWrapperConfig  # noqa: E402
from vla.evaluation import generate_fixed_noise  # noqa: E402
from vla.inference import SUPPORTED_COMPILE_MODES, SUPPORTED_PRECISIONS, compile_policy_for_inference, inference_context  # noqa: E402
from vla.lerobot_adapter import IMAGE_KEY, STATE_KEY  # noqa: E402
from vla.policy import reload_policy_for_inference  # noqa: E402
from vla.recipe import DEFAULT_RECIPE_PATH, TrainingRecipe, load_training_recipe  # noqa: E402
from vla.teleop.config import load_teleop_config  # noqa: E402
from vla.teleop.ros2_sources import JoyMapping, joy_to_fields  # noqa: E402

DEFAULT_CAMERA_TOPIC = "/camera/left/image_raw"
DEFAULT_TELEOP_CONFIG = ROOT / "configs" / "teleop_collection.ros2_rover.yaml"
DEADMAN_THRESHOLD_DEFAULT = 0.5
CMD_VEL_VLA_TOPIC = "/cmd_vel_vla"
DEFAULT_COMPILE_WARMUP_CALLS = 5

# Compile-warmup/arming state machine (STARTING -> WAITING_FOR_INPUTS -> COMPILING/
# WARMING_UP -> READY -> ARMED). "waiting_for_inputs"/"compile_warmup"/"armed"/"dry_run"
# are the only values CONTROL_STATE ever takes -- a plain diagnostic label; the actual
# safety behavior (what gets published) is driven by separate boolean logic in
# run_control_step, never by this string.
CONTROL_STATE_WAITING_FOR_INPUTS = "waiting_for_inputs"
CONTROL_STATE_COMPILE_WARMUP = "compile_warmup"
CONTROL_STATE_ARMED = "armed"
CONTROL_STATE_DRY_RUN = "dry_run"


# =============================================================================
# Pure / testable helpers -- no ROS2, no GPU required
# =============================================================================


def validate_args(args: argparse.Namespace) -> list[str]:
    """Config errors as plain strings (empty = ok). Never raises -- the
    caller decides whether/how to exit. Part 11's "fail safe, keep output
    zero, print a clear reason" starts here: if --require-deadman is set
    without a configured button index, this is caught BEFORE the control
    loop ever starts, rather than silently running with a deadman that can
    never be satisfied."""
    errors = []
    if args.require_deadman and args.deadman_button_index is None:
        errors.append(
            "--require-deadman was set but --deadman-button-index was not provided -- "
            "refusing to guess a controller button index (no hardcoded Xbox/PS mapping)"
        )
    if args.rate_hz <= 0:
        errors.append(f"--rate-hz must be > 0, got {args.rate_hz}")
    if args.max_steps is not None and args.max_steps < 0:
        errors.append(f"--max-steps must be >= 0, got {args.max_steps}")
    if args.precision == "fp16" and args.device != "cuda":
        errors.append("--precision fp16 requires --device cuda (fp16 autocast is not supported on CPU)")
    if args.compile and not args.dry_run and not args.require_deadman:
        errors.append(
            "Compiled live motion requires --require-deadman. Compilation/warmup completes under "
            "forced-zero output before arming -- --compile + non-dry-run without --require-deadman "
            "would mean the runner could reach ARMED and publish real motion with no deadman gate at "
            "all, which is never allowed. Either add --require-deadman (with --deadman-button-index), "
            "or run with --dry-run (warmup still runs under permanently forced-zero output, for "
            "diagnostics only)."
        )
    if args.compile_warmup_calls < 1:
        errors.append(f"--compile-warmup-calls must be >= 1, got {args.compile_warmup_calls}")
    return errors


def validate_checkpoint_horizon(policy_config, recipe: TrainingRecipe) -> None:
    """Fails clearly (never silently continues) when the checkpoint's own
    saved action horizon doesn't match the recipe this runner was told to
    use -- a mismatched chunk_size/n_action_steps is exactly the kind of
    silent-corruption bug the project has already hit once (Day 3's
    assume_sorted lesson, restated at full scale here)."""
    if policy_config.chunk_size != recipe.chunk_size or policy_config.n_action_steps != recipe.n_action_steps:
        raise ValueError(
            f"Checkpoint horizon mismatch: checkpoint has chunk_size={policy_config.chunk_size}, "
            f"n_action_steps={policy_config.n_action_steps}, but recipe {recipe.source_path} expects "
            f"chunk_size={recipe.chunk_size}, n_action_steps={recipe.n_action_steps}. Refusing to run."
        )


def validate_checkpoint_contract(policy_config, *, expected_image_key: str, expected_state_key: str) -> None:
    """Confirms the checkpoint's OWN declared input_features (real,
    introspectable metadata saved in config.json -- not an assumption) match
    exactly the schema 3.0 single-camera [state] contract this runner
    builds its live batch for. Catches, for example, accidentally pointing
    this script at a checkpoint trained with front_right, x/y/yaw, or a
    different action schema -- never silently feeds a checkpoint inputs it
    was never trained on."""
    input_keys = set(getattr(policy_config, "input_features", {}) or {})
    expected = {expected_image_key, expected_state_key}
    unexpected = input_keys - expected
    missing = expected - input_keys
    if unexpected or missing:
        raise ValueError(
            f"Checkpoint input contract mismatch: expected exactly {sorted(expected)}, got "
            f"{sorted(input_keys)} (unexpected={sorted(unexpected)}, missing={sorted(missing)}). "
            "This checkpoint was not trained on the schema 3.0 single-camera+state contract this "
            "runner assumes -- refusing to guess at extra/missing model inputs."
        )


def image_to_chw_float_tensor(image_hwc_uint8):
    """H x W x 3 uint8 RGB -> 3 x H x W float32 in [0, 1], the same layout
    LeRobotDataset's own image loading produces (verified against a real
    trained checkpoint in a one-off smoke test before this file was
    written) -- no resize here; the policy's own preprocessor pipeline
    already handles that, exactly as it does for training/offline eval."""
    import numpy as np
    import torch

    array = np.ascontiguousarray(image_hwc_uint8)
    return torch.from_numpy(array).permute(2, 0, 1).float() / 255.0


def extract_state_values(fields: dict, order: tuple[str, ...]) -> list[float]:
    """Looks up each field in `order` BY NAME, never by dict iteration
    position -- a StateSample's `fields` dict is not guaranteed to iterate
    in the schema's declared order."""
    missing = [f for f in order if f not in fields]
    if missing:
        raise ValueError(f"state sample is missing required fields {missing}; has {sorted(fields)}")
    return [float(fields[f]) for f in order]


def build_live_batch(image_hwc_uint8, state_values: list[float], instruction: str) -> dict:
    """CPU batch, batch dimension 1, using the REAL LeRobot feature keys
    (IMAGE_KEY/STATE_KEY from vla.lerobot_adapter) a trained checkpoint
    actually expects -- never invented alternate feature names."""
    import torch

    image_tensor = image_to_chw_float_tensor(image_hwc_uint8).unsqueeze(0)
    state_tensor = torch.tensor(state_values, dtype=torch.float32).unsqueeze(0)
    return {IMAGE_KEY: image_tensor, STATE_KEY: state_tensor, "task": [instruction]}


def move_batch_to_device(batch: dict, device) -> dict:
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}


def select_first_action(action_chunk):
    """Part 8 requirement 6: select ONLY the first action -- never execute
    the whole predicted chunk open-loop."""
    return action_chunk[:, 0, :]


def extract_action_scalars(action_tensor) -> tuple[float, float]:
    values = action_tensor.detach().cpu().numpy()[0]
    return float(values[0]), float(values[1])


def deadman_enabled_from_joy_fields(fields: dict, threshold: float = DEADMAN_THRESHOLD_DEFAULT) -> bool:
    return float(fields.get("rb_deadman", 0.0)) >= threshold


def read_latest_deadman(bridge, key: str, mapping: JoyMapping, threshold: float = DEADMAN_THRESHOLD_DEFAULT) -> bool:
    """No cached Joy message yet (or deadman never configured) -> fail
    safe: deadman reads as released, never as pressed."""
    entry = bridge.latest(key)
    if entry is None:
        return False
    return deadman_enabled_from_joy_fields(joy_to_fields(entry.value, mapping), threshold)


@dataclass
class StepLog:
    step: int
    timestamp: float
    instruction: str
    raw_v: Optional[float]
    raw_omega: Optional[float]
    safe_v: float
    safe_omega: float
    safety_reason: str
    inference_latency_ms: Optional[float]
    left_velocity_turns_s: Optional[float]
    right_velocity_turns_s: Optional[float]
    camera_age_s: Optional[float]
    state_age_s: Optional[float]
    # Diagnostic only (Part 3) -- age of the OLDEST required input (camera or state) as of
    # the post-inference safety decision point. Never used as a separate safety rule; the
    # camera/state watchdog in vla.deployment.compute_safe_twist already covers staleness.
    observation_to_command_age_s: Optional[float]
    deadman_enabled: bool
    # Compile-warmup/arming state (see CONTROL_STATE_* above) -- diagnostic labels plus the
    # consecutive-healthy-call counter threaded between run_control_step calls via this field
    # (functional style, same pattern as last_frame/last_state -- see run_control_step).
    control_state: str
    warmup_good_count: int
    warmup_required_count: int


CSV_FIELDS = (
    "timestamp", "instruction", "raw_v", "raw_omega", "safe_v", "safe_omega", "safety_reason",
    "inference_latency_ms", "left_velocity_turns_s", "right_velocity_turns_s",
    "camera_age_s", "state_age_s", "observation_to_command_age_s", "deadman_enabled",
    "control_state", "warmup_good_count", "warmup_required_count",
)


def run_control_step(
    *, step_index: int, camera_source, state_source, policy, preprocessor, postprocessor, device,
    instruction: str, state_field_order: tuple[str, ...], safety, deadman_enabled: bool, dry_run: bool,
    noise_mode: str, noise_seed: int, last_frame, last_state,
    now_fn: Callable[[], float] = time.monotonic, wall_time_fn: Callable[[], float] = time.time,
    precision: str = "fp32", compile_enabled: bool = False, warmup_good_count: int = 0,
    warmup_required_count: int = DEFAULT_COMPILE_WARMUP_CALLS,
) -> tuple[StepLog, object, object]:
    """One observe -> infer -> execute-first-action iteration (Part 8).

    `last_frame`/`last_state` are the caller's held state from the previous
    iteration (functional style -- this function never hides mutable state
    of its own, which is what makes it directly unit-testable). A fresh
    camera_source.read()/state_source.read() ("latest, not-yet-consumed"
    semantics, same as teleop collection) updates them and notifies the
    safety wrapper's watchdog; a None read reuses whatever was last seen for
    inference purposes while leaving the watchdog's last-known-good
    timestamp untouched, so a camera/state source that stops publishing is
    caught by the EXISTING staleness logic in vla.deployment.compute_safe_twist
    rather than a second, parallel staleness check here.

    Two separate clocks, on purpose: `now_fn` (default `time.monotonic`) is
    the ONLY clock compared against camera/state timestamps -- those come
    from vla.teleop.ros2_sources.Ros2TeleopBridge's receipt callback, which
    stamps every sample with `time.monotonic()`, never wall-clock time.
    Comparing a `time.time()` "now" against a `time.monotonic()` sample
    timestamp produces a meaningless ~epoch-sized age (this was a real,
    previously shipped bug -- see CLAUDE.md). `wall_time_fn` (default
    `time.time`) is used ONLY for StepLog.timestamp, the human-readable/
    CSV-logged field -- it never participates in any age or watchdog
    comparison.

    `now_fn()` is called for the watchdog/safety-relevant `now` AFTER
    inference (predict_action_chunk + postprocessing), not before (a second
    real, previously shipped bug -- see CLAUDE.md): capturing `now` before a
    multi-second inference call and then reusing it for both the logged
    camera/state age AND the `now` passed to `safety.publish_model_output()`
    would let a frame that was fresh when inference STARTED still be
    published as "fresh" after inference spent seconds running -- exactly
    the gap the stale-data watchdog exists to catch.

    `precision` ("fp32" default, or "fp16") wraps ONLY the
    predict_action_chunk() call in vla.inference.inference_context --
    fp32 is a true no-op, and fp16 never mutates the policy's own
    parameter dtype (no policy.half()), so the SAME checkpoint weights run
    under either mode. Does not change the post-inference-timing fix
    above in any way: `now_fn()` is still called after this block.

    `compile_enabled`/`warmup_good_count`/`warmup_required_count` implement the
    compile-warmup/arming state machine. When `compile_enabled` is False, behavior is
    BYTE-FOR-BYTE identical to before this feature existed -- the warmup counter is
    never consulted. When True: before ARMED (warmup_good_count < warmup_required_count),
    the ACTUAL published command is always the unconditional
    `safety.publish_emergency_stop()` -- `safety.publish_model_output()` is never called
    pre-arming, so no real (even momentarily nonzero) command can reach /cmd_vel_vla.

    Whether a call counts toward arming is decided by `safety.evaluate_model_health()`
    (reason == REASON_OK) -- a DEADMAN-INDEPENDENT health check (finite output +
    camera/state/model-output freshness only, via the SAME vla.deployment.
    compute_safe_twist() decision the real publish would use, just with
    enforce_deadman=False) -- NOT `safety.evaluate_model_output()`, which also enforces
    deadman. Compile/runtime health and operator-intent-to-move (deadman) are orthogonal:
    an operator releasing the deadman during warmup must never reset the warmup counter,
    only a stale/non-finite call may. An unhealthy call resets the counter to zero rather
    than incrementing it.

    Once armed, subsequent calls defer fully to the existing, unmodified
    `safety.publish_model_output()` (which DOES always enforce deadman, plus stale-data/
    finite/clamp -- arming is never "permission to ignore a later stale input or a
    released deadman"; releasing deadman after arming also never resets the warmup
    counter or returns the state to compile_warmup -- compilation has already completed).
    `dry_run` is an orthogonal override on top of all of this: it always forces
    `safety.publish_emergency_stop()` regardless of armed/warmup state, forever -- compiled
    dry-run can reach an internal "warmup complete" bookkeeping state for diagnostics, but
    never actually arms or publishes model output.

    Returns the UPDATED warmup_good_count on `StepLog.warmup_good_count` (not as a separate
    return value, to avoid changing this function's 3-tuple return shape) -- the caller
    (run_loop) threads it into the next call the same way it threads last_frame/last_state.
    """
    import torch

    frame = camera_source.read()
    if frame is not None:
        last_frame = frame
        safety.note_camera_received(timestamp=frame.timestamp_s)
    state = state_source.read()
    if state is not None:
        last_state = state
        safety.note_state_received(timestamp=state.timestamp_s)

    safety.set_deadman(deadman_enabled)
    wall_timestamp = wall_time_fn()

    if last_frame is None or last_state is None:
        # Never received a first sample at all -- there is nothing to build a real batch
        # from. Never fabricate an input; publish an unconditional zero instead (Part 6:
        # "DO NOT publish motion ... remain in safe-zero mode").
        result = safety.publish_emergency_stop()
        return (
            StepLog(
                step=step_index, timestamp=wall_timestamp, instruction=instruction,
                raw_v=None, raw_omega=None,
                safe_v=result.linear_velocity, safe_omega=result.angular_velocity,
                safety_reason=result.reason, inference_latency_ms=None,
                left_velocity_turns_s=None, right_velocity_turns_s=None,
                camera_age_s=None, state_age_s=None, observation_to_command_age_s=None,
                deadman_enabled=deadman_enabled,
                control_state=CONTROL_STATE_WAITING_FOR_INPUTS,
                warmup_good_count=warmup_good_count, warmup_required_count=warmup_required_count,
            ),
            last_frame, last_state,
        )

    state_values = extract_state_values(last_state.fields, state_field_order)
    batch = build_live_batch(last_frame.image, state_values, instruction)
    gpu_batch = preprocessor(move_batch_to_device(batch, device))

    noise = None
    if noise_mode == "fixed":
        noise = generate_fixed_noise(1, policy.config.chunk_size, policy.config.max_action_dim, device, noise_seed)

    t0 = time.perf_counter()
    with torch.no_grad():
        with inference_context(device, precision):
            chunk = policy.predict_action_chunk(gpu_batch, noise=noise)
    latency_ms = (time.perf_counter() - t0) * 1000

    first_action = select_first_action(chunk)
    if postprocessor is not None:
        first_action = postprocessor(first_action)
    raw_v, raw_omega = extract_action_scalars(first_action)

    # POST-INFERENCE timestamp: freshness/the safety decision must be evaluated at the
    # actual command-publication point, AFTER inference has already spent however long it
    # takes -- never the pre-inference timestamp captured before predict_action_chunk().
    now = now_fn()
    camera_age_s = now - last_frame.timestamp_s
    state_age_s = now - last_state.timestamp_s
    observation_to_command_age_s = now - min(last_frame.timestamp_s, last_state.timestamp_s)

    if not compile_enabled:
        # UNCHANGED from before this feature existed (Part 15 test 12/13): dry-run still
        # runs the full pipeline (observe/infer/safety-decision) for logging, but the
        # PUBLISHED command is always the unconditional emergency-stop zero, never the
        # model's output, regardless of deadman/watchdog state; non-dry-run defers fully
        # to the existing SafetyWrapper.
        result = safety.publish_emergency_stop() if dry_run else safety.publish_model_output(raw_v, raw_omega, now=now)
        control_state = CONTROL_STATE_DRY_RUN if dry_run else CONTROL_STATE_ARMED
        new_warmup_good_count = warmup_good_count
    else:
        # Compile-warmup/arming state machine (Part 1-8 of the compile-warmup task). Never
        # calls safety.publish_model_output() before armed -- that is the ONLY thing that
        # can put a real (even momentarily nonzero) command on /cmd_vel_vla.
        #
        # evaluate_model_health() (NOT evaluate_model_output()) -- warmup health checks
        # model/runtime health (finite output, camera/state/model-output freshness)
        # INDEPENDENTLY of operator deadman state; a released deadman during warmup must
        # not reset the counter. Actual motion publication below (publish_model_output)
        # always enforces deadman regardless.
        evaluation = safety.evaluate_model_health(raw_v, raw_omega, now=now)
        healthy = evaluation.reason == REASON_OK
        was_armed = warmup_good_count >= warmup_required_count
        new_warmup_good_count = warmup_good_count if was_armed else ((warmup_good_count + 1) if healthy else 0)
        is_armed = new_warmup_good_count >= warmup_required_count

        if dry_run:
            # Permanently unarmed from a motion perspective (Part 6): always zero, forever,
            # regardless of is_armed -- warmup/arming bookkeeping still runs above purely
            # for diagnostics (control_state still reports "dry_run", never "armed").
            result = safety.publish_emergency_stop()
            control_state = CONTROL_STATE_DRY_RUN
        elif not is_armed:
            result = safety.publish_emergency_stop()
            control_state = CONTROL_STATE_COMPILE_WARMUP
        else:
            # ARMED: defer fully to the existing, unmodified SafetyWrapper decision
            # (deadman/stale-data/finite/clamp) -- Part 8, never bypassed.
            result = safety.publish_model_output(raw_v, raw_omega, now=now)
            control_state = CONTROL_STATE_ARMED

    return (
        StepLog(
            step=step_index, timestamp=wall_timestamp, instruction=instruction,
            raw_v=raw_v, raw_omega=raw_omega,
            safe_v=result.linear_velocity, safe_omega=result.angular_velocity,
            safety_reason=result.reason, inference_latency_ms=latency_ms,
            left_velocity_turns_s=state_values[0], right_velocity_turns_s=state_values[1],
            camera_age_s=camera_age_s, state_age_s=state_age_s,
            observation_to_command_age_s=observation_to_command_age_s,
            deadman_enabled=deadman_enabled,
            control_state=control_state,
            warmup_good_count=new_warmup_good_count, warmup_required_count=warmup_required_count,
        ),
        last_frame, last_state,
    )


@dataclass
class PreflightResult:
    ok: bool
    lines: list[str] = field(default_factory=list)


def run_preflight(
    *, device_name: str, cuda_available: bool, camera_status, state_status,
    preprocessor, postprocessor, safety_error: Optional[str],
) -> PreflightResult:
    lines: list[str] = []
    ok = True

    def check(name: str, passed: bool, detail: str) -> None:
        nonlocal ok
        lines.append(f"  [{'PASS' if passed else 'FAIL'}] {name}: {detail}")
        if not passed:
            ok = False

    if device_name == "cuda":
        check("CUDA available", cuda_available,
              "ok" if cuda_available else "requested --device cuda but torch.cuda.is_available() is False")
    else:
        check("device", True, device_name)
    check("camera", camera_status.ok, camera_status.detail)
    check("robot state (ODrive)", state_status.ok, state_status.detail)
    loaded = preprocessor is not None and postprocessor is not None
    check("preprocessor/postprocessor loaded", loaded, "ok" if loaded else "missing")
    check(f"{CMD_VEL_VLA_TOPIC} publisher", safety_error is None, safety_error or "created")
    return PreflightResult(ok=ok, lines=lines)


def build_startup_banner(
    *, checkpoint, device_name: str, chunk_size: int, n_action_steps: int, num_steps: int,
    camera_topic: str, state_fields: tuple[str, ...], instruction: str, require_deadman: bool,
    max_linear_velocity: float, max_angular_velocity: float, command_timeout_s: float, dry_run: bool,
    precision: str = "fp32", compile_enabled: bool = False, compile_mode: str = "reduce-overhead",
    compile_warmup_calls: int = DEFAULT_COMPILE_WARMUP_CALLS,
) -> str:
    lines = [
        "VLA CHECKPOINT",
        f"  checkpoint: {checkpoint}",
        f"  device: {device_name}",
        f"  precision: {precision}",
        f"  torch.compile: {'enabled' if compile_enabled else 'disabled'}",
        *([f"  compile mode: {compile_mode}"] if compile_enabled else []),
        *([f"  compile warmup calls required to arm: {compile_warmup_calls}"] if compile_enabled else []),
        f"  chunk_size: {chunk_size}",
        f"  n_action_steps: {n_action_steps}",
        f"  inference num_steps: {num_steps}",
        "",
        "INPUTS",
        f"  camera: {camera_topic}",
        "  state:",
        *(f"    {f}" for f in state_fields),
        f"  task: {instruction}",
        "",
        "OUTPUT",
        f"  {CMD_VEL_VLA_TOPIC}",
        "",
        "SAFETY",
        f"  deadman: {'REQUIRED' if require_deadman else 'not required'}",
        f"  max v: {max_linear_velocity}",
        f"  max omega: {max_angular_velocity}",
        f"  timeout: {command_timeout_s}",
    ]
    if dry_run:
        lines += ["", "DRY RUN -- MODEL OUTPUT WILL NOT COMMAND MOTION"]
    lines.append("")
    lines.append("VLA CONTROL DISABLED" if require_deadman else "VLA CONTROL ENABLED (no deadman required)")
    if require_deadman:
        lines.append("Waiting for deadman...")
    return "\n".join(lines)


def format_console_line(log: StepLog) -> str:
    return (
        f"[{log.step}] t={log.timestamp:.3f} state={log.control_state} "
        f"warmup={log.warmup_good_count}/{log.warmup_required_count} instr={log.instruction!r} "
        f"raw=({_fmt(log.raw_v)},{_fmt(log.raw_omega)}) safe=({log.safe_v:.3f},{log.safe_omega:.3f}) "
        f"reason={log.safety_reason} latency={_fmt(log.inference_latency_ms)}ms "
        f"cam_age={_fmt(log.camera_age_s)} state_age={_fmt(log.state_age_s)} "
        f"obs_to_cmd_age={_fmt(log.observation_to_command_age_s)} deadman={log.deadman_enabled}"
    )


def _fmt(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def open_csv_logger(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(handle, fieldnames=list(CSV_FIELDS))
    writer.writeheader()
    return handle, writer


def write_csv_row(writer, log: StepLog) -> None:
    writer.writerow({name: getattr(log, name) for name in CSV_FIELDS})


class InstructionHolder:
    """Thread-safe mutable active instruction (Part 16)."""

    def __init__(self, initial: str):
        self._lock = threading.Lock()
        self._value = initial

    def get(self) -> str:
        with self._lock:
            return self._value

    def set(self, value: str) -> None:
        with self._lock:
            self._value = value


class StdinInstructionUpdater:
    """Background thread: a non-empty stdin line replaces the active
    instruction. Kept off the control loop thread so a human typing a new
    command never slows down the inference loop -- same off-thread-input
    convention as scripts/live_grounding.py's TerminalController. Never a
    blocker: --disable-stdin-instruction skips this entirely for automated/
    non-interactive runs."""

    def __init__(self, holder: InstructionHolder):
        self._holder = holder
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                line = input()
            except EOFError:
                break
            line = line.strip()
            if line:
                self._holder.set(line)
                print(f"[instruction updated] {line}")

    def stop(self) -> None:
        self._stop.set()


def run_loop(
    *, camera_source, state_source, policy, preprocessor, postprocessor, device,
    instruction_holder: InstructionHolder, state_field_order: tuple[str, ...], safety,
    deadman_source: Optional[Callable[[], bool]], dry_run: bool, noise_mode: str, noise_seed: int,
    rate_hz: float, max_steps: Optional[int], console_log_interval: int, csv_writer=None,
    now_fn: Callable[[], float] = time.monotonic, wall_time_fn: Callable[[], float] = time.time,
    sleep_fn: Callable[[float], None] = time.sleep, precision: str = "fp32", compile_enabled: bool = False,
    warmup_required_count: int = DEFAULT_COMPILE_WARMUP_CALLS,
) -> int:
    """Runs control iterations until max_steps (or forever) or an
    exception/KeyboardInterrupt. Part 13: the `finally` block unconditionally
    publishes an emergency stop on EVERY exit path -- normal completion,
    Ctrl-C, or any exception -- independent of why the loop ended.

    `now_fn` (default `time.monotonic`) drives both the rate-limiting sleep
    below AND is passed straight through to run_control_step, where it is
    compared against camera/state timestamps that are themselves
    `time.monotonic()`-stamped -- see run_control_step's docstring for why
    this must not be `time.time`. `wall_time_fn` is passed through
    separately, for StepLog.timestamp only.

    `warmup_good_count` is threaded across iterations by reading
    `log.warmup_good_count` back out after each run_control_step call --
    the same functional-threading pattern already used for
    last_frame/last_state, so run_control_step's 3-tuple return shape never
    had to change for this feature."""
    step = 0
    last_frame = None
    last_state = None
    warmup_good_count = 0
    period_s = 1.0 / rate_hz
    try:
        while max_steps is None or step < max_steps:
            t_start = now_fn()
            deadman_enabled = deadman_source() if deadman_source is not None else True
            log, last_frame, last_state = run_control_step(
                step_index=step, camera_source=camera_source, state_source=state_source,
                policy=policy, preprocessor=preprocessor, postprocessor=postprocessor, device=device,
                instruction=instruction_holder.get(), state_field_order=state_field_order,
                safety=safety, deadman_enabled=deadman_enabled, dry_run=dry_run,
                noise_mode=noise_mode, noise_seed=noise_seed, wall_time_fn=wall_time_fn,
                last_frame=last_frame, last_state=last_state, now_fn=now_fn, precision=precision,
                compile_enabled=compile_enabled, warmup_good_count=warmup_good_count,
                warmup_required_count=warmup_required_count,
            )
            warmup_good_count = log.warmup_good_count
            if csv_writer is not None:
                write_csv_row(csv_writer, log)
            if console_log_interval and step % console_log_interval == 0:
                print(format_console_line(log))
            step += 1
            remaining = period_s - (now_fn() - t_start)
            if remaining > 0:
                sleep_fn(remaining)
        return 0
    finally:
        safety.publish_emergency_stop()


# =============================================================================
# CLI
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True,
                       help="directory saved by scripts/train_rover_vla.py (contains config.json)")
    parser.add_argument("--recipe", type=Path, default=None,
                       help=f"canonical recipe YAML (default: {DEFAULT_RECIPE_PATH}); "
                            "provides chunk_size/n_action_steps/inference_num_steps and the "
                            "input/output contract path -- never restated here")
    parser.add_argument("--instruction", required=True, help="natural-language task, e.g. 'find the red shoe'")
    parser.add_argument("--camera-topic", default=DEFAULT_CAMERA_TOPIC)
    parser.add_argument("--teleop-config", type=Path, default=DEFAULT_TELEOP_CONFIG,
                       help="ROS2 topic definitions for ODrive telemetry and the default camera "
                            "topic (see configs/teleop_collection.ros2_rover.yaml) -- never hardcoded here")
    parser.add_argument("--max-linear-velocity", type=float, required=True,
                       help="REQUIRED, no default -- the operator must explicitly set a safe bound")
    parser.add_argument("--max-angular-velocity", type=float, required=True,
                       help="REQUIRED, no default -- the operator must explicitly set a safe bound")
    parser.add_argument("--command-timeout", type=float, default=0.5,
                       help="seconds; camera/state/model-output older than this forces zero Twist "
                            "(placeholder default, same caveat as configs/vla.physical_rover.yaml's action bounds)")
    parser.add_argument("--rate-hz", type=float, default=10.0)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--precision", choices=list(SUPPORTED_PRECISIONS), default="fp32",
                       help="Inference precision for predict_action_chunk(). fp32 (default) is a true "
                            "no-op; fp16 wraps the call in CUDA autocast and requires --device cuda. "
                            "Does not change the checkpoint, training, schema, safety, or /cmd_vel_vla "
                            "behavior -- for dry-run evaluation first, same as any new deployment change.")
    parser.add_argument("--compile", action="store_true",
                       help="Wrap VLAFlowMatching.denoise_step in torch.compile(...) -- the SAME helper "
                            "scripts/benchmark_smolvla_jetson.py uses, never a second implementation. "
                            "Only supported together with --dry-run (see validate_args): the first "
                            "compiled call's latency is unbounded, and this runner has no safe real-"
                            "observation pre-warmup path for non-dry-run motion-enabled control yet.")
    parser.add_argument("--compile-mode", choices=list(SUPPORTED_COMPILE_MODES), default="reduce-overhead",
                       help="torch.compile's own mode argument, only used when --compile is set")
    parser.add_argument("--compile-warmup-calls", type=int, default=DEFAULT_COMPILE_WARMUP_CALLS,
                       help="Number of CONSECUTIVE healthy post-compilation inference calls (finite "
                            "output, camera/state/observation-to-command freshness all within "
                            "--command-timeout, per the existing SafetyWrapper decision) required "
                            "before the compile-warmup/arming state machine reaches ARMED. Only used "
                            "when --compile is set. An unhealthy call resets this counter to zero. "
                            "No published command is ever nonzero before ARMED.")
    parser.add_argument("--require-deadman", action="store_true")
    parser.add_argument("--deadman-joy-topic", default="/joy")
    parser.add_argument("--deadman-button-index", type=int, default=None,
                       help="Joy.buttons index for the deadman switch (e.g. RB). REQUIRED when "
                            "--require-deadman is set -- never a hardcoded Xbox/PS default")
    parser.add_argument("--deadman-threshold", type=float, default=DEADMAN_THRESHOLD_DEFAULT)
    parser.add_argument("--noise-mode", choices=["fixed", "random"], default="fixed")
    parser.add_argument("--noise-seed", type=int, default=42)
    parser.add_argument("--num-steps", type=int, default=None,
                       help="ODE integration step override (default: the recipe's inference_num_steps)")
    parser.add_argument("--dry-run", action="store_true",
                       help="run the full live pipeline but always publish zero Twist -- "
                            "the first mode to actually run on the Jetson")
    parser.add_argument("--max-steps", type=int, default=None,
                       help="stop after N control iterations (default: run until Ctrl-C)")
    parser.add_argument("--console-log-interval", type=int, default=10,
                       help="print one diagnostic line every N steps (0 disables console logging)")
    parser.add_argument("--log-csv", type=Path, default=None)
    parser.add_argument("--disable-stdin-instruction", action="store_true",
                       help="disable the background stdin reader that lets an operator retype the "
                            "instruction at runtime -- use for automated/non-interactive runs")
    return parser


def parse_args(argv: Optional[list[str]] = None) -> tuple[argparse.Namespace, TrainingRecipe]:
    recipe_parser = argparse.ArgumentParser(add_help=False)
    recipe_parser.add_argument("--recipe", type=Path, default=None)
    recipe_args, _ = recipe_parser.parse_known_args(argv)
    recipe = load_training_recipe(recipe_args.recipe) if recipe_args.recipe else load_training_recipe()

    parser = build_arg_parser()
    parser.set_defaults(num_steps=recipe.inference_num_steps)
    args = parser.parse_args(argv)
    return args, recipe


def _joy_message_type():
    import sensor_msgs.msg

    return sensor_msgs.msg.Joy


def main() -> int:
    args, recipe = parse_args()

    config_errors = validate_args(args)
    if config_errors:
        for error in config_errors:
            print(f"Config error: {error}")
        return 1

    if not args.checkpoint.is_dir():
        print(f"Checkpoint not found: {args.checkpoint}")
        return 1

    import torch

    device = torch.device(args.device)
    cuda_available = torch.cuda.is_available()
    if args.device == "cuda" and not cuda_available:
        print("Requested --device cuda but torch.cuda.is_available() is False. Refusing to silently fall back to CPU.")
        return 1

    contract = load_vla_config(ROOT / recipe.contract_config_path)

    print(f"Recipe: {recipe.source_path}")
    print(f"Loading checkpoint: {args.checkpoint}")
    policy, preprocessor, postprocessor, load_time_s = reload_policy_for_inference(args.checkpoint, device)
    print(f"Checkpoint load time: {load_time_s:.2f}s")

    try:
        validate_checkpoint_horizon(policy.config, recipe)
        validate_checkpoint_contract(policy.config, expected_image_key=IMAGE_KEY, expected_state_key=STATE_KEY)
    except ValueError as exc:
        print(f"Checkpoint validation FAILED: {exc}")
        return 1

    if args.num_steps is not None and args.num_steps != policy.config.num_steps:
        print(f"ODE num_steps override: {policy.config.num_steps} -> {args.num_steps}")
        policy.config.num_steps = args.num_steps

    if args.compile:
        # Same helper as scripts/benchmark_smolvla_jetson.py -- never a second compilation
        # implementation. validate_args() above already refused --compile without --dry-run, so
        # reaching here means the eventual first compiled call can only happen under dry-run's
        # existing unconditional zero-Twist publication (see run_control_step's dry_run handling).
        try:
            compile_result = compile_policy_for_inference(policy, enabled=True, mode=args.compile_mode)
        except ValueError as exc:
            print(f"Invalid --compile-mode: {exc}")
            return 1
        policy = compile_result.policy
        print(f"torch.compile: wrapped {compile_result.compile_target} (mode={compile_result.mode}, "
              f"wrap time={compile_result.compile_setup_time_s:.6f}s; real graph compilation, if any, "
              "happens on the first real predict_action_chunk() call once live observations arrive)")

    print()
    print(build_startup_banner(
        checkpoint=args.checkpoint, device_name=args.device, chunk_size=policy.config.chunk_size,
        n_action_steps=policy.config.n_action_steps, num_steps=policy.config.num_steps,
        camera_topic=args.camera_topic, state_fields=tuple(contract.state_fields), instruction=args.instruction,
        require_deadman=args.require_deadman, max_linear_velocity=args.max_linear_velocity,
        max_angular_velocity=args.max_angular_velocity, command_timeout_s=args.command_timeout,
        dry_run=args.dry_run, precision=args.precision, compile_enabled=args.compile, compile_mode=args.compile_mode,
        compile_warmup_calls=args.compile_warmup_calls,
    ))

    try:
        loaded_teleop = load_teleop_config(args.teleop_config)
    except Exception as exc:  # noqa: BLE001 -- surfaced as a clear startup failure, never a crash traceback
        print(f"Failed to load teleop config {args.teleop_config}: {exc}")
        return 1

    bridge = loaded_teleop.ros2_bridge
    if bridge is None:
        print(f"{args.teleop_config} did not configure any ros2_* source -- cannot run live.")
        return 1

    from vla.teleop.ros2_sources import Ros2CameraSource

    camera_source = loaded_teleop.sources.front_left
    if args.camera_topic != getattr(camera_source, "topic", None):
        camera_source = Ros2CameraSource("front_left", bridge, args.camera_topic)
    state_source = loaded_teleop.sources.state

    deadman_source = None
    if args.require_deadman:
        bridge.subscribe("joy:deadman", args.deadman_joy_topic, _joy_message_type(), has_header=True)
        mapping = JoyMapping(deadman_button=args.deadman_button_index)
        deadman_source = lambda: read_latest_deadman(bridge, "joy:deadman", mapping, args.deadman_threshold)  # noqa: E731

    camera_status = camera_source.preflight()
    state_status = state_source.preflight()

    try:
        safety_config = SafetyWrapperConfig(
            max_linear_velocity=args.max_linear_velocity, max_angular_velocity=args.max_angular_velocity,
            command_timeout_s=args.command_timeout,
        )
    except ValueError as exc:
        print(f"Invalid safety configuration: {exc}")
        return 1

    safety_error: Optional[str] = None
    safety = None
    try:
        from vla.teleop.ros2_sources import VlaSafetyNode

        safety = VlaSafetyNode(safety_config)
    except Exception as exc:  # noqa: BLE001
        safety_error = str(exc)

    preflight = run_preflight(
        device_name=args.device, cuda_available=cuda_available, camera_status=camera_status,
        state_status=state_status, preprocessor=preprocessor, postprocessor=postprocessor,
        safety_error=safety_error,
    )
    print("\nPREFLIGHT")
    print("\n".join(preflight.lines))
    if not preflight.ok:
        print("\nPREFLIGHT FAILED -- refusing to start the control loop. No motion will be commanded.")
        bridge.shutdown()
        return 1

    if not args.require_deadman:
        safety.set_deadman(True)
    if args.dry_run:
        print("\nDRY RUN -- MODEL OUTPUT WILL NOT COMMAND MOTION")

    instruction_holder = InstructionHolder(args.instruction)
    updater = None
    if not args.disable_stdin_instruction:
        updater = StdinInstructionUpdater(instruction_holder)
        updater.start()
        print("\n(Type a new instruction and press Enter to change the active command; Ctrl-C to stop.)")

    csv_file, csv_writer = (None, None)
    if args.log_csv:
        csv_file, csv_writer = open_csv_logger(args.log_csv)

    print("\nStarting control loop...\n")
    exit_code = 0
    try:
        exit_code = run_loop(
            camera_source=camera_source, state_source=state_source, policy=policy,
            preprocessor=preprocessor, postprocessor=postprocessor, device=device,
            instruction_holder=instruction_holder, state_field_order=tuple(contract.state_fields),
            safety=safety, deadman_source=deadman_source, dry_run=args.dry_run,
            noise_mode=args.noise_mode, noise_seed=args.noise_seed, rate_hz=args.rate_hz,
            max_steps=args.max_steps, console_log_interval=args.console_log_interval, csv_writer=csv_writer,
            precision=args.precision, compile_enabled=args.compile, warmup_required_count=args.compile_warmup_calls,
        )
    except KeyboardInterrupt:
        print("\nKeyboardInterrupt -- stopping (zero Twist already published).")
        exit_code = 0
    except Exception as exc:  # noqa: BLE001 -- zero Twist already published by run_loop's finally
        print(f"\nRunner failed: {exc} (zero Twist already published).")
        exit_code = 1
    finally:
        if updater is not None:
            updater.stop()
        if csv_file is not None:
            csv_file.close()
        bridge.shutdown()

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
