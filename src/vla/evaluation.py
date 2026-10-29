"""Offline evaluation of a trained rover SmolVLA checkpoint against
held-out RoverEpisode-derived data: compare the policy's predicted 2-D
action against the recorded expert action for the same observation. Both
schema 1.0 [v, omega] and schema 2.0 [left_wheel_mps, right_wheel_mps] are
supported; the exact semantics come from dataset metadata, never guessed.

Reuses `predict_action_chunk` (stateless per call -- no cross-call action
queue, unlike `select_action`) so held-out frames can be evaluated as
ordinary shuffled batches rather than needing strict per-episode temporal
replay.
"""
# TODO(EVAL): Add closed-loop rollout evaluation, where the policy's own actions drive a
# rover. Blocked until a physical rover can safely execute schema 2.0 wheel-velocity actions
# under an agreed safety envelope. Unblocked by validated per-wheel velocity bounds (see
# vla.validation.WheelVelocityActionBounds) and that envelope from the hardware/safety team.
from __future__ import annotations

import csv
import json
import math
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

STOP_THRESHOLD_MPS = 0.05
STOP_THRESHOLD_RADPS = 0.05
TURN_DEADBAND_RADPS = 0.05
WHEEL_STOP_THRESHOLD_MPS = 0.05
WHEEL_STRAIGHT_DEADBAND_MPS = 0.05

FAILURE_CATEGORIES = (
    "WRONG_TURN_DIRECTION", "OVERSHOOT", "FAIL_TO_STOP", "OSCILLATION",
    "COLLISION", "TARGET_LOST", "STUCK", "LANGUAGE_CONFUSION", "OTHER",
)


@dataclass
class OfflineEvalSummary:
    num_frames: int = 0
    schema_version: Optional[str] = None
    action_fields: list[str] = field(default_factory=list)
    mae_linear_velocity: Optional[float] = None
    mae_angular_velocity: Optional[float] = None
    mae_left_wheel_velocity: Optional[float] = None
    mae_right_wheel_velocity: Optional[float] = None
    steering_direction_agreement: Optional[float] = None
    straight_motion_agreement: Optional[float] = None
    reverse_accuracy: Optional[float] = None
    turn_direction_agreement: Optional[float] = None
    motion_category_agreement: Optional[float] = None
    stop_accuracy: Optional[float] = None
    mean_action_magnitude_error: Optional[float] = None
    mean_action_smoothness: Optional[float] = None
    median_inference_latency_ms: Optional[float] = None
    finite_action_rate: Optional[float] = None
    failure_counts: dict = field(default_factory=dict)
    # Provenance, mirroring TrainingSummary.checkpoint_dir/dataset_repo_id -- set by the
    # caller (scripts/evaluate_rover_vla.py), not computed here. Observability only: this
    # never affects any metric above. None for eval runs that predate this field; callers
    # must not guess at an association when it's absent (see scripts/plot_vla_history.py).
    checkpoint_dir: Optional[str] = None
    dataset_root: Optional[str] = None
    # Noise-control provenance (Part 5) -- never affects any metric above by itself;
    # "fixed" only changes behavior because it's actually passed to predict_action_chunk.
    noise_mode: Optional[str] = None
    noise_seed: Optional[int] = None
    # Multi-sample stochastic evaluation (Part 6) -- None when num_noise_samples=1
    # (the default), so existing single-sample evaluation runs are unaffected.
    mean_prediction_std_v: Optional[float] = None
    mean_prediction_std_omega: Optional[float] = None
    angular_sign_consistency: Optional[float] = None
    stop_move_consistency: Optional[float] = None
    # Evaluation-only ODE integration step-count override (flow-matching inference denoising
    # steps, SmolVLAConfig.num_steps) -- diagnostic only, never affects training. None means the
    # checkpoint's own saved config.num_steps was used, unchanged.
    ode_num_steps: Optional[int] = None
    errors: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _motion_category(v: float) -> str:
    if v > STOP_THRESHOLD_MPS:
        return "forward"
    if v < -STOP_THRESHOLD_MPS:
        return "reverse"
    return "stop"


def _is_stop(v: float, omega: float) -> bool:
    return abs(v) <= STOP_THRESHOLD_MPS and abs(omega) <= STOP_THRESHOLD_RADPS


def _turn_direction_agrees(pred_omega: float, expert_omega: float) -> bool:
    if abs(pred_omega) <= TURN_DEADBAND_RADPS and abs(expert_omega) <= TURN_DEADBAND_RADPS:
        return True
    if abs(pred_omega) <= TURN_DEADBAND_RADPS or abs(expert_omega) <= TURN_DEADBAND_RADPS:
        return False
    return (pred_omega > 0) == (expert_omega > 0)


def _wheel_is_stop(left: float, right: float) -> bool:
    return abs(left) <= WHEEL_STOP_THRESHOLD_MPS and abs(right) <= WHEEL_STOP_THRESHOLD_MPS


def _wheel_forward_speed(left: float, right: float) -> float:
    return 0.5 * (left + right)


def _wheel_steering_signal(left: float, right: float) -> float:
    # Proportional to differential-drive yaw rate; track width is not needed
    # to compare steering direction.
    return right - left


def _wheel_steering_agrees(pred: tuple[float, float], expert: tuple[float, float]) -> bool:
    pred_signal = _wheel_steering_signal(*pred)
    expert_signal = _wheel_steering_signal(*expert)
    if abs(pred_signal) <= WHEEL_STRAIGHT_DEADBAND_MPS and abs(expert_signal) <= WHEEL_STRAIGHT_DEADBAND_MPS:
        return True
    if abs(pred_signal) <= WHEEL_STRAIGHT_DEADBAND_MPS or abs(expert_signal) <= WHEEL_STRAIGHT_DEADBAND_MPS:
        return False
    return (pred_signal > 0) == (expert_signal > 0)


def _wheel_motion_category(left: float, right: float) -> str:
    return _motion_category(_wheel_forward_speed(left, right))


def _classify_wheel_failure(pred: tuple[float, float], expert: tuple[float, float]) -> Optional[str]:
    if not all(math.isfinite(v) for v in (*pred, *expert)):
        return "OTHER"
    if _wheel_is_stop(*expert) and not _wheel_is_stop(*pred):
        return "FAIL_TO_STOP"
    if not _wheel_steering_agrees(pred, expert):
        return "WRONG_TURN_DIRECTION"
    if math.hypot(*pred) > math.hypot(*expert) + 0.15:
        return "OVERSHOOT"
    return None


def _classify_failure(pred: tuple[float, float], expert: tuple[float, float]) -> Optional[str]:
    """A per-frame, best-effort failure category from action disagreement
    alone (no rollout context) -- COLLISION/TARGET_LOST/STUCK/
    LANGUAGE_CONFUSION are left to rollout_evaluate, which has the episode
    context to actually detect them."""
    pred_v, pred_omega = pred
    expert_v, expert_omega = expert

    if not (math.isfinite(pred_v) and math.isfinite(pred_omega)):
        return "OTHER"
    if _is_stop(expert_v, expert_omega) and not _is_stop(pred_v, pred_omega):
        return "FAIL_TO_STOP"
    if not _turn_direction_agrees(pred_omega, expert_omega):
        return "WRONG_TURN_DIRECTION"
    if abs(pred_v) > abs(expert_v) + 0.15:
        return "OVERSHOOT"
    return None


def generate_fixed_noise(batch_size: int, chunk_size: int, max_action_dim: int, device, seed: int):
    """Deterministic flow-matching noise tensor, shaped exactly as
    SmolVLAPolicy.sample_actions() expects ((batch_size, chunk_size,
    max_action_dim) -- see modeling_smolvla.py's own sample_noise() call) and
    drawn from the same mean=0/std=1 normal distribution, but via a
    torch.Generator seeded by `seed` so the same (checkpoint, input, seed)
    always reproduces the same noise, and therefore the same prediction."""
    import torch

    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.normal(
        mean=0.0, std=1.0, size=(batch_size, chunk_size, max_action_dim),
        generator=generator, device=device, dtype=torch.float32,
    )


def _angular_class(omega: float) -> str:
    """established convention: positive = left, negative = right (src/vla/schemas.py)."""
    if omega > TURN_DEADBAND_RADPS:
        return "left"
    if omega < -TURN_DEADBAND_RADPS:
        return "right"
    return "straight"


def _stop_move_class(v: float, omega: float) -> str:
    return "stop" if _is_stop(v, omega) else "move"


def _modal_agreement_fraction(labels: list[str]) -> float:
    """Fraction of `labels` matching the single most common label."""
    counts = Counter(labels)
    modal_count = counts.most_common(1)[0][1]
    return modal_count / len(labels)


def evaluate_offline(
    policy,
    preprocessor,
    dataset,
    device,
    *,
    postprocessor=None,
    action_fields: tuple[str, str] = ("linear_velocity_mps", "angular_velocity_radps"),
    schema_version: Optional[str] = None,
    batch_size: int = 16,
    noise_mode: str = "random",
    noise_seed: int = 0,
    num_noise_samples: int = 1,
) -> tuple[OfflineEvalSummary, list[dict]]:
    """Evaluate either supported 2-D action schema.

    `action_fields` must come from the written dataset metadata. This function
    never infers semantics from vector length alone.

    `postprocessor`, when given, is applied to the policy's raw predicted action
    (e.g. SmolVLA's own unnormalizer_processor) before comparing it against the
    recorded expert action -- the expert action read from the dataset is always
    in raw, un-normalized units, so a prediction left in normalized space would
    be compared against the wrong scale. `postprocessor=None` keeps the
    historical behavior (predictions compared exactly as the policy outputs
    them) for callers whose policy/processor pair never normalizes actions.

    `noise_mode`/`noise_seed` control the single-sample path (num_noise_samples=1,
    the default): "random" preserves the exact historical behavior (noise=None,
    a fresh draw every call); "fixed" passes a deterministic noise tensor (see
    generate_fixed_noise()) so the same checkpoint/input/seed always reproduces
    the same prediction.

    `num_noise_samples`, when > 1, always draws independent random noise per
    sample (noise_mode/noise_seed are ignored for this path, since fixed noise
    repeated N times would just repeat one prediction N times) to estimate the
    policy's own predictive spread: each observation's final pred_v/pred_omega
    becomes the MEAN of N stochastic draws (what MAE/agreement metrics use),
    with the per-draw std recorded alongside. num_noise_samples=1 is fully
    backward compatible with the pre-existing single-call behavior.
    """
    import torch

    legacy_fields = ("linear_velocity_mps", "angular_velocity_radps")
    wheel_fields = ("left_wheel_velocity_mps", "right_wheel_velocity_mps")
    action_fields = tuple(action_fields)
    if action_fields not in (legacy_fields, wheel_fields):
        raise ValueError(f"unsupported action_fields={action_fields!r}")

    if noise_mode not in ("random", "fixed"):
        raise ValueError(f"unsupported noise_mode={noise_mode!r} (must be 'random' or 'fixed')")
    if num_noise_samples < 1:
        raise ValueError(f"num_noise_samples must be >= 1, got {num_noise_samples}")

    wheel_mode = action_fields == wheel_fields
    summary = OfflineEvalSummary(schema_version=schema_version, action_fields=list(action_fields),
                                  noise_mode=noise_mode, noise_seed=noise_seed,
                                  ode_num_steps=getattr(getattr(policy, "config", None), "num_steps", None))
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    policy.eval()
    errors_0: list[float] = []
    errors_1: list[float] = []
    steering_agreements: list[bool] = []
    category_agreements: list[bool] = []
    straight_agreements: list[bool] = []
    stop_correct: list[bool] = []
    reverse_correct: list[bool] = []
    magnitude_errors: list[float] = []
    latencies_ms: list[float] = []
    finite_flags: list[bool] = []
    per_frame_rows: list[dict] = []
    failure_counts = {category: 0 for category in FAILURE_CATEGORIES}

    prev_pred_by_episode: dict[int, tuple[float, float]] = {}
    smoothness_diffs: list[float] = []
    frame_offset = 0
    std_v_values: list[float] = []
    std_omega_values: list[float] = []
    angular_sign_consistency_fractions: list[float] = []
    stop_move_consistency_fractions: list[float] = []

    with torch.no_grad():
        for batch in dataloader:
            expert_actions = batch["action"].numpy()
            episode_indices = batch["episode_index"].numpy()
            gpu_batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
            gpu_batch = preprocessor(gpu_batch)
            this_batch_size = len(expert_actions)

            t0 = time.time()
            if num_noise_samples > 1:
                # Independent random noise per draw -- noise_mode/noise_seed don't apply here,
                # since fixed noise repeated N times would just repeat one prediction N times
                # (see the docstring above).
                draws = []
                for _ in range(num_noise_samples):
                    chunk = policy.predict_action_chunk(dict(gpu_batch))
                    first = chunk[:, 0, :]
                    if postprocessor is not None:
                        first = postprocessor(first)
                    draws.append(first.detach().cpu().numpy())
                stacked = np.stack(draws, axis=0)  # [N, batch, action_dim]
                predicted_first = stacked.mean(axis=0)
                predicted_std = stacked.std(axis=0)
            else:
                noise = None
                if noise_mode == "fixed":
                    noise = generate_fixed_noise(this_batch_size, policy.config.chunk_size,
                                                  policy.config.max_action_dim, device, noise_seed)
                predicted_chunks = policy.predict_action_chunk(gpu_batch, noise=noise)
                predicted_first = predicted_chunks[:, 0, :]
                if postprocessor is not None:
                    predicted_first = postprocessor(predicted_first)
                predicted_first = predicted_first.detach().cpu().numpy()
                predicted_std = None
                stacked = None
            latency_ms = (time.time() - t0) * 1000 / this_batch_size

            for i in range(this_batch_size):
                latencies_ms.append(latency_ms)
                pred = (float(predicted_first[i][0]), float(predicted_first[i][1]))
                expert = (float(expert_actions[i][0]), float(expert_actions[i][1]))
                episode_index = int(episode_indices[i])

                finite = all(math.isfinite(v) for v in pred)
                finite_flags.append(finite)
                row = {
                    "frame": frame_offset + i,
                    "episode_index": episode_index,
                    "failure_category": "",
                }

                if predicted_std is not None:
                    row.update({
                        "mean_pred_v": pred[0], "mean_pred_omega": pred[1],
                        "std_pred_v": float(predicted_std[i][0]), "std_pred_omega": float(predicted_std[i][1]),
                    })
                    std_v_values.append(float(predicted_std[i][0]))
                    std_omega_values.append(float(predicted_std[i][1]))
                    angular_labels = [_angular_class(float(stacked[n][i][1])) for n in range(num_noise_samples)]
                    angular_sign_consistency_fractions.append(_modal_agreement_fraction(angular_labels))
                    stop_move_labels = [_stop_move_class(float(stacked[n][i][0]), float(stacked[n][i][1]))
                                        for n in range(num_noise_samples)]
                    stop_move_consistency_fractions.append(_modal_agreement_fraction(stop_move_labels))

                if wheel_mode:
                    row.update({
                        "pred_left_wheel_velocity_mps": pred[0],
                        "pred_right_wheel_velocity_mps": pred[1],
                        "expert_left_wheel_velocity_mps": expert[0],
                        "expert_right_wheel_velocity_mps": expert[1],
                    })
                else:
                    row.update({
                        "pred_v": pred[0], "pred_omega": pred[1],
                        "expert_v": expert[0], "expert_omega": expert[1],
                    })

                if not finite:
                    failure_counts["OTHER"] += 1
                    row["failure_category"] = "OTHER"
                    per_frame_rows.append(row)
                    continue

                errors_0.append(abs(pred[0] - expert[0]))
                errors_1.append(abs(pred[1] - expert[1]))
                magnitude_errors.append(abs(math.hypot(*pred) - math.hypot(*expert)))

                if wheel_mode:
                    steering_agreements.append(_wheel_steering_agrees(pred, expert))
                    category_agreements.append(_wheel_motion_category(*pred) == _wheel_motion_category(*expert))
                    expert_straight = abs(_wheel_steering_signal(*expert)) <= WHEEL_STRAIGHT_DEADBAND_MPS
                    if expert_straight:
                        straight_agreements.append(abs(_wheel_steering_signal(*pred)) <= WHEEL_STRAIGHT_DEADBAND_MPS)
                    if _wheel_is_stop(*expert):
                        stop_correct.append(_wheel_is_stop(*pred))
                    if _wheel_motion_category(*expert) == "reverse":
                        reverse_correct.append(_wheel_motion_category(*pred) == "reverse")
                    category = _classify_wheel_failure(pred, expert)
                else:
                    steering_agreements.append(_turn_direction_agrees(pred[1], expert[1]))
                    category_agreements.append(_motion_category(pred[0]) == _motion_category(expert[0]))
                    if _is_stop(*expert):
                        stop_correct.append(_is_stop(*pred))
                    if _motion_category(expert[0]) == "reverse":
                        reverse_correct.append(_motion_category(pred[0]) == "reverse")
                    category = _classify_failure(pred, expert)

                if episode_index in prev_pred_by_episode:
                    prev = prev_pred_by_episode[episode_index]
                    smoothness_diffs.append(math.hypot(pred[0] - prev[0], pred[1] - prev[1]))
                prev_pred_by_episode[episode_index] = pred

                if category:
                    failure_counts[category] += 1
                    row["failure_category"] = category
                per_frame_rows.append(row)

            frame_offset += len(expert_actions)

    summary.num_frames = frame_offset
    summary.finite_action_rate = sum(finite_flags) / len(finite_flags) if finite_flags else None
    if std_v_values:
        summary.mean_prediction_std_v = statistics.mean(std_v_values)
        summary.mean_prediction_std_omega = statistics.mean(std_omega_values)
        summary.angular_sign_consistency = statistics.mean(angular_sign_consistency_fractions)
        summary.stop_move_consistency = statistics.mean(stop_move_consistency_fractions)
    if errors_0:
        if wheel_mode:
            summary.mae_left_wheel_velocity = statistics.mean(errors_0)
            summary.mae_right_wheel_velocity = statistics.mean(errors_1)
            summary.steering_direction_agreement = sum(steering_agreements) / len(steering_agreements)
            summary.straight_motion_agreement = (
                sum(straight_agreements) / len(straight_agreements) if straight_agreements else None
            )
        else:
            summary.mae_linear_velocity = statistics.mean(errors_0)
            summary.mae_angular_velocity = statistics.mean(errors_1)
            summary.turn_direction_agreement = sum(steering_agreements) / len(steering_agreements)

        summary.motion_category_agreement = sum(category_agreements) / len(category_agreements)
        summary.mean_action_magnitude_error = statistics.mean(magnitude_errors)

    if stop_correct:
        summary.stop_accuracy = sum(stop_correct) / len(stop_correct)
    if reverse_correct:
        summary.reverse_accuracy = sum(reverse_correct) / len(reverse_correct)
    if smoothness_diffs:
        summary.mean_action_smoothness = statistics.mean(smoothness_diffs)
    if latencies_ms:
        summary.median_inference_latency_ms = statistics.median(latencies_ms)
    summary.failure_counts = failure_counts
    return summary, per_frame_rows


def write_failure_analysis_csv(per_frame_rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    preferred = ["frame", "episode_index"]
    keys = {key for row in per_frame_rows for key in row}
    action_keys = [
        "pred_v", "pred_omega", "expert_v", "expert_omega",
        "pred_left_wheel_velocity_mps", "pred_right_wheel_velocity_mps",
        "expert_left_wheel_velocity_mps", "expert_right_wheel_velocity_mps",
        "mean_pred_v", "mean_pred_omega", "std_pred_v", "std_pred_omega",
    ]
    fieldnames = [key for key in preferred + action_keys if key in keys]
    if "failure_category" in keys:
        fieldnames.append("failure_category")
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_frame_rows)


def write_summary(summary: OfflineEvalSummary, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(summary), indent=2) + "\n", encoding="utf-8")