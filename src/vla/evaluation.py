"""Offline evaluation of a trained rover SmolVLA checkpoint against
held-out RoverEpisode-derived data: compare the policy's predicted
[v, omega] against the recorded expert action for the same observation,
never against a live rollout (no rollout evaluation exists yet).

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
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

STOP_THRESHOLD_MPS = 0.05
STOP_THRESHOLD_RADPS = 0.05
TURN_DEADBAND_RADPS = 0.05

FAILURE_CATEGORIES = (
    "WRONG_TURN_DIRECTION", "OVERSHOOT", "FAIL_TO_STOP", "OSCILLATION",
    "COLLISION", "TARGET_LOST", "STUCK", "LANGUAGE_CONFUSION", "OTHER",
)


@dataclass
class OfflineEvalSummary:
    num_frames: int = 0
    mae_linear_velocity: Optional[float] = None
    mae_angular_velocity: Optional[float] = None
    turn_direction_agreement: Optional[float] = None
    motion_category_agreement: Optional[float] = None
    stop_accuracy: Optional[float] = None
    mean_action_magnitude_error: Optional[float] = None
    mean_action_smoothness: Optional[float] = None
    median_inference_latency_ms: Optional[float] = None
    finite_action_rate: Optional[float] = None
    failure_counts: dict = field(default_factory=dict)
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


def evaluate_offline(policy, preprocessor, dataset, device, *, action_fields: tuple[str, str] = ("linear_velocity_mps", "angular_velocity_radps"), batch_size: int = 16) -> tuple[OfflineEvalSummary, list[dict]]:
    """Runs the policy over every frame of `dataset` (a LeRobotDataset built
    from held-out episodes, WITHOUT delta_timestamps -- ground truth is one
    action per frame, matching what was actually recorded) and compares
    against the recorded expert action. Returns (summary, per_frame_rows)
    where per_frame_rows feeds the failure-analysis CSV."""
    import torch

    summary = OfflineEvalSummary()
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    policy.eval()
    abs_errors_v: list[float] = []
    abs_errors_omega: list[float] = []
    turn_agreements: list[bool] = []
    category_agreements: list[bool] = []
    stop_correct: list[bool] = []
    magnitude_errors: list[float] = []
    latencies_ms: list[float] = []
    finite_flags: list[bool] = []
    per_frame_rows: list[dict] = []
    failure_counts = {c: 0 for c in FAILURE_CATEGORIES}

    prev_pred_by_episode: dict[int, tuple[float, float]] = {}
    smoothness_diffs: list[float] = []

    frame_offset = 0
    with torch.no_grad():
        for batch in dataloader:
            expert_actions = batch["action"].numpy()
            episode_indices = batch["episode_index"].numpy()
            gpu_batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
            gpu_batch = preprocessor(gpu_batch)

            t0 = time.time()
            predicted_chunks = policy.predict_action_chunk(gpu_batch)
            latency_ms = (time.time() - t0) * 1000 / len(expert_actions)

            predicted_first = predicted_chunks[:, 0, :].detach().cpu().numpy()

            for i in range(len(expert_actions)):
                latencies_ms.append(latency_ms)
                pred_v, pred_omega = float(predicted_first[i][0]), float(predicted_first[i][1])
                expert_v, expert_omega = float(expert_actions[i][0]), float(expert_actions[i][1])
                episode_index = int(episode_indices[i])

                finite = math.isfinite(pred_v) and math.isfinite(pred_omega)
                finite_flags.append(finite)
                if not finite:
                    failure_counts["OTHER"] += 1
                    per_frame_rows.append({
                        "frame": frame_offset + i, "episode_index": episode_index,
                        "pred_v": pred_v, "pred_omega": pred_omega,
                        "expert_v": expert_v, "expert_omega": expert_omega,
                        "failure_category": "OTHER",
                    })
                    continue

                abs_errors_v.append(abs(pred_v - expert_v))
                abs_errors_omega.append(abs(pred_omega - expert_omega))
                turn_agreements.append(_turn_direction_agrees(pred_omega, expert_omega))
                category_agreements.append(_motion_category(pred_v) == _motion_category(expert_v))
                if _is_stop(expert_v, expert_omega):
                    stop_correct.append(_is_stop(pred_v, pred_omega))
                magnitude_errors.append(abs(math.hypot(pred_v, pred_omega) - math.hypot(expert_v, expert_omega)))

                if episode_index in prev_pred_by_episode:
                    prev_v, prev_omega = prev_pred_by_episode[episode_index]
                    smoothness_diffs.append(math.hypot(pred_v - prev_v, pred_omega - prev_omega))
                prev_pred_by_episode[episode_index] = (pred_v, pred_omega)

                category = _classify_failure((pred_v, pred_omega), (expert_v, expert_omega))
                if category:
                    failure_counts[category] += 1
                per_frame_rows.append({
                    "frame": frame_offset + i, "episode_index": episode_index,
                    "pred_v": pred_v, "pred_omega": pred_omega,
                    "expert_v": expert_v, "expert_omega": expert_omega,
                    "failure_category": category or "",
                })
            frame_offset += len(expert_actions)

    summary.num_frames = frame_offset
    summary.finite_action_rate = sum(finite_flags) / len(finite_flags) if finite_flags else None
    if abs_errors_v:
        summary.mae_linear_velocity = statistics.mean(abs_errors_v)
        summary.mae_angular_velocity = statistics.mean(abs_errors_omega)
        summary.turn_direction_agreement = sum(turn_agreements) / len(turn_agreements)
        summary.motion_category_agreement = sum(category_agreements) / len(category_agreements)
        summary.mean_action_magnitude_error = statistics.mean(magnitude_errors)
    if stop_correct:
        summary.stop_accuracy = sum(stop_correct) / len(stop_correct)
    if smoothness_diffs:
        summary.mean_action_smoothness = statistics.mean(smoothness_diffs)
    if latencies_ms:
        summary.median_inference_latency_ms = statistics.median(latencies_ms)
    summary.failure_counts = failure_counts

    return summary, per_frame_rows


def write_failure_analysis_csv(per_frame_rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["frame", "episode_index", "pred_v", "pred_omega", "expert_v", "expert_omega", "failure_category"]
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_frame_rows)


def write_summary(summary: OfflineEvalSummary, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(summary), indent=2) + "\n", encoding="utf-8")
