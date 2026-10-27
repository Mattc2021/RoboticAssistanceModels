"""Shared action-classification logic for the physical SmolVLA dataset
tools (scripts/analyze_vla_action_distribution.py and
scripts/create_stratified_vla_splits.py), so both read the same thresholds
and the same documented sign convention rather than risking two scripts
drifting onto incompatible definitions of "stop" or "left turn."

Angular sign convention (confirmed, not guessed -- see
ANGULAR_CONVENTION_SOURCES): positive angular_velocity_radps =
counterclockwise = left turn; negative = clockwise = right turn.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from vla.evaluation import STOP_THRESHOLD_MPS, TURN_DEADBAND_RADPS

SUPPORTED_ACTION_FIELDS = ("linear_velocity_mps", "angular_velocity_radps")

ANGULAR_CONVENTION_SOURCES = (
    "src/vla/schemas.py (module docstring)", "docs/vla.md", "docs/teleop_collection.md",
)
LEFT_TURN_LABEL = "left_turn"    # positive angular_velocity_radps
RIGHT_TURN_LABEL = "right_turn"  # negative angular_velocity_radps


class UnsupportedActionSchemaError(ValueError):
    pass


@dataclass(frozen=True)
class Thresholds:
    stop_threshold_mps: float = STOP_THRESHOLD_MPS
    turn_deadband_radps: float = TURN_DEADBAND_RADPS
    moderate_imbalance_ratio: float = 2.0
    strong_imbalance_ratio: float = 4.0


def classify_linear(v: float, thresholds: Thresholds = Thresholds()) -> str:
    if v < -thresholds.stop_threshold_mps:
        return "reverse"
    if v > thresholds.stop_threshold_mps:
        return "forward"
    return "stop"


def classify_angular(omega: float, thresholds: Thresholds = Thresholds()) -> str:
    """Returns "positive" (left_turn) / "straight" / "negative" (right_turn)."""
    if omega > thresholds.turn_deadband_radps:
        return "positive"
    if omega < -thresholds.turn_deadband_radps:
        return "negative"
    return "straight"


def directional_ratio(negative_count: int, positive_count: int) -> float:
    return max(negative_count, positive_count) / max(1, min(negative_count, positive_count))


def validate_action_schema(dataset_metadata: dict) -> str:
    """Returns the schema_version. Raises UnsupportedActionSchemaError for
    anything whose action isn't the body-space [linear, angular] pair this
    tool analyzes -- most notably schema 2.0's per-wheel action, a
    different physical quantity, never mislabeled as linear/angular."""
    action_fields = tuple(dataset_metadata.get("action_fields") or ())
    if action_fields != SUPPORTED_ACTION_FIELDS:
        raise UnsupportedActionSchemaError(
            f"unsupported action_fields={list(action_fields)}; this tool only analyzes "
            f"body-space {list(SUPPORTED_ACTION_FIELDS)} actions (schema 1.0/3.0), not "
            "per-wheel velocity (schema 2.0) or any other action shape."
        )
    return str(dataset_metadata.get("schema_version"))


def load_action_frames_raw(dataset_root: Path, repo_id: str, thresholds: Thresholds = Thresholds()) -> list[dict]:
    """Every frame in the dataset: episode_index, the two raw action
    values, and their classification. No split assignment -- callers
    (analysis: via an existing splits.yaml; the split generator: not at
    all, it's building one) each do that their own way. Reads only the
    action/episode_index columns, never decodes images."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_id, root=dataset_root)
    columns = dataset.hf_dataset.select_columns(["action", "episode_index"])

    frames: list[dict] = []
    for action, episode_index in zip(columns["action"], columns["episode_index"]):
        ep_idx = int(episode_index)
        linear = float(action[0])
        angular = float(action[1])
        frames.append({
            "episode_index": ep_idx,
            "linear_velocity_mps": linear, "angular_velocity_radps": angular,
            "linear_class": classify_linear(linear, thresholds),
            "angular_class": classify_angular(angular, thresholds),
        })
    return frames


def episode_id_for_index(provenance: dict, episode_index: int) -> str:
    return (provenance.get(str(episode_index)) or {}).get("episode_id") or f"episode_{episode_index}"
