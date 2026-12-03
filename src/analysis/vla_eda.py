"""EDA for canonical RoverEpisode / simulated rover data (src/vla/).

Reuses `vla.episode.load_episode` (read-only) for everything
schema-stable (task, metadata, per-step state, timestamps) rather than
re-parsing CSVs by hand. The one thing that genuinely needs raw-CSV
introspection is action-schema detection: schema 2.0 (historical
wheel-velocity) episodes carry `action_left_wheel_velocity_mps`/
`action_right_wheel_velocity_mps` columns, while schema 1.0 (simulation/
fixture) and schema 3.0 (current physical teleop) episodes both carry the
`[linear_velocity_mps, angular_velocity_radps]` columns, which this module
labels LEGACY_VELOCITY_ACTION_SCHEMA_1_0. It reports whichever columns the
on-disk `steps.csv` actually has. It never fabricates one schema's values
from the other and never renames a field to make a plot work.
Wheel-velocity-specific plots are skipped, with a stated reason, for
legacy data.

SUPERSEDED DESIGN DECISION: an earlier revision of schema 2.0 used motor
torque (`action_left_motor_torque_nm`/`action_right_motor_torque_nm`). The
rover builder clarified the motor-control software works in wheel velocity,
not torque, so schema 2.0 was redefined (see src/vla/schemas.py). No real
torque dataset was ever produced, so torque detection/plotting has been
removed from this module rather than kept as dead code.
"""
from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import yaml

from analysis.common import (
    DATA_NOT_YET_AVAILABLE,
    LEGACY_VELOCITY_SCHEMA_LABEL,
    WHEEL_VELOCITY_SCHEMA_LABEL,
    apply_readable_axes,
    descriptive_stats,
    pearson_correlation,
    save_fig,
    temporal_stats,
)
from vla.episode import load_episode
from vla.validation import validate_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]

WHEEL_VELOCITY_ACTION_COLUMNS = ("action_left_wheel_velocity_mps", "action_right_wheel_velocity_mps")
LEGACY_ACTION_COLUMNS = ("action_linear_velocity_mps", "action_angular_velocity_radps")


@dataclass
class ActionSchemaInfo:
    schema: str  # WHEEL_VELOCITY_SCHEMA_LABEL | LEGACY_VELOCITY_SCHEMA_LABEL | "UNKNOWN"
    available_columns: tuple[str, ...] = ()


def detect_action_schema(episodes_dir: Path) -> ActionSchemaInfo:
    """Inspects the first episode's steps.csv header -- never assumes, and
    never mixes schemas silently if episodes within one dataset disagree
    (that would itself be a data-quality issue, reported separately)."""
    episode_dirs = discover_rover_episode_dirs(episodes_dir)
    if not episode_dirs:
        return ActionSchemaInfo(schema="UNKNOWN")
    steps_path = episode_dirs[0] / "steps.csv"
    if not steps_path.is_file():
        return ActionSchemaInfo(schema="UNKNOWN")
    with steps_path.open(encoding="utf-8") as f:
        header = next(csv.reader(f))
    if all(c in header for c in WHEEL_VELOCITY_ACTION_COLUMNS):
        return ActionSchemaInfo(schema=WHEEL_VELOCITY_SCHEMA_LABEL, available_columns=WHEEL_VELOCITY_ACTION_COLUMNS)
    if all(c in header for c in LEGACY_ACTION_COLUMNS):
        return ActionSchemaInfo(schema=LEGACY_VELOCITY_SCHEMA_LABEL, available_columns=LEGACY_ACTION_COLUMNS)
    return ActionSchemaInfo(schema="UNKNOWN", available_columns=tuple(header))


def discover_rover_episode_dirs(episodes_dir: Optional[Path]) -> list[Path]:
    if episodes_dir is None:
        return []
    episodes_dir = Path(episodes_dir)
    if not episodes_dir.is_dir():
        return []
    return sorted(p.parent for p in episodes_dir.glob("*/metadata.yaml"))


def load_episode_summary(episode_dir: Path) -> dict:
    episode = load_episode(episode_dir)
    timestamps = [s.observation.timestamp_s for s in episode.steps]
    duration_s = (timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0.0
    stats = temporal_stats(timestamps)
    return {
        "episode_id": episode.episode_id,
        "source": episode.metadata.source,
        "instruction": episode.task.instruction,
        "object_category": episode.metadata.object_category,
        "object_instance_id": episode.metadata.object_instance_id,
        "environment_id": episode.metadata.environment_id,
        "success": episode.metadata.success,
        "frame_count": len(episode.steps),
        "duration_s": duration_s,
        "mean_hz": stats["mean_hz"],
        "start_configuration_id": episode.metadata.start_configuration_id,
        "target_configuration_id": episode.metadata.target_configuration_id,
    }


def build_episode_table(episodes_dir: Path) -> list[dict]:
    return [load_episode_summary(d) for d in discover_rover_episode_dirs(episodes_dir)]


# --- EDA5: episode-level plots ------------------------------------------------


def plot_episode_duration_histogram(episode_table: list[dict], output_path: Path) -> None:
    durations = [e["duration_s"] for e in episode_table]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(durations, bins=15, edgecolor="black", color="#4C72B0")
    apply_readable_axes(ax, title="Rover episode duration", xlabel="Duration (seconds)", ylabel="Number of episodes")
    save_fig(fig, output_path)


def plot_episode_frame_count_histogram(episode_table: list[dict], output_path: Path) -> None:
    counts = [e["frame_count"] for e in episode_table]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(counts, bins=15, edgecolor="black", color="#55A868")
    apply_readable_axes(ax, title="Rover episode frame count", xlabel="Frames per episode", ylabel="Number of episodes")
    save_fig(fig, output_path)


def instruction_frequency(episode_table: list[dict]) -> list[tuple[str, int]]:
    return Counter(e["instruction"] for e in episode_table).most_common()


def plot_instruction_frequency(episode_table: list[dict], output_path: Path) -> None:
    freq = instruction_frequency(episode_table)
    fig, ax = plt.subplots(figsize=(9, 6))
    names = [f[0] for f in freq][::-1]
    counts = [f[1] for f in freq][::-1]
    ax.barh(names, counts, color="#8172B2")
    apply_readable_axes(ax, title="Rover episode instruction frequency", xlabel="Number of episodes", ylabel="Instruction")
    save_fig(fig, output_path)


def plot_object_category_distribution(episode_table: list[dict], output_path: Path) -> None:
    counts = Counter(e["object_category"] for e in episode_table if e["object_category"])
    items = counts.most_common()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar([i[0] for i in items], [i[1] for i in items], color="#C44E52")
    apply_readable_axes(ax, title="Rover episode object-category distribution", xlabel="Object category", ylabel="Number of episodes")
    save_fig(fig, output_path)


# --- raw per-step action/state rows (schema-aware) ---------------------------


def load_step_rows(episode_dir: Path) -> list[dict]:
    path = Path(episode_dir) / "steps.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_all_step_rows(episodes_dir: Path) -> list[dict]:
    rows = []
    for episode_dir in discover_rover_episode_dirs(episodes_dir):
        for row in load_step_rows(episode_dir):
            row = dict(row)
            row["_episode_id"] = episode_dir.name
            rows.append(row)
    return rows


# --- EDA6: wheel velocity (schema-gated) --------------------------------------


def wheel_velocity_distribution_stats(rows: list[dict], schema_info: ActionSchemaInfo) -> dict:
    if schema_info.schema != WHEEL_VELOCITY_SCHEMA_LABEL:
        return {"available": False, "schema": schema_info.schema, "reason": DATA_NOT_YET_AVAILABLE}
    left = [float(r[WHEEL_VELOCITY_ACTION_COLUMNS[0]]) for r in rows if r.get(WHEEL_VELOCITY_ACTION_COLUMNS[0])]
    right = [float(r[WHEEL_VELOCITY_ACTION_COLUMNS[1]]) for r in rows if r.get(WHEEL_VELOCITY_ACTION_COLUMNS[1])]
    return {"available": True, "left": descriptive_stats(left), "right": descriptive_stats(right)}


def plot_left_right_wheel_velocity_distribution(rows: list[dict], schema_info: ActionSchemaInfo, output_path: Path) -> bool:
    if schema_info.schema != WHEEL_VELOCITY_SCHEMA_LABEL:
        return False
    left = [float(r[WHEEL_VELOCITY_ACTION_COLUMNS[0]]) for r in rows if r.get(WHEEL_VELOCITY_ACTION_COLUMNS[0])]
    right = [float(r[WHEEL_VELOCITY_ACTION_COLUMNS[1]]) for r in rows if r.get(WHEEL_VELOCITY_ACTION_COLUMNS[1])]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(left, bins=20, alpha=0.6, label="left_wheel_velocity_mps", color="#4C72B0")
    ax.hist(right, bins=20, alpha=0.6, label="right_wheel_velocity_mps", color="#C44E52")
    apply_readable_axes(ax, title="Left vs. right wheel velocity distribution", xlabel="Wheel velocity (m/s)", ylabel="Number of frames")
    ax.legend()
    save_fig(fig, output_path)
    return True


def plot_differential_wheel_velocity_distribution(rows: list[dict], schema_info: ActionSchemaInfo, output_path: Path) -> bool:
    if schema_info.schema != WHEEL_VELOCITY_SCHEMA_LABEL:
        return False
    diffs = [
        float(r[WHEEL_VELOCITY_ACTION_COLUMNS[0]]) - float(r[WHEEL_VELOCITY_ACTION_COLUMNS[1]])
        for r in rows if r.get(WHEEL_VELOCITY_ACTION_COLUMNS[0]) and r.get(WHEEL_VELOCITY_ACTION_COLUMNS[1])
    ]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(diffs, bins=20, edgecolor="black", color="#55A868")
    apply_readable_axes(ax, title="Differential wheel velocity (left - right)", xlabel="Differential wheel velocity (m/s)", ylabel="Number of frames")
    save_fig(fig, output_path)
    return True


def plot_left_vs_right_wheel_velocity_scatter(rows: list[dict], schema_info: ActionSchemaInfo, output_path: Path) -> bool:
    if schema_info.schema != WHEEL_VELOCITY_SCHEMA_LABEL:
        return False
    left = [float(r[WHEEL_VELOCITY_ACTION_COLUMNS[0]]) for r in rows if r.get(WHEEL_VELOCITY_ACTION_COLUMNS[0])]
    right = [float(r[WHEEL_VELOCITY_ACTION_COLUMNS[1]]) for r in rows if r.get(WHEEL_VELOCITY_ACTION_COLUMNS[1])]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(left, right, s=8, alpha=0.4, color="#4C72B0")
    apply_readable_axes(ax, title="Left vs. right wheel velocity", xlabel="left_wheel_velocity_mps", ylabel="right_wheel_velocity_mps")
    save_fig(fig, output_path)
    return True


def wheel_velocity_outliers(rows: list[dict], schema_info: ActionSchemaInfo) -> dict:
    """Descriptive-only outlier count per wheel, via the standard 1.5*IQR
    rule -- not a pass/fail safety check (see vla.validation's
    WheelVelocityActionBounds for that, enforced only once hardware limits
    are configured)."""
    if schema_info.schema != WHEEL_VELOCITY_SCHEMA_LABEL:
        return {"available": False, "schema": schema_info.schema, "reason": DATA_NOT_YET_AVAILABLE}

    def _outlier_count(values: list[float]) -> Optional[int]:
        if len(values) < 4:
            return None
        stats = descriptive_stats(values)
        iqr = stats["p75"] - stats["p25"]
        lo, hi = stats["p25"] - 1.5 * iqr, stats["p75"] + 1.5 * iqr
        return sum(1 for v in values if v < lo or v > hi)

    left = [float(r[WHEEL_VELOCITY_ACTION_COLUMNS[0]]) for r in rows if r.get(WHEEL_VELOCITY_ACTION_COLUMNS[0])]
    right = [float(r[WHEEL_VELOCITY_ACTION_COLUMNS[1]]) for r in rows if r.get(WHEEL_VELOCITY_ACTION_COLUMNS[1])]
    return {
        "available": True, "total_frames": len(left),
        "left_outliers": _outlier_count(left), "right_outliers": _outlier_count(right),
    }


# --- EDA7: state/action relationships (schema-gated) -------------------------


def plot_linear_velocity_vs_mean_wheel_velocity(rows: list[dict], schema_info: ActionSchemaInfo, output_path: Path) -> Optional[float]:
    """Returns the Pearson r (descriptive only) if plotted, None if wheel
    velocity data isn't available."""
    if schema_info.schema != WHEEL_VELOCITY_SCHEMA_LABEL:
        return None
    state_velocities, mean_wheel_velocities = [], []
    for r in rows:
        if not (r.get("linear_velocity_mps") and r.get(WHEEL_VELOCITY_ACTION_COLUMNS[0]) and r.get(WHEEL_VELOCITY_ACTION_COLUMNS[1])):
            continue
        state_velocities.append(float(r["linear_velocity_mps"]))
        mean_wheel_velocities.append((float(r[WHEEL_VELOCITY_ACTION_COLUMNS[0]]) + float(r[WHEEL_VELOCITY_ACTION_COLUMNS[1]])) / 2)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(state_velocities, mean_wheel_velocities, s=8, alpha=0.4, color="#55A868")
    apply_readable_axes(ax, title="State linear velocity vs. mean commanded wheel velocity",
                        xlabel="linear_velocity_mps (state)", ylabel="mean wheel velocity (m/s, action)")
    save_fig(fig, output_path)
    return pearson_correlation(state_velocities, mean_wheel_velocities)


def plot_angular_velocity_vs_differential_wheel_velocity(rows: list[dict], schema_info: ActionSchemaInfo, output_path: Path) -> Optional[float]:
    if schema_info.schema != WHEEL_VELOCITY_SCHEMA_LABEL:
        return None
    omegas, diffs = [], []
    for r in rows:
        if not (r.get("angular_velocity_radps") and r.get(WHEEL_VELOCITY_ACTION_COLUMNS[0]) and r.get(WHEEL_VELOCITY_ACTION_COLUMNS[1])):
            continue
        omegas.append(float(r["angular_velocity_radps"]))
        diffs.append(float(r[WHEEL_VELOCITY_ACTION_COLUMNS[0]]) - float(r[WHEEL_VELOCITY_ACTION_COLUMNS[1]]))
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(omegas, diffs, s=8, alpha=0.4, color="#C44E52")
    apply_readable_axes(ax, title="State angular velocity vs. differential wheel velocity",
                        xlabel="angular_velocity_radps (state)", ylabel="differential wheel velocity (m/s, action)")
    save_fig(fig, output_path)
    return pearson_correlation(omegas, diffs)


# --- EDA8: action balance (schema-aware classification) ---------------------


@dataclass(frozen=True)
class ActionBalanceThresholds:
    """Configurable, not magic numbers -- defaults match
    src/vla/evaluation.py's own stop/turn thresholds for the legacy
    velocity schema so EDA and evaluation agree on what "stop" means."""
    stop_linear_mps: float = 0.05
    stop_angular_radps: float = 0.05
    turn_deadband_radps: float = 0.05
    stop_wheel_velocity_mps: float = 0.05
    turn_deadband_wheel_velocity_mps: float = 0.05


def classify_action_legacy(v: float, omega: float, thresholds: ActionBalanceThresholds) -> str:
    if abs(v) <= thresholds.stop_linear_mps and abs(omega) <= thresholds.stop_angular_radps:
        return "STOP"
    if v > thresholds.stop_linear_mps and abs(omega) <= thresholds.turn_deadband_radps:
        return "FORWARD_STRAIGHT"
    if v < -thresholds.stop_linear_mps and abs(omega) <= thresholds.turn_deadband_radps:
        return "REVERSE"
    if omega > thresholds.turn_deadband_radps:
        return "LEFT_TURN"
    if omega < -thresholds.turn_deadband_radps:
        return "RIGHT_TURN"
    return "OTHER"


def classify_action_wheel_velocity(left: float, right: float, thresholds: ActionBalanceThresholds) -> str:
    """Schema 2.0 classification, per the canonical positive-forward sign
    convention only -- no other hardware assumption is hard-coded.

    STOP: both wheels within stop_wheel_velocity_mps of zero.
    SPIN_LEFT/SPIN_RIGHT: wheels turning in opposite directions (a pivot,
    checked before FORWARD_STRAIGHT/REVERSE since it is never "approximately
    equal" in the same-sign sense those use).
    FORWARD_STRAIGHT/REVERSE: both wheels the same sign and approximately
    equal (within turn_deadband_wheel_velocity_mps).
    LEFT_TURN/RIGHT_TURN: whichever wheel is faster, for any other
    differential-drive combination.
    """
    stop = thresholds.stop_wheel_velocity_mps
    deadband = thresholds.turn_deadband_wheel_velocity_mps
    if abs(left) <= stop and abs(right) <= stop:
        return "STOP"
    if left < 0 and right > 0:
        return "SPIN_LEFT"
    if left > 0 and right < 0:
        return "SPIN_RIGHT"
    diff = left - right
    if left > 0 and right > 0 and abs(diff) <= deadband:
        return "FORWARD_STRAIGHT"
    if left < 0 and right < 0 and abs(diff) <= deadband:
        return "REVERSE"
    if right > left:
        return "LEFT_TURN"
    if left > right:
        return "RIGHT_TURN"
    return "OTHER"


def action_balance(rows: list[dict], schema_info: ActionSchemaInfo, thresholds: Optional[ActionBalanceThresholds] = None) -> dict:
    thresholds = thresholds or ActionBalanceThresholds()
    classes: list[str] = []
    if schema_info.schema == WHEEL_VELOCITY_SCHEMA_LABEL:
        for r in rows:
            if r.get(WHEEL_VELOCITY_ACTION_COLUMNS[0]) and r.get(WHEEL_VELOCITY_ACTION_COLUMNS[1]):
                classes.append(classify_action_wheel_velocity(float(r[WHEEL_VELOCITY_ACTION_COLUMNS[0]]), float(r[WHEEL_VELOCITY_ACTION_COLUMNS[1]]), thresholds))
    elif schema_info.schema == LEGACY_VELOCITY_SCHEMA_LABEL:
        for r in rows:
            if r.get(LEGACY_ACTION_COLUMNS[0]) and r.get(LEGACY_ACTION_COLUMNS[1]):
                classes.append(classify_action_legacy(float(r[LEGACY_ACTION_COLUMNS[0]]), float(r[LEGACY_ACTION_COLUMNS[1]]), thresholds))
    else:
        return {"available": False, "schema": schema_info.schema, "reason": DATA_NOT_YET_AVAILABLE}

    total = len(classes)
    counts = Counter(classes)
    return {
        "available": True, "schema": schema_info.schema, "total_frames": total,
        "counts": dict(counts),
        "percentages": {k: (v / total * 100 if total else None) for k, v in counts.items()},
    }


def plot_action_balance(balance: dict, output_path: Path) -> bool:
    if not balance.get("available"):
        return False
    order = ["STOP", "FORWARD_STRAIGHT", "LEFT_TURN", "RIGHT_TURN", "SPIN_LEFT", "SPIN_RIGHT", "REVERSE", "OTHER"]
    counts = [balance["counts"].get(k, 0) for k in order]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(order, counts, color="#4C72B0")
    apply_readable_axes(ax, title=f"Action balance ({balance['schema']})", xlabel="Action class", ylabel="Number of frames")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    save_fig(fig, output_path)
    return True


# --- EDA9: temporal quality ----------------------------------------------------


def all_episode_delta_ts(episodes_dir: Path) -> list[float]:
    deltas = []
    for episode_dir in discover_rover_episode_dirs(episodes_dir):
        episode = load_episode(episode_dir)
        timestamps = [s.observation.timestamp_s for s in episode.steps]
        deltas.extend(b - a for a, b in zip(timestamps, timestamps[1:]))
    return deltas


def plot_delta_t_distribution(deltas: list[float], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(deltas, bins=20, edgecolor="black", color="#8172B2")
    apply_readable_axes(ax, title="Rover episode timestep (delta t) distribution", xlabel="Delta t (seconds)", ylabel="Number of steps")
    save_fig(fig, output_path)


# --- EDA10: splits -------------------------------------------------------------


def load_split_manifest(splits_path: Path) -> dict:
    splits_path = Path(splits_path)
    if not splits_path.is_file():
        return {}
    return yaml.safe_load(splits_path.read_text(encoding="utf-8")) or {}


def split_summary(episodes_dir: Path, splits_path: Path) -> dict:
    manifest = load_split_manifest(splits_path)
    episode_table = {e["episode_id"]: e for e in build_episode_table(episodes_dir)}

    summary = {}
    seen: dict[str, str] = {}
    leakage: list[str] = []
    for split_name, episode_ids in manifest.items():
        rows = [episode_table[eid] for eid in episode_ids if eid in episode_table]
        for eid in episode_ids:
            if eid in seen:
                leakage.append(eid)
            seen[eid] = split_name
        summary[split_name] = {
            "episodes": len(episode_ids),
            "frames": sum(r["frame_count"] for r in rows),
            "unique_objects": len({r["object_category"] for r in rows if r["object_category"]}),
            "unique_environments": len({r["environment_id"] for r in rows if r["environment_id"]}),
            "unique_instructions": len({r["instruction"] for r in rows}),
            "success_count": sum(1 for r in rows if r["success"] is True),
            "failure_count": sum(1 for r in rows if r["success"] is False),
        }
    return {"splits": summary, "leaked_episode_ids": leakage, "has_leakage": bool(leakage)}


def plot_split_comparison(summary: dict, output_path: Path) -> None:
    splits = summary["splits"]
    if not splits:
        return
    names = list(splits.keys())
    episodes = [splits[n]["episodes"] for n in names]
    frames = [splits[n]["frames"] for n in names]

    fig, ax1 = plt.subplots(figsize=(9, 5))
    x = range(len(names))
    width = 0.35
    ax1.bar([i - width / 2 for i in x], episodes, width, label="episodes", color="#4C72B0")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(names)
    apply_readable_axes(ax1, title="Train/validation/test split comparison", xlabel="Split", ylabel="Episodes")
    ax2 = ax1.twinx()
    ax2.bar([i + width / 2 for i in x], frames, width, label="frames", color="#C44E52")
    ax2.set_ylabel("Frames")
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")
    save_fig(fig, output_path)


def validate_rover_dataset(episodes_dir: Path) -> dict:
    """Thin pass-through to vla.validation.validate_dataset (read-only,
    already-stable code) -- EDA reports the same validity this project's
    own validator reports, rather than a second opinion."""
    return validate_dataset(episodes_dir)


# --- SmolVLA reference (arm) dataset -- software validation only ------------


def load_reference_dataset_summary(repo_id: str = "lerobot/svla_so100_pickplace") -> dict:
    """Documents the smoke-test (software-validation) dataset only. This is a
    6-DoF robot ARM dataset, never rover evidence -- every caller must
    label output with common.REFERENCE_ARM_LABEL. Returns
    {"available": False, ...} rather than raising if lerobot isn't
    installed or the dataset isn't cached/reachable -- this whole section
    is optional context, not a hard EDA dependency."""
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        return {"available": False, "reason": f"lerobot not importable: {exc}"}

    try:
        dataset = LeRobotDataset(repo_id)
    except Exception as exc:  # noqa: BLE001 -- any Hub/cache failure is equally "not available" for EDA purposes
        return {"available": False, "reason": f"could not load {repo_id}: {exc}"}

    sample = dataset[0]
    camera_keys = [k for k in sample if k.startswith("observation.images")]
    action_dim = int(sample["action"].shape[0]) if hasattr(sample.get("action"), "shape") else None
    state_dim = int(sample["observation.state"].shape[0]) if hasattr(sample.get("observation.state"), "shape") else None

    # Pull the "action" column directly from the underlying parquet-backed
    # HF dataset rather than dataset[i] -- the latter decodes every video
    # frame per sample too, which is needlessly slow for an action-only
    # summary and isn't needed here at all.
    action_values = [[float(x) for x in a] for a in dataset.hf_dataset.select_columns(["action"])["action"]]

    return {
        "available": True, "repo_id": repo_id,
        "episode_count": dataset.num_episodes, "frame_count": dataset.num_frames,
        "camera_keys": camera_keys, "action_dim": action_dim, "state_dim": state_dim,
        "action_sample_stats": [descriptive_stats([a[i] for a in action_values]) for i in range(action_dim)] if action_dim else None,
    }
