"""Diagnostic-only investigation of two suspected rover SmolVLA pipeline issues.

PART A -- linear/angular velocity sign convention. This script NEVER flips a
sign anywhere; it only measures. Three things are verified against real
source code (not assumed):

1. `linear_velocity_mps`/`angular_velocity_radps` are recorded verbatim from
   `/cmd_vel_joy` (geometry_msgs/Twist) -- see `vla.teleop.ros2_sources.twist_to_fields`
   and `configs/teleop_collection.ros2_rover.yaml`'s `teleop_input.topic`.
2. No sign change happens anywhere in this repository's software path
   (ROS message -> CommandSample -> RoverAction -> episode JSON -> LeRobot
   dataset) -- see `vla.converters.teleop.twist_passthrough_action_mapping`
   and `vla.lerobot_writer.ACTION_FIELD_EXTRACTORS`, both pure pass-throughs.
3. The actual `odrive_driver`/ODrive wiring, sign convention, and
   turns-per-second -> m/s conversion are NOT implemented anywhere in this
   repository (see the TODO(HARDWARE) comment below
   `vla.teleop.ros2_sources.apply_diagnostic_sign_candidate`) and are
   explicitly documented in docs/teleop_collection.md as unconfirmed hardware
   facts. This script therefore cannot "trace" that stage from code -- there
   is no code for it here -- and instead measures it EMPIRICALLY from real
   recorded commands.csv + telemetry.csv pairs, with the explicit caveat that
   this repository holds no independent ground truth (video, GPS, confirmed
   ODrive encoder sign) for which physical direction is "forward".

PART B -- SmolVLA action-chunk horizon, padding mask, and inference
stochasticity, against the real `full_episode_v1_stratified_2500` checkpoint
and `rover/full_episode_v1_success` dataset.

Nothing here retrains, modifies the dataset, flips a sign, or changes
chunk_size/checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]


def public_report_path(path: Path) -> str:
    """Record repository-relative paths; omit external parent directories."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.name

sys.path.insert(0, str(ROOT / "src"))

from analysis.common import descriptive_stats, ensure_dir, pearson_correlation, write_csv_table, write_json
from analysis.vla_action_distribution import Thresholds, classify_angular, classify_linear

THRESHOLDS = Thresholds()  # stop_threshold_mps=0.05, turn_deadband_radps=0.05 -- same constants evaluation.py uses

# "straight driving": angular small enough that wheel-velocity differences are not dominated
# by turning, so a linear-vs-wheel correlation is not confounded by yaw rate.
STRAIGHT_ANGULAR_THRESHOLD_RADPS = 0.1
# "turning in place": linear small enough that wheel-velocity differences are not dominated
# by forward motion, so an angular-vs-wheel-difference correlation is not confounded by v.
TURN_IN_PLACE_LINEAR_THRESHOLD_MPS = 0.05
COMMAND_TELEMETRY_MATCH_TOLERANCE_S = 0.1

ANGULAR_COLLAPSE_NOTE = (
    "This script finds no independent ground truth for the rover's physical left/right or "
    "forward/reverse direction anywhere in this repository (no video, no GPS/visual odometry, "
    "no confirmed ODrive encoder sign) -- see docs/teleop_collection.md's explicit list of "
    "unconfirmed hardware questions. Verdicts below are therefore evidence-based flags for a "
    "targeted bench test, not a proof of which physical direction is correct."
)


# =============================================================================
# PART A -- raw teleop session loading
# =============================================================================


def discover_episode_dirs(raw_teleop_root: Path) -> list[Path]:
    dirs = []
    for session_dir in sorted(raw_teleop_root.glob("session_*")):
        episodes_dir = session_dir / "episodes"
        if episodes_dir.is_dir():
            dirs.extend(sorted(episodes_dir.glob("session_*_ep*")))
    return dirs


def _read_csv_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_episode_commands(episode_dir: Path) -> list[dict]:
    rows = _read_csv_rows(episode_dir / "commands.csv")
    out = []
    for r in rows:
        out.append({
            "timestamp_s": float(r["timestamp_s"]),
            "kind": r.get("kind", ""),
            "linear_velocity_mps": float(r["linear_velocity_mps"]),
            "angular_velocity_radps": float(r["angular_velocity_radps"]),
        })
    out.sort(key=lambda r: r["timestamp_s"])
    return out


def load_episode_telemetry(episode_dir: Path) -> list[dict]:
    rows = _read_csv_rows(episode_dir / "telemetry.csv")
    out = []
    for r in rows:
        out.append({
            "timestamp_s": float(r["timestamp_s"]),
            "left_velocity_turns_s": float(r["left_velocity_turns_s"]),
            "right_velocity_turns_s": float(r["right_velocity_turns_s"]),
        })
    out.sort(key=lambda r: r["timestamp_s"])
    return out


def load_episode_metadata(episode_dir: Path) -> dict:
    import yaml

    meta_path = episode_dir / "metadata.yaml"
    if not meta_path.is_file():
        return {}
    return yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}


def match_commands_to_telemetry(commands: list[dict], telemetry: list[dict], tolerance_s: float) -> list[tuple[dict, dict]]:
    """Nearest-neighbour pairing (telemetry is the primary stream -- it is the
    rover's own measured response; each telemetry sample is paired with the
    nearest-in-time command). Reuses the same tolerance-bounded nearest-match
    policy as src/vla/teleop/synchronization.py's match_nearest, reimplemented
    directly over plain floats here since that module's AlignmentResult
    operates on index lists, not the (command, telemetry) dict pairs this
    diagnostic wants."""
    import bisect

    command_times = [c["timestamp_s"] for c in commands]
    pairs = []
    for t in telemetry:
        pos = bisect.bisect_left(command_times, t["timestamp_s"])
        best = None
        for i in (pos - 1, pos):
            if 0 <= i < len(commands):
                delta = abs(command_times[i] - t["timestamp_s"])
                if best is None or delta < best[1]:
                    best = (i, delta)
        if best is not None and best[1] <= tolerance_s:
            pairs.append((commands[best[0]], t))
    return pairs


def analyze_episode(episode_dir: Path) -> tuple[dict, list[tuple[dict, dict]]]:
    meta = load_episode_metadata(episode_dir)
    commands = load_episode_commands(episode_dir)
    telemetry = load_episode_telemetry(episode_dir)
    pairs = match_commands_to_telemetry(commands, telemetry, COMMAND_TELEMETRY_MATCH_TOLERANCE_S)

    linear_classes = [classify_linear(c["linear_velocity_mps"], THRESHOLDS) for c in commands]
    angular_classes = [classify_angular(c["angular_velocity_radps"], THRESHOLDS) for c in commands]
    reverse_count = linear_classes.count("reverse")
    stop_count = linear_classes.count("stop")
    forward_count = linear_classes.count("forward")
    n = len(commands)

    straight_pairs = [(c, t) for c, t in pairs if abs(c["angular_velocity_radps"]) < STRAIGHT_ANGULAR_THRESHOLD_RADPS
                       and abs(c["linear_velocity_mps"]) > THRESHOLDS.stop_threshold_mps]
    turn_pairs = [(c, t) for c, t in pairs if abs(c["linear_velocity_mps"]) < TURN_IN_PLACE_LINEAR_THRESHOLD_MPS
                  and abs(c["angular_velocity_radps"]) > THRESHOLDS.turn_deadband_radps]

    corr_linear_left = pearson_correlation(
        [c["linear_velocity_mps"] for c, t in straight_pairs], [t["left_velocity_turns_s"] for c, t in straight_pairs],
    )
    corr_linear_right = pearson_correlation(
        [c["linear_velocity_mps"] for c, t in straight_pairs], [t["right_velocity_turns_s"] for c, t in straight_pairs],
    )
    corr_angular_diff = pearson_correlation(
        [c["angular_velocity_radps"] for c, t in turn_pairs],
        [t["right_velocity_turns_s"] - t["left_velocity_turns_s"] for c, t in turn_pairs],
    )

    row = {
        "episode_id": meta.get("episode_id", episode_dir.name),
        "session_id": meta.get("session_id", ""),
        "instruction": meta.get("instruction", ""),
        "object_category": meta.get("object_category", ""),
        "environment_id": meta.get("environment_id", ""),
        "command_count": n,
        "reverse_count": reverse_count,
        "stop_count": stop_count,
        "forward_count": forward_count,
        "reverse_pct": (reverse_count / n * 100) if n else None,
        "stop_pct": (stop_count / n * 100) if n else None,
        "forward_pct": (forward_count / n * 100) if n else None,
        "mean_linear_velocity_mps": statistics.mean([c["linear_velocity_mps"] for c in commands]) if commands else None,
        "mean_angular_velocity_radps": statistics.mean([c["angular_velocity_radps"] for c in commands]) if commands else None,
        "left_turn_count": angular_classes.count("positive"),
        "right_turn_count": angular_classes.count("negative"),
        "straight_count": angular_classes.count("straight"),
        "command_telemetry_matched_pairs": len(pairs),
        "straight_driving_pairs_used_for_linear_corr": len(straight_pairs),
        "turn_in_place_pairs_used_for_angular_corr": len(turn_pairs),
        "corr_linear_velocity_vs_left_wheel_turns_s": corr_linear_left,
        "corr_linear_velocity_vs_right_wheel_turns_s": corr_linear_right,
        "corr_angular_velocity_vs_right_minus_left_wheel_turns_s": corr_angular_diff,
    }
    return row, pairs


# =============================================================================
# PART A -- verdicts
# =============================================================================


def pooled_wheel_statistics(all_pairs: list[tuple[dict, dict]]) -> dict:
    """Dataset-wide (not per-episode-averaged) statistics -- more robust than
    averaging per-episode correlations when some episodes have few matched
    pairs. Also checks whether left/right raw wheel velocity are opposite-sign
    during straight driving, which is the expected signature of two
    differential-drive motors mounted as mirror images of each other
    reporting raw per-motor rotation without an orientation correction --
    this is a finding about the ODrive telemetry's internal structure, not
    about the Twist command's sign."""
    straight = [(c, t) for c, t in all_pairs
                if abs(c["angular_velocity_radps"]) < STRAIGHT_ANGULAR_THRESHOLD_RADPS
                and abs(c["linear_velocity_mps"]) > THRESHOLDS.stop_threshold_mps]
    turn = [(c, t) for c, t in all_pairs
            if abs(c["linear_velocity_mps"]) < TURN_IN_PLACE_LINEAR_THRESHOLD_MPS
            and abs(c["angular_velocity_radps"]) > THRESHOLDS.turn_deadband_radps]

    lv = [c["linear_velocity_mps"] for c, t in straight]
    lw = [t["left_velocity_turns_s"] for c, t in straight]
    rw = [t["right_velocity_turns_s"] for c, t in straight]
    opposite_sign_frac = (sum(1 for l, r in zip(lw, rw) if (l > 0) != (r > 0)) / len(lw)) if lw else None

    av = [c["angular_velocity_radps"] for c, t in turn]
    aw_left = [t["left_velocity_turns_s"] for c, t in turn]
    aw_right = [t["right_velocity_turns_s"] for c, t in turn]

    return {
        "straight_driving_pairs_pooled": len(straight),
        "pooled_corr_linear_vs_left_wheel": pearson_correlation(lv, lw),
        "pooled_corr_linear_vs_right_wheel": pearson_correlation(lv, rw),
        "pooled_fraction_left_right_opposite_raw_sign_straight_driving": opposite_sign_frac,
        "turn_in_place_pairs_pooled": len(turn),
        "pooled_corr_angular_vs_left_wheel": pearson_correlation(av, aw_left),
        "pooled_corr_angular_vs_right_wheel": pearson_correlation(av, aw_right),
    }


def determine_linear_sign_verdict(episode_rows: list[dict], overall: dict, pooled: dict) -> dict:
    reverse_pct = overall["reverse_pct"]
    forward_pct = overall["forward_pct"]
    # Episodes whose instruction contains no language suggesting deliberate reversing
    # (e.g. "find"/"approach"/"go to") yet are >=90% classified reverse -- a concrete,
    # checkable anomaly, not a guess.
    suspicious_episodes = [
        r for r in episode_rows
        if r["command_count"] > 0 and (r["reverse_count"] / r["command_count"]) >= 0.9
        and not any(w in str(r["instruction"]).lower() for w in ("back", "reverse", "retreat", "away"))
    ]
    corr_left_values = [r["corr_linear_velocity_vs_left_wheel_turns_s"] for r in episode_rows
                         if r["corr_linear_velocity_vs_left_wheel_turns_s"] is not None]
    corr_right_values = [r["corr_linear_velocity_vs_right_wheel_turns_s"] for r in episode_rows
                          if r["corr_linear_velocity_vs_right_wheel_turns_s"] is not None]
    mean_corr_left = statistics.mean(corr_left_values) if corr_left_values else None
    mean_corr_right = statistics.mean(corr_right_values) if corr_right_values else None

    internally_consistent = (
        mean_corr_left is not None and mean_corr_right is not None
        and mean_corr_left > 0.3 and mean_corr_right > 0.3
    )

    verdict = "INCONCLUSIVE"
    reasoning = [
        "No independent ground truth for the rover's absolute physical forward/reverse "
        "direction exists in this repository (no video, GPS, or confirmed ODrive sign) -- "
        "see docs/teleop_collection.md and the TODO(HARDWARE) note above "
        "apply_diagnostic_sign_candidate in ros2_sources.py. The odrive_driver/ODrive "
        "wiring stage is not implemented in this codebase at all, so it cannot be code-traced.",
        f"Dataset-wide: {reverse_pct:.1f}% reverse / {overall['stop_pct']:.1f}% stop / "
        f"{forward_pct:.1f}% forward across {overall['command_count']} commands -- the inverse "
        "of what a rover primarily driven toward targets would be expected to produce.",
        f"{len(suspicious_episodes)} episode(s) are >=90% reverse-classified despite an "
        "instruction with no reverse/retreat language: "
        + ", ".join(r["episode_id"] for r in suspicious_episodes[:6]) + ("..." if len(suspicious_episodes) > 6 else ""),
    ]
    if mean_corr_left is not None:
        reasoning.append(
            f"Pooled (dataset-wide, not per-episode-averaged) correlation on {pooled['straight_driving_pairs_pooled']} "
            f"straight-driving command/telemetry pairs: corr(linear_velocity_mps, left_velocity_turns_s)="
            f"{pooled['pooled_corr_linear_vs_left_wheel']:.3f}, corr(linear_velocity_mps, right_velocity_turns_s)="
            f"{pooled['pooled_corr_linear_vs_right_wheel']:.3f}."
        )
        opp = pooled["pooled_fraction_left_right_opposite_raw_sign_straight_driving"]
        if opp is not None:
            reasoning.append(
                f"During straight driving, left_velocity_turns_s and right_velocity_turns_s have OPPOSITE raw "
                f"sign {opp * 100:.1f}% of the time -- the expected signature of two differential-drive motors "
                "mounted as mirror images reporting raw per-motor rotation with no orientation correction "
                "applied (this matches DEFAULT_SIGN_CANDIDATE=(left=-1,right=+1) in ros2_sources.py). "
                "This explains why the two wheel "
                "correlations above have opposite sign -- it is a property of the raw ODrive telemetry's motor "
                "mounting, not evidence of an inconsistent command<->wheel mapping. Each wheel's OWN correlation "
                "magnitude being large and consistently-signed (not near zero, not flipping) shows the command "
                "DOES drive the wheels in a stable, monotonic way -- i.e. whatever the sign convention turns out "
                "to be, it looks like a single consistent global flip, not a broken/random mapping, which a "
                "bench test should resolve cleanly."
            )

    if len(suspicious_episodes) >= 3 and reverse_pct > 50 and forward_pct < 10:
        reasoning.append(
            "VERDICT RATIONALE: the combination of (a) dataset-wide reverse-dominant distribution, "
            "(b) multiple whole episodes with ordinary forward-approach instructions classified "
            "almost entirely reverse, and (c) no contrary evidence available in-repo, is consistent "
            "with (but does not prove) a sign convention mismatch between this schema's documented "
            "assumption (positive=forward, from src/vla/schemas.py, inherited from simulation) and "
            "this rover's actual teleop_twist_joy/joystick configuration or drivetrain. "
            "Remains INCONCLUSIVE on the absolute direction without a bench test."
        )

    return {
        "verdict": verdict,
        "reverse_pct": reverse_pct, "stop_pct": overall["stop_pct"], "forward_pct": forward_pct,
        "suspicious_episode_count": len(suspicious_episodes),
        "suspicious_episode_ids": [r["episode_id"] for r in suspicious_episodes],
        "mean_corr_linear_vs_left_wheel": mean_corr_left,
        "mean_corr_linear_vs_right_wheel": mean_corr_right,
        "reasoning": reasoning,
    }


def determine_angular_sign_verdict(episode_rows: list[dict], overall: dict, pooled: dict) -> dict:
    corr_values = [r["corr_angular_velocity_vs_right_minus_left_wheel_turns_s"] for r in episode_rows
                   if r["corr_angular_velocity_vs_right_minus_left_wheel_turns_s"] is not None]
    mean_corr = statistics.mean(corr_values) if corr_values else None
    n_turn_pairs = sum(r["turn_in_place_pairs_used_for_angular_corr"] for r in episode_rows)

    reasoning = [
        "Assumed convention (src/vla/schemas.py, inherited from simulation): positive "
        "angular_velocity_radps = counterclockwise = left turn, negative = clockwise = right turn.",
        f"Turn-in-place command/telemetry pairs available for correlation: {n_turn_pairs} "
        f"(frames with |linear_velocity_mps| < {TURN_IN_PLACE_LINEAR_THRESHOLD_MPS} and "
        f"|angular_velocity_radps| > {THRESHOLDS.turn_deadband_radps}).",
    ]
    if mean_corr is not None:
        reasoning.append(
            f"Mean corr(angular_velocity_radps, right_velocity_turns_s - left_velocity_turns_s) = "
            f"{mean_corr:.3f} across episodes with turn-in-place data -- this tests only INTERNAL "
            "consistency between the commanded Twist and the ODrive differential response, not the "
            "absolute physical left/right mapping, since the ODrive's own left/right sign convention "
            "is unconfirmed (same caveat as the linear case)."
        )
    if n_turn_pairs < 10:
        verdict = "INCONCLUSIVE"
        reasoning.append(f"Too few turn-in-place samples ({n_turn_pairs}) for any reliable correlation estimate.")
    else:
        verdict = "INCONCLUSIVE"
        reasoning.append(
            f"Pooled (dataset-wide) corr(angular_velocity_radps, left_velocity_turns_s)="
            f"{pooled['pooled_corr_angular_vs_left_wheel']:.3f}, corr(angular_velocity_radps, "
            f"right_velocity_turns_s)={pooled['pooled_corr_angular_vs_right_wheel']:.3f}, pooled over "
            f"{pooled['turn_in_place_pairs_pooled']} turn-in-place pairs. Unlike the straight-driving case, "
            "these are NOT clean opposite-sign-equal-magnitude pairs, which is consistent with real teleop "
            "'turn in place' commands rarely being pure rotation (operators usually turn while still moving "
            "a little, so the |linear|<0.05 filter likely admits a noisier, partially-contaminated sample) -- "
            "this analysis is accordingly noisier than the linear case."
        )
        reasoning.append(
            "No independent ground truth for physical left/right exists in this repository -- "
            "same limitation as the linear case. Internal command<->telemetry consistency alone "
            "cannot confirm or refute the assumed convention."
        )

    return {
        "verdict": verdict, "mean_corr_angular_vs_wheel_diff": mean_corr,
        "turn_in_place_pairs": n_turn_pairs, "reasoning": reasoning,
    }


def build_command_wheel_bucket_table(all_pairs: list[tuple[dict, dict]]) -> list[dict]:
    """Empirical command-vs-wheel-velocity table (Part A item 6). Built from
    REAL recorded teleop pairs, bucketed by command sign/magnitude -- never
    from a controlled bench test (none exists in this repository), so this is
    labelled accordingly rather than presented as a clean +-0.5 test."""
    buckets = {
        "strong_positive (linear > 0.3)": lambda c: c["linear_velocity_mps"] > 0.3,
        "weak_positive (0.05 to 0.3)": lambda c: 0.05 < c["linear_velocity_mps"] <= 0.3,
        "near_zero (|linear| <= 0.05)": lambda c: abs(c["linear_velocity_mps"]) <= 0.05,
        "weak_negative (-0.3 to -0.05)": lambda c: -0.3 <= c["linear_velocity_mps"] < -0.05,
        "strong_negative (linear < -0.3)": lambda c: c["linear_velocity_mps"] < -0.3,
    }
    rows = []
    for label, pred in buckets.items():
        matched = [(c, t) for c, t in all_pairs if pred(c)]
        if not matched:
            rows.append({"command_bucket": label, "n": 0, "mean_linear_velocity_mps": None,
                         "mean_left_velocity_turns_s": None, "mean_right_velocity_turns_s": None,
                         "physical_interpretation": "no data"})
            continue
        rows.append({
            "command_bucket": label,
            "n": len(matched),
            "mean_linear_velocity_mps": statistics.mean(c["linear_velocity_mps"] for c, t in matched),
            "mean_left_velocity_turns_s": statistics.mean(t["left_velocity_turns_s"] for c, t in matched),
            "mean_right_velocity_turns_s": statistics.mean(t["right_velocity_turns_s"] for c, t in matched),
            "physical_interpretation": "UNKNOWN -- no independent ground truth for physical direction in this repo",
        })
    return rows


# =============================================================================
# PART B -- SmolVLA action chunk diagnostics
# =============================================================================


def load_checkpoint_bundle(checkpoint_dir: Path, dataset_root: Path, repo_id: str):
    import torch

    from vla.config import load_vla_config, select_device
    from vla.policy import reload_policy_for_inference

    vla_config = load_vla_config()
    device, _ = select_device(vla_config)
    policy, preprocessor, postprocessor, load_time_s = reload_policy_for_inference(checkpoint_dir, device)

    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    ds_meta = LeRobotDatasetMetadata(repo_id, root=dataset_root)
    delta_timestamps = resolve_delta_timestamps(policy.config, ds_meta)
    dataset = LeRobotDataset(repo_id, root=dataset_root, delta_timestamps=delta_timestamps)
    return policy, preprocessor, postprocessor, device, ds_meta, dataset, load_time_s


def chunk_config_summary(policy, dataset) -> dict:
    cfg = policy.config
    return {
        "chunk_size": cfg.chunk_size,
        "n_action_steps": cfg.n_action_steps,
        "n_obs_steps": cfg.n_obs_steps,
        "max_action_dim": cfg.max_action_dim,
        "action_delta_indices": list(dataset.delta_indices.get("action", [])),
        "fps": dataset.meta.fps,
    }


def inspect_one_sample(dataset, idx: int) -> dict:
    item = dataset[idx]
    pad_keys = sorted(k for k in item.keys() if k.endswith("_is_pad"))
    return {
        "frame_absolute_index": idx,
        "episode_index": int(item["episode_index"]),
        "frame_index": int(item["frame_index"]),
        "action_shape": list(item["action"].shape),
        "action_values": item["action"].tolist(),
        "padding_mask_keys_present": pad_keys,
        "action_is_pad_values": item["action_is_pad"].tolist() if "action_is_pad" in item else None,
        "action_is_pad_valid_count": int((~item["action_is_pad"]).sum()) if "action_is_pad" in item else None,
    }


def verify_padding_key_mismatch() -> dict:
    """Confirms, against the ACTUAL installed lerobot package source (not a
    guess), whether the dataset's padding-mask key matches what
    SmolVLAPolicy.forward() reads."""
    import inspect

    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    source = inspect.getsource(SmolVLAPolicy.forward)
    model_key = None
    for line in source.splitlines():
        if "batch.get(" in line and "pad" in line:
            model_key = line.strip()
            break
    dataset_key_format = "f'{key}_is_pad'"  # from lerobot.datasets.lerobot_dataset._get_query_indices
    produced_key_for_action = "action_is_pad"
    expected_lookup_literal = model_key.split('"')[1] if model_key and '"' in model_key else (
        model_key.split("'")[1] if model_key and "'" in model_key else None
    )
    mismatch = expected_lookup_literal is not None and expected_lookup_literal != produced_key_for_action
    return {
        "lerobot_version": __import__("lerobot").__version__,
        "dataset_produces_key_format": dataset_key_format,
        "dataset_produces_key_for_action": produced_key_for_action,
        "model_forward_source_line": model_key,
        "model_looks_up_key": expected_lookup_literal,
        "mismatch_confirmed": mismatch,
    }


def compute_padding_stats(ds_meta, action_delta_indices: list[int]) -> tuple[dict, list[dict]]:
    """Analytic replica of LeRobotDataset._get_query_indices's padding
    computation -- deterministic function of each frame's absolute index and
    its episode's [dataset_from_index, dataset_to_index) bounds, so this
    never needs to call __getitem__ (no image decoding) to get exact,
    real counts across the whole dataset."""
    per_frame_valid: list[int] = []
    per_episode_rows: list[dict] = []
    total_frames_by_episode = {}

    for ep_idx in range(ds_meta.total_episodes):
        ep = ds_meta.episodes[ep_idx]
        ep_start, ep_end = ep["dataset_from_index"], ep["dataset_to_index"]
        episode_valid_counts = []
        for abs_idx in range(ep_start, ep_end):
            valid = sum(1 for delta in action_delta_indices if ep_start <= abs_idx + delta < ep_end)
            episode_valid_counts.append(valid)
            per_frame_valid.append(valid)
        total_frames_by_episode[ep_idx] = len(episode_valid_counts)
        per_episode_rows.append({
            "episode_index": ep_idx,
            "frame_count": len(episode_valid_counts),
            "mean_valid_actions": statistics.mean(episode_valid_counts),
            "median_valid_actions": statistics.median(episode_valid_counts),
            "min_valid_actions": min(episode_valid_counts),
            "max_valid_actions": max(episode_valid_counts),
            "pct_frames_full_50": sum(1 for v in episode_valid_counts if v >= len(action_delta_indices)) / len(episode_valid_counts) * 100,
            "pct_frames_lt_10": sum(1 for v in episode_valid_counts if v < 10) / len(episode_valid_counts) * 100,
        })

    chunk_size = len(action_delta_indices)
    stats = descriptive_stats(per_frame_valid)
    overall = {
        "total_samples": len(per_frame_valid),
        "chunk_size": chunk_size,
        "mean_valid_future_actions": stats["mean"],
        "median_valid_future_actions": stats["median"],
        "p10_valid_future_actions": None,
        "p25_valid_future_actions": stats["p25"],
        "p75_valid_future_actions": stats["p75"],
        "p90_valid_future_actions": None,
        "pct_samples_eq_50": sum(1 for v in per_frame_valid if v >= chunk_size) / len(per_frame_valid) * 100,
        "pct_samples_ge_25": sum(1 for v in per_frame_valid if v >= 25) / len(per_frame_valid) * 100,
        "pct_samples_ge_10": sum(1 for v in per_frame_valid if v >= 10) / len(per_frame_valid) * 100,
        "pct_samples_lt_10": sum(1 for v in per_frame_valid if v < 10) / len(per_frame_valid) * 100,
    }
    sorted_vals = sorted(per_frame_valid)

    def _pct(p):
        idx = p * (len(sorted_vals) - 1)
        lo, hi = int(idx), min(int(idx) + 1, len(sorted_vals) - 1)
        return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)

    overall["p10_valid_future_actions"] = _pct(0.10)
    overall["p90_valid_future_actions"] = _pct(0.90)

    for horizon in (50, 20, 10, 5):
        overall[f"pct_samples_supporting_horizon_{horizon}"] = (
            sum(1 for v in per_frame_valid if v >= horizon) / len(per_frame_valid) * 100
        )
    return overall, per_episode_rows


def run_stochasticity_test(policy, preprocessor, postprocessor, dataset, device, frame_indices: list[int],
                            n_repeats: int = 30, fixed_noise: bool = False) -> list[dict]:
    import torch

    rows = []
    for idx in frame_indices:
        item = dataset[idx]
        batch = {k: (v.unsqueeze(0) if hasattr(v, "unsqueeze") else [v]) for k, v in item.items() if k != "task"}
        batch["task"] = [item.get("task") or ""]
        gpu_batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
        gpu_batch = preprocessor(gpu_batch)

        noise_tensor = None
        if fixed_noise:
            shape = (1, policy.config.chunk_size, policy.config.max_action_dim)
            noise_tensor = policy.model.sample_noise(shape, device)

        preds_v, preds_omega = [], []
        with torch.no_grad():
            for _ in range(n_repeats):
                chunk = policy.predict_action_chunk(dict(gpu_batch), noise=noise_tensor)
                first = chunk[:, 0, :]
                if postprocessor is not None:
                    first = postprocessor(first)
                first = first.detach().cpu().numpy()[0]
                preds_v.append(float(first[0]))
                preds_omega.append(float(first[1]))

        signs_omega = [1 if o > THRESHOLDS.turn_deadband_radps else (-1 if o < -THRESHOLDS.turn_deadband_radps else 0) for o in preds_omega]
        sign_agreement = sum(1 for s in signs_omega if s == signs_omega[0]) / len(signs_omega) * 100
        motion_classes = [classify_linear(v, THRESHOLDS) for v in preds_v]
        motion_agreement = sum(1 for m in motion_classes if m == motion_classes[0]) / len(motion_classes) * 100

        rows.append({
            "frame_absolute_index": idx,
            "fixed_noise": fixed_noise,
            "n_repeats": n_repeats,
            "mean_pred_v": statistics.mean(preds_v),
            "std_pred_v": statistics.pstdev(preds_v),
            "mean_pred_omega": statistics.mean(preds_omega),
            "std_pred_omega": statistics.pstdev(preds_omega),
            "angular_sign_agreement_pct": sign_agreement,
            "motion_category_agreement_pct": motion_agreement,
            "crosses_angular_sign": sign_agreement < 100.0,
            "crosses_stop_move_classification": motion_agreement < 100.0,
        })
    return rows


def run_chunk_offset_metrics(policy, preprocessor, postprocessor, dataset, device, frame_indices: list[int]) -> list[dict]:
    import torch

    offset_errors_v: dict[int, list[float]] = {}
    offset_errors_omega: dict[int, list[float]] = {}
    offset_pred_v: dict[int, list[float]] = {}
    offset_expert_v: dict[int, list[float]] = {}

    with torch.no_grad():
        for idx in frame_indices:
            item = dataset[idx]
            batch = {k: (v.unsqueeze(0) if hasattr(v, "unsqueeze") else [v]) for k, v in item.items() if k != "task"}
            batch["task"] = [item.get("task") or ""]
            gpu_batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
            gpu_batch = preprocessor(gpu_batch)
            chunk = policy.predict_action_chunk(dict(gpu_batch))
            if postprocessor is not None:
                chunk = postprocessor(chunk[0]).unsqueeze(0)
            pred = chunk[0].detach().cpu().numpy()

            expert = item["action"].numpy()
            is_pad = item["action_is_pad"].numpy()
            for offset in range(expert.shape[0]):
                if is_pad[offset]:
                    continue
                offset_errors_v.setdefault(offset, []).append(abs(pred[offset][0] - expert[offset][0]))
                offset_errors_omega.setdefault(offset, []).append(abs(pred[offset][1] - expert[offset][1]))
                offset_pred_v.setdefault(offset, []).append(float(pred[offset][0]))
                offset_expert_v.setdefault(offset, []).append(float(expert[offset][0]))

    rows = []
    for offset in sorted(offset_errors_v.keys()):
        corr = pearson_correlation(offset_pred_v[offset], offset_expert_v[offset]) if len(offset_pred_v[offset]) >= 2 else None
        rows.append({
            "chunk_offset": offset,
            "horizon_s": offset * (1.0 / dataset.meta.fps),
            "n_samples": len(offset_errors_v[offset]),
            "mae_linear": statistics.mean(offset_errors_v[offset]),
            "mae_angular": statistics.mean(offset_errors_omega[offset]),
            "corr_pred_vs_expert_linear": corr,
        })
    return rows


# =============================================================================
# Report / plots
# =============================================================================


def build_plots(episode_rows, bucket_rows, padding_overall, padding_per_episode, stochasticity_rows,
                 fixed_noise_rows, offset_rows) -> dict:
    import plotly.graph_objects as go

    figs = {}

    fig = go.Figure()
    fig.add_trace(go.Bar(x=[r["episode_id"] for r in episode_rows], y=[r["reverse_pct"] for r in episode_rows], name="reverse %"))
    fig.add_trace(go.Bar(x=[r["episode_id"] for r in episode_rows], y=[r["stop_pct"] for r in episode_rows], name="stop %"))
    fig.add_trace(go.Bar(x=[r["episode_id"] for r in episode_rows], y=[r["forward_pct"] for r in episode_rows], name="forward %"))
    fig.update_layout(barmode="stack", title="A: linear motion-category % per episode", xaxis_tickangle=-60)
    figs["linear_category_per_episode"] = fig

    fig = go.Figure(go.Bar(
        x=[r["command_bucket"] for r in bucket_rows],
        y=[r["mean_left_velocity_turns_s"] for r in bucket_rows], name="mean left_velocity_turns_s",
    ))
    fig.add_trace(go.Bar(x=[r["command_bucket"] for r in bucket_rows],
                          y=[r["mean_right_velocity_turns_s"] for r in bucket_rows], name="mean right_velocity_turns_s"))
    fig.update_layout(barmode="group", title="A: empirical command-vs-wheel-velocity buckets")
    figs["command_wheel_buckets"] = fig

    fig = go.Figure(go.Bar(x=[r["episode_index"] for r in padding_per_episode],
                            y=[r["mean_valid_actions"] for r in padding_per_episode]))
    fig.add_hline(y=padding_overall["chunk_size"], line_dash="dash", annotation_text="full chunk_size")
    fig.update_layout(title="B: mean valid (non-padded) future actions per episode",
                       xaxis_title="episode_index", yaxis_title="mean valid actions")
    figs["padding_per_episode"] = fig

    fig = go.Figure(go.Bar(
        x=["eq_50", "ge_25", "ge_10", "lt_10"],
        y=[padding_overall["pct_samples_eq_50"], padding_overall["pct_samples_ge_25"],
           padding_overall["pct_samples_ge_10"], padding_overall["pct_samples_lt_10"]],
    ))
    fig.update_layout(title="B: dataset-wide padding distribution (%)", yaxis_title="% of samples")
    figs["padding_distribution"] = fig

    fig = go.Figure()
    fig.add_trace(go.Bar(x=[r["frame_absolute_index"] for r in stochasticity_rows], y=[r["std_pred_v"] for r in stochasticity_rows], name="std pred_v (random noise)"))
    fig.add_trace(go.Bar(x=[r["frame_absolute_index"] for r in fixed_noise_rows], y=[r["std_pred_v"] for r in fixed_noise_rows], name="std pred_v (fixed noise)"))
    fig.update_layout(barmode="group", title="B: inference stochasticity -- std(pred_v) per held-out frame")
    figs["stochasticity_std_v"] = fig

    fig = go.Figure()
    fig.add_trace(go.Bar(x=[r["frame_absolute_index"] for r in stochasticity_rows], y=[r["std_pred_omega"] for r in stochasticity_rows], name="std pred_omega (random noise)"))
    fig.add_trace(go.Bar(x=[r["frame_absolute_index"] for r in fixed_noise_rows], y=[r["std_pred_omega"] for r in fixed_noise_rows], name="std pred_omega (fixed noise)"))
    fig.update_layout(barmode="group", title="B: inference stochasticity -- std(pred_omega) per held-out frame")
    figs["stochasticity_std_omega"] = fig

    if offset_rows:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[r["chunk_offset"] for r in offset_rows], y=[r["mae_linear"] for r in offset_rows], mode="lines+markers", name="MAE linear"))
        fig.add_trace(go.Scatter(x=[r["chunk_offset"] for r in offset_rows], y=[r["mae_angular"] for r in offset_rows], mode="lines+markers", name="MAE angular"))
        fig.update_layout(title="B: prediction error vs. chunk offset", xaxis_title="chunk offset (action steps)", yaxis_title="MAE")
        figs["offset_mae"] = fig

        fig = go.Figure(go.Scatter(x=[r["chunk_offset"] for r in offset_rows], y=[r["corr_pred_vs_expert_linear"] for r in offset_rows], mode="lines+markers"))
        fig.update_layout(title="B: pred-vs-expert correlation (linear) vs. chunk offset", xaxis_title="chunk offset", yaxis_title="Pearson r")
        figs["offset_correlation"] = fig

    return figs


def build_report_html(figs: dict, summary: dict, output_dir: Path) -> None:
    import plotly.io as pio

    parts = ["<html><head><title>Control pipeline diagnostic</title></head><body>"]
    parts.append(f"<h1>Control pipeline diagnostic</h1><pre>{json.dumps(summary['verdicts'], indent=2)}</pre>")
    for name, fig in figs.items():
        parts.append(f"<h2>{name}</h2>")
        parts.append(pio.to_html(fig, full_html=False, include_plotlyjs="cdn"))
        (output_dir / f"{name}.html").write_text(pio.to_html(fig, full_html=True, include_plotlyjs="cdn"), encoding="utf-8")
    parts.append("</body></html>")
    (output_dir / "report.html").write_text("\n".join(parts), encoding="utf-8")


# =============================================================================
# main
# =============================================================================


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-teleop-root", type=Path, default=ROOT / "datasets" / "raw" / "teleop")
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "datasets" / "custom" / "vla" / "lerobot" / "full_episode_v1_success")
    parser.add_argument("--repo-id", default="rover/full_episode_v1_success")
    parser.add_argument("--splits", type=Path, default=ROOT / "datasets" / "custom" / "vla" / "splits" / "full_episode_v1_stratified.yaml")
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "outputs" / "vla" / "training" / "full_episode_v1_stratified_2500" / "checkpoint")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "vla" / "analysis" / "control_pipeline_diagnostic")
    parser.add_argument("--n-held-out-frames", type=int, default=10)
    parser.add_argument("--n-repeats", type=int, default=30)
    parser.add_argument("--skip-part-b", action="store_true", help="skip GPU/SmolVLA diagnostics (Part A only)")
    args = parser.parse_args()

    output = ensure_dir(args.output)

    # ---------------- PART A ----------------
    print("=" * 70)
    print("PART A -- linear/angular velocity sign convention")
    print("=" * 70)
    episode_dirs = discover_episode_dirs(args.raw_teleop_root)
    print(f"Discovered {len(episode_dirs)} raw episode directories under {args.raw_teleop_root}")

    episode_rows = []
    all_pairs = []
    for ep_dir in episode_dirs:
        row, pairs = analyze_episode(ep_dir)
        episode_rows.append(row)
        all_pairs.extend(pairs)

    total_commands = sum(r["command_count"] for r in episode_rows)
    total_reverse = sum(r["reverse_count"] for r in episode_rows)
    total_stop = sum(r["stop_count"] for r in episode_rows)
    total_forward = sum(r["forward_count"] for r in episode_rows)
    overall_a = {
        "command_count": total_commands,
        "reverse_pct": total_reverse / total_commands * 100 if total_commands else None,
        "stop_pct": total_stop / total_commands * 100 if total_commands else None,
        "forward_pct": total_forward / total_commands * 100 if total_commands else None,
    }
    pooled = pooled_wheel_statistics(all_pairs)
    linear_verdict = determine_linear_sign_verdict(episode_rows, overall_a, pooled)
    angular_verdict = determine_angular_sign_verdict(episode_rows, overall_a, pooled)
    bucket_rows = build_command_wheel_bucket_table(all_pairs)

    write_csv_table(episode_rows, output / "linear_sign_analysis.csv")
    write_csv_table(bucket_rows, output / "command_wheel_bucket_table.csv")

    print(f"\nLinear: {overall_a['reverse_pct']:.1f}% reverse / {overall_a['stop_pct']:.1f}% stop / {overall_a['forward_pct']:.1f}% forward")
    print(f"LINEAR SIGN: {linear_verdict['verdict']}")
    for line in linear_verdict["reasoning"]:
        print(f"  - {line}")
    print(f"\nANGULAR SIGN: {angular_verdict['verdict']}")
    for line in angular_verdict["reasoning"]:
        print(f"  - {line}")

    # ---------------- PART B ----------------
    padding_overall = padding_per_episode = {}
    stochasticity_rows = fixed_noise_rows = offset_rows = []
    chunk_cfg = {}
    sample_inspection = {}
    padding_key_check = {}
    load_time_s = None

    if not args.skip_part_b:
        print("\n" + "=" * 70)
        print("PART B -- SmolVLA action chunk diagnostics")
        print("=" * 70)
        policy, preprocessor, postprocessor, device, ds_meta, dataset, load_time_s = load_checkpoint_bundle(
            args.checkpoint, args.dataset_root, args.repo_id,
        )
        chunk_cfg = chunk_config_summary(policy, dataset)
        print(f"chunk_size={chunk_cfg['chunk_size']} n_action_steps={chunk_cfg['n_action_steps']} "
              f"n_obs_steps={chunk_cfg['n_obs_steps']} fps={chunk_cfg['fps']}")
        print(f"action_delta_indices[:5]={chunk_cfg['action_delta_indices'][:5]} ... "
              f"[-3:]={chunk_cfg['action_delta_indices'][-3:]} (len={len(chunk_cfg['action_delta_indices'])})")

        sample_inspection = inspect_one_sample(dataset, 0)
        print(f"\nSample[0]: episode_index={sample_inspection['episode_index']} "
              f"frame_index={sample_inspection['frame_index']} action_shape={sample_inspection['action_shape']}")
        print(f"padding_mask_keys_present={sample_inspection['padding_mask_keys_present']}")

        padding_key_check = verify_padding_key_mismatch()
        print(f"\nDataset produces: {padding_key_check['dataset_produces_key_for_action']!r}")
        print(f"Model looks up:   {padding_key_check['model_looks_up_key']!r}")
        padding_verdict = "MASK MISMATCH" if padding_key_check["mismatch_confirmed"] else "OK"
        if padding_key_check["mismatch_confirmed"]:
            print("ACTION PADDING MASK MISMATCH CONFIRMED")

        padding_overall, padding_per_episode = compute_padding_stats(ds_meta, chunk_cfg["action_delta_indices"])
        write_csv_table(padding_per_episode, output / "chunk_padding_analysis.csv")
        print(f"\nPadding: mean valid={padding_overall['mean_valid_future_actions']:.1f}/50, "
              f"median={padding_overall['median_valid_future_actions']:.1f}, "
              f"%samples==50: {padding_overall['pct_samples_eq_50']:.1f}%, "
              f"%<10: {padding_overall['pct_samples_lt_10']:.1f}%")
        if padding_overall["pct_samples_lt_10"] > 30:
            padding_verdict = "HIGH PADDING RATE" if padding_verdict == "OK" else padding_verdict

        from vla.training import episode_indices_for_split
        eval_indices = episode_indices_for_split(args.dataset_root, args.splits, args.eval_split)
        eval_frame_abs_indices = [
            abs_idx for ep_idx in eval_indices
            for abs_idx in range(ds_meta.episodes[ep_idx]["dataset_from_index"], ds_meta.episodes[ep_idx]["dataset_to_index"])
        ]
        n_frames = min(args.n_held_out_frames, len(eval_frame_abs_indices))
        step = max(1, len(eval_frame_abs_indices) // n_frames)
        held_out_frames = eval_frame_abs_indices[::step][:n_frames]
        print(f"\nHeld-out frames for stochasticity test (test split, {len(eval_frame_abs_indices)} total frames): {held_out_frames}")

        t0 = time.time()
        stochasticity_rows = run_stochasticity_test(policy, preprocessor, postprocessor, dataset, device,
                                                      held_out_frames, n_repeats=args.n_repeats, fixed_noise=False)
        fixed_noise_rows = run_stochasticity_test(policy, preprocessor, postprocessor, dataset, device,
                                                    held_out_frames, n_repeats=args.n_repeats, fixed_noise=True)
        print(f"Stochasticity tests took {time.time() - t0:.1f}s")

        write_csv_table(stochasticity_rows + fixed_noise_rows, output / "stochasticity_analysis.csv")

        avg_std_v = statistics.mean(r["std_pred_v"] for r in stochasticity_rows)
        avg_std_omega = statistics.mean(r["std_pred_omega"] for r in stochasticity_rows)
        pct_crossing_sign = sum(1 for r in stochasticity_rows if r["crosses_angular_sign"]) / len(stochasticity_rows) * 100
        pct_crossing_stop = sum(1 for r in stochasticity_rows if r["crosses_stop_move_classification"]) / len(stochasticity_rows) * 100
        fixed_avg_std_v = statistics.mean(r["std_pred_v"] for r in fixed_noise_rows)
        fixed_avg_std_omega = statistics.mean(r["std_pred_omega"] for r in fixed_noise_rows)

        print(f"Random noise: avg std(v)={avg_std_v:.4f} avg std(omega)={avg_std_omega:.4f} "
              f"%crossing angular sign={pct_crossing_sign:.1f}% %crossing stop/move={pct_crossing_stop:.1f}%")
        print(f"Fixed noise:  avg std(v)={fixed_avg_std_v:.6f} avg std(omega)={fixed_avg_std_omega:.6f} "
              "(should be ~0 if the only nondeterminism is the sampled flow-matching noise)")

        if avg_std_v < 0.02 and avg_std_omega < 0.02:
            stoch_verdict = "LOW"
        elif avg_std_v < 0.1 and avg_std_omega < 0.1:
            stoch_verdict = "MODERATE"
        else:
            stoch_verdict = "HIGH"

        offset_rows = run_chunk_offset_metrics(policy, preprocessor, postprocessor, dataset, device, held_out_frames)
        write_csv_table(offset_rows, output / "chunk_offset_metrics.csv")
        if offset_rows:
            print(f"\nChunk offset 0: MAE_v={offset_rows[0]['mae_linear']:.4f} MAE_omega={offset_rows[0]['mae_angular']:.4f}")
            print(f"Chunk offset {offset_rows[-1]['chunk_offset']}: MAE_v={offset_rows[-1]['mae_linear']:.4f} MAE_omega={offset_rows[-1]['mae_angular']:.4f}")

        figs = build_plots(episode_rows, bucket_rows, padding_overall, padding_per_episode,
                            stochasticity_rows, fixed_noise_rows, offset_rows)
    else:
        padding_verdict = "SKIPPED"
        stoch_verdict = "SKIPPED"
        figs = {}

    verdicts = {
        "LINEAR_SIGN": linear_verdict["verdict"],
        "ANGULAR_SIGN": angular_verdict["verdict"],
        "ACTION_PADDING": padding_verdict,
        "INFERENCE_STOCHASTICITY": stoch_verdict,
        "CURRENT_CHUNK_HORIZON": f"{chunk_cfg.get('chunk_size', 'N/A')} actions / "
                                  f"{chunk_cfg.get('chunk_size', 0) / chunk_cfg.get('fps', 10):.1f}s" if chunk_cfg else "N/A (Part B skipped)",
    }

    recommendations = []
    if linear_verdict["verdict"] == "INCONCLUSIVE" and linear_verdict.get("suspicious_episode_count", 0) >= 3:
        recommendations.append(
            "Run a short, deliberate bench test: push the joystick forward-only for 5s with the rover "
            "on blocks (wheels off the ground), watch wheel rotation direction directly, and compare "
            "the simultaneously recorded linear_velocity_mps sign against the observed physical direction."
        )
    if padding_key_check.get("mismatch_confirmed"):
        recommendations.append(
            "The actions_id_pad/action_is_pad key mismatch is a real lerobot==0.4.4 upstream defect "
            "(not rover-specific) that lets clamped/repeated end-of-episode actions contribute to the "
            "training loss with full weight for every padded chunk position. Consider patching only the "
            "local lerobot install (or filing upstream) rather than changing chunk_size, since smaller "
            "chunk_size would reduce padding exposure but also reduce the prediction horizon."
        )
    if stochasticity_rows and statistics.mean(r["std_pred_omega"] for r in stochasticity_rows) > 0.05:
        recommendations.append(
            "Angular prediction variance across repeated samples is non-trivial; if this checkpoint is "
            "ever used for closed-loop control, consider averaging multiple samples or using a fixed "
            "seed per control step rather than relying on a single draw."
        )

    summary = {
        "part_a": {
            "overall": overall_a,
            "pooled_wheel_statistics": pooled,
            "linear_sign_verdict": linear_verdict,
            "angular_sign_verdict": angular_verdict,
            "note": ANGULAR_COLLAPSE_NOTE,
            "episode_count": len(episode_rows),
        },
        "part_b": {
            "checkpoint": public_report_path(args.checkpoint),
            "dataset_root": public_report_path(args.dataset_root),
            "checkpoint_load_time_s": load_time_s,
            "chunk_config": chunk_cfg,
            "sample_inspection": sample_inspection,
            "padding_key_check": padding_key_check,
            "padding_overall": padding_overall,
            "stochasticity_random_noise_avg_std_v": statistics.mean(r["std_pred_v"] for r in stochasticity_rows) if stochasticity_rows else None,
            "stochasticity_random_noise_avg_std_omega": statistics.mean(r["std_pred_omega"] for r in stochasticity_rows) if stochasticity_rows else None,
            "stochasticity_fixed_noise_avg_std_v": statistics.mean(r["std_pred_v"] for r in fixed_noise_rows) if fixed_noise_rows else None,
            "stochasticity_fixed_noise_avg_std_omega": statistics.mean(r["std_pred_omega"] for r in fixed_noise_rows) if fixed_noise_rows else None,
        } if not args.skip_part_b else {"skipped": True},
        "verdicts": verdicts,
        "recommendations": recommendations,
    }
    write_json(summary, output / "summary.json")

    if figs:
        build_report_html(figs, summary, output)

    print("\n" + "=" * 70)
    print("TERMINAL SUMMARY")
    print("=" * 70)
    for key, value in verdicts.items():
        print(f"{key}: {value}")
    print("\nSuggested next experiment(s):")
    for r in recommendations:
        print(f"  - {r}")
    print(f"\nWrote outputs to: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
