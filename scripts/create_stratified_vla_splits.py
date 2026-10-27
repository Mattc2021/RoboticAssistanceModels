"""Stratified episode-level train/validation/test splits for a physical
SmolVLA LeRobot dataset: choose which WHOLE episodes go in which split so
each split's action distribution resembles the overall dataset's, rather
than accepting whatever an arbitrary episode order happens to produce.

    python scripts/create_stratified_vla_splits.py \\
        --dataset-root datasets/custom/vla/lerobot/full_episode_v1_success \\
        --repo-id rover/full_episode_v1_success \\
        --output datasets/custom/vla/splits/full_episode_v1_stratified.yaml

Never splits a frame -- whole episodes are the atomic unit. Never alters
the dataset, oversamples frames, duplicates an episode across splits, or
touches training/evaluation code or checkpoints. This is a deterministic
randomized SEARCH over candidate whole-episode assignments (same seed +
dataset -> same result), not a greedy/exact solver -- with a finite number
of episodes there is no guarantee every rare action category can be
perfectly represented in every split, and this tool does not pretend
otherwise (see the per-split warnings it prints and writes).

Action semantics come from rover_dataset_metadata.yaml, never inferred
from vector width -- only schema 1.0/3.0's body-space
[linear_velocity_mps, angular_velocity_radps] action is supported.
Classification thresholds and the angular sign convention are shared with
scripts/analyze_vla_action_distribution.py via
src/analysis/vla_action_distribution.py, so the two tools can never drift
onto incompatible definitions of "stop" or "left turn".
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis.common import ensure_dir, write_json
from analysis.vla_action_distribution import (
    LEFT_TURN_LABEL,
    RIGHT_TURN_LABEL,
    Thresholds,
    UnsupportedActionSchemaError,
    directional_ratio,
    episode_id_for_index,
    load_action_frames_raw,
    validate_action_schema,
)
from vla.lerobot_writer import read_dataset_metadata, read_provenance

SPLIT_NAMES = ("train", "validation", "test")
CATEGORY_KEYS = ("reverse", "stop", "forward", "negative_turn", "straight", "positive_turn")

# Cost-function weights/penalties -- named constants so they're easy to find/tune and are
# directly covered by tests, not magic numbers buried in a formula. Not derived from a formal
# analysis; reasonable, documented defaults implementing the spec's own stated priorities
# (weight validation/test more strongly; penalize pathological splits).
SPLIT_WEIGHTS = {"train": 1.0, "validation": 2.0, "test": 2.0}
PATHOLOGY_PENALTY = 25.0               # a split with zero examples of a required category
SEVERE_IMBALANCE_PENALTY_PER_X = 5.0   # per unit of directional_ratio beyond strong_imbalance_ratio
FRAME_FRACTION_WEIGHT = 50.0           # scales |actual_frame_fraction - requested_ratio| into a percentage-point-like cost
MAJOR_CATEGORY_WARNING_PCT_POINTS = 15.0
DIRECTIONAL_IMBALANCE_WARNING_RATIO = 2.0


# --- per-episode statistics ------------------------------------------------------


@dataclass(frozen=True)
class EpisodeStats:
    episode_index: int
    episode_id: str
    frame_count: int
    reverse_count: int
    stop_count: int
    forward_count: int
    negative_count: int
    straight_count: int
    positive_count: int


def compute_episode_stats(dataset_root: Path, repo_id: str, provenance: dict,
                          thresholds: Thresholds = Thresholds()) -> list[EpisodeStats]:
    frames = load_action_frames_raw(dataset_root, repo_id, thresholds)
    by_episode: dict[int, list[dict]] = defaultdict(list)
    for f in frames:
        by_episode[f["episode_index"]].append(f)

    stats = []
    for ep_idx, fs in sorted(by_episode.items()):
        stats.append(EpisodeStats(
            episode_index=ep_idx, episode_id=episode_id_for_index(provenance, ep_idx), frame_count=len(fs),
            reverse_count=sum(1 for f in fs if f["linear_class"] == "reverse"),
            stop_count=sum(1 for f in fs if f["linear_class"] == "stop"),
            forward_count=sum(1 for f in fs if f["linear_class"] == "forward"),
            negative_count=sum(1 for f in fs if f["angular_class"] == "negative"),
            straight_count=sum(1 for f in fs if f["angular_class"] == "straight"),
            positive_count=sum(1 for f in fs if f["angular_class"] == "positive"),
        ))
    return stats


def aggregate(stats_list: list[EpisodeStats]) -> dict:
    """{frame_count, counts: {category: n}, pct: {category_pct: pct or None}}.
    None (never 0.0) for a category's percentage when there are zero frames
    to compute it from."""
    frame_count = sum(s.frame_count for s in stats_list)
    counts = {
        "reverse": sum(s.reverse_count for s in stats_list),
        "stop": sum(s.stop_count for s in stats_list),
        "forward": sum(s.forward_count for s in stats_list),
        "negative_turn": sum(s.negative_count for s in stats_list),
        "straight": sum(s.straight_count for s in stats_list),
        "positive_turn": sum(s.positive_count for s in stats_list),
    }
    pct = {f"{k}_pct": (100.0 * v / frame_count if frame_count else None) for k, v in counts.items()}
    return {"frame_count": frame_count, "counts": counts, "pct": pct}


# --- split sizing -----------------------------------------------------------------


def normalize_ratios(train_ratio: float, validation_ratio: float, test_ratio: float) -> dict[str, float]:
    total = train_ratio + validation_ratio + test_ratio
    if total <= 0:
        raise ValueError("train/validation/test ratios must sum to a positive number")
    return {"train": train_ratio / total, "validation": validation_ratio / total, "test": test_ratio / total}


def compute_split_sizes(n_episodes: int, train_ratio: float, validation_ratio: float, test_ratio: float) -> tuple[int, int, int]:
    """(train_n, validation_n, test_n), always summing to n_episodes. A
    split with a nonzero requested ratio gets at least one episode when
    there are enough episodes to spare one -- borrowed from whichever
    split currently has the most. With too few episodes to give every
    nonzero-ratio split at least one (e.g. 1-2 total episodes), this
    degrades as gracefully as the data allows rather than raising."""
    ratios = normalize_ratios(train_ratio, validation_ratio, test_ratio)
    train_n = int(math.floor(n_episodes * ratios["train"]))
    val_n = int(math.floor(n_episodes * ratios["validation"]))
    test_n = n_episodes - train_n - val_n

    counts = [train_n, val_n, test_n]
    wants_nonzero = [ratios["train"] > 0, ratios["validation"] > 0, ratios["test"] > 0]
    for idx in (1, 2):  # try validation, then test
        if wants_nonzero[idx] and counts[idx] == 0 and n_episodes > 0:
            donor = max(range(3), key=lambda i: counts[i])
            if counts[donor] > 1:
                counts[donor] -= 1
                counts[idx] = 1
    return counts[0], counts[1], counts[2]


# --- cost function (Requirements 6/7) ---------------------------------------------


def split_cost(groups: dict[str, list[EpisodeStats]], overall: dict, ratios: dict[str, float],
               thresholds: Thresholds = Thresholds()) -> float:
    """Lower is better. Sum of weighted absolute percentage-point
    differences from the overall distribution, plus penalties for
    pathological splits (a required category with zero examples, severe
    directional imbalance, or a frame-count fraction far from requested)."""
    total_frames = overall["frame_count"]
    cost = 0.0
    for split in SPLIT_NAMES:
        agg = aggregate(groups[split])
        weight = SPLIT_WEIGHTS[split]
        for key in CATEGORY_KEYS:
            split_pct = agg["pct"][f"{key}_pct"]
            overall_pct = overall["pct"][f"{key}_pct"]
            if split_pct is None or overall_pct is None:
                continue  # an empty split/category contributes via the pathology penalty below instead
            cost += weight * abs(split_pct - overall_pct)

        counts = agg["counts"]
        if counts["positive_turn"] == 0:
            cost += PATHOLOGY_PENALTY
        if counts["negative_turn"] == 0:
            cost += PATHOLOGY_PENALTY
        if counts["stop"] == 0:
            cost += PATHOLOGY_PENALTY

        ratio = directional_ratio(counts["negative_turn"], counts["positive_turn"])
        if ratio > thresholds.strong_imbalance_ratio:
            cost += SEVERE_IMBALANCE_PENALTY_PER_X * (ratio - thresholds.strong_imbalance_ratio)

        if total_frames:
            actual_fraction = agg["frame_count"] / total_frames
            cost += FRAME_FRACTION_WEIGHT * abs(actual_fraction - ratios[split])
    return cost


# --- deterministic randomized search (Requirement 8) ------------------------------


def search_best_assignment(episode_stats: list[EpisodeStats], sizes: tuple[int, int, int],
                           ratios: dict[str, float], overall: dict, thresholds: Thresholds,
                           seed: int, iterations: int) -> tuple[dict[str, list[EpisodeStats]], float]:
    """Deterministic for a fixed seed + episode_stats: random.Random(seed)
    is seeded once and consumed in a fixed order across iterations, so the
    same seed and dataset always produce the same best assignment."""
    rng = random.Random(seed)
    by_index = {s.episode_index: s for s in episode_stats}
    indices = sorted(by_index)
    train_n, val_n, test_n = sizes

    best_cost: Optional[float] = None
    best_groups: Optional[dict[str, list[EpisodeStats]]] = None
    for _ in range(max(1, iterations)):
        order = indices[:]
        rng.shuffle(order)
        groups = {
            "train": [by_index[i] for i in order[:train_n]],
            "validation": [by_index[i] for i in order[train_n:train_n + val_n]],
            "test": [by_index[i] for i in order[train_n + val_n:train_n + val_n + test_n]],
        }
        cost = split_cost(groups, overall, ratios, thresholds)
        if best_cost is None or cost < best_cost:
            best_cost, best_groups = cost, groups
    return best_groups, best_cost


# --- warnings (Requirement 12) ------------------------------------------------------


def split_warnings(groups: dict[str, list[EpisodeStats]], overall: dict) -> dict[str, list[str]]:
    warnings: dict[str, list[str]] = {}
    for split in SPLIT_NAMES:
        agg = aggregate(groups[split])
        w = []
        for key in CATEGORY_KEYS:
            split_pct = agg["pct"][f"{key}_pct"]
            overall_pct = overall["pct"][f"{key}_pct"]
            if split_pct is None or overall_pct is None:
                continue
            diff = abs(split_pct - overall_pct)
            if diff > MAJOR_CATEGORY_WARNING_PCT_POINTS:
                w.append(f"{key}: {diff:.1f} percentage-point difference from overall "
                        f"(> {MAJOR_CATEGORY_WARNING_PCT_POINTS})")
        counts = agg["counts"]
        ratio = directional_ratio(counts["negative_turn"], counts["positive_turn"])
        if ratio > DIRECTIONAL_IMBALANCE_WARNING_RATIO:
            w.append(f"directional imbalance: {ratio:.2f}x (> {DIRECTIONAL_IMBALANCE_WARNING_RATIO}x)")
        for key in ("stop", "negative_turn", "positive_turn"):
            if counts[key] == 0:
                w.append(f"no {key} examples in this split")
        warnings[split] = w
    return warnings


def max_distribution_difference(groups: dict[str, list[EpisodeStats]], overall: dict) -> Optional[float]:
    diffs = []
    for split in SPLIT_NAMES:
        agg = aggregate(groups[split])
        for key in CATEGORY_KEYS:
            split_pct = agg["pct"][f"{key}_pct"]
            overall_pct = overall["pct"][f"{key}_pct"]
            if split_pct is not None and overall_pct is not None:
                diffs.append(abs(split_pct - overall_pct))
    return max(diffs) if diffs else None


# --- output writers -----------------------------------------------------------------


def write_splits_yaml(groups: dict[str, list[EpisodeStats]], path: Path) -> None:
    ensure_dir(path.parent)
    manifest = {split: [s.episode_id for s in eps] for split, eps in groups.items()}
    path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")


def write_diagnostics_json(groups: dict[str, list[EpisodeStats]], overall: dict, cost: float,
                           seed: int, iterations: int, path: Path) -> None:
    splits_section = {}
    for split, eps in groups.items():
        agg = aggregate(eps)
        pct_diff = {}
        for key in CATEGORY_KEYS:
            split_pct = agg["pct"][f"{key}_pct"]
            overall_pct = overall["pct"][f"{key}_pct"]
            pct_diff[key] = abs(split_pct - overall_pct) if split_pct is not None and overall_pct is not None else None
        splits_section[split] = {
            "episode_ids": [s.episode_id for s in eps],
            "episode_count": len(eps),
            "frame_count": agg["frame_count"],
            "action_pct": agg["pct"],
            "pct_point_diff_from_overall": pct_diff,
        }
    data = {
        "seed": seed, "search_iterations": iterations, "optimization_score": cost,
        "overall": {"frame_count": overall["frame_count"], "action_pct": overall["pct"]},
        "splits": splits_section,
    }
    write_json(data, path)


def print_terminal_summary(groups: dict[str, list[EpisodeStats]], overall: dict, warnings: dict[str, list[str]]) -> None:
    def _print_block(label: str, agg: dict) -> None:
        pct = agg["pct"]

        def _fmt(key: str) -> str:
            v = pct[f"{key}_pct"]
            return f"{v:.1f}%" if v is not None else "n/a"

        print(f"  reverse: {_fmt('reverse')}")
        print(f"  stop: {_fmt('stop')}")
        print(f"  forward: {_fmt('forward')}")
        print(f"  {RIGHT_TURN_LABEL} (negative): {_fmt('negative_turn')}")
        print(f"  straight: {_fmt('straight')}")
        print(f"  {LEFT_TURN_LABEL} (positive): {_fmt('positive_turn')}")

    print("OVERALL")
    _print_block("OVERALL", overall)

    for split in SPLIT_NAMES:
        agg = aggregate(groups[split])
        print(f"\n{split.upper()} ({len(groups[split])} episodes / {agg['frame_count']} frames)")
        _print_block(split, agg)
        for w in warnings[split]:
            print(f"  ! {w}")

    diff = max_distribution_difference(groups, overall)
    print(f"\nMAX DISTRIBUTION DIFFERENCE: {diff:.1f} percentage points" if diff is not None else "\nMAX DISTRIBUTION DIFFERENCE: n/a")


# --- CLI ------------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--validation-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--search-iterations", type=int, default=10000)
    args = parser.parse_args()

    try:
        dataset_metadata = read_dataset_metadata(args.dataset_root)
    except (OSError, yaml.YAMLError) as exc:
        print(f"CONFIGURATION ERROR: could not read rover_dataset_metadata.yaml under {args.dataset_root}: {exc}")
        return 2
    try:
        validate_action_schema(dataset_metadata)
    except UnsupportedActionSchemaError as exc:
        print(f"CONFIGURATION ERROR: {exc}")
        return 2
    try:
        provenance = read_provenance(args.dataset_root)
    except (OSError, ValueError) as exc:
        print(f"CONFIGURATION ERROR: could not read rover_provenance.json under {args.dataset_root}: {exc}")
        return 2

    thresholds = Thresholds()
    episode_stats = compute_episode_stats(args.dataset_root, args.repo_id, provenance, thresholds)
    if not episode_stats:
        print("No episodes found in this dataset -- nothing to split.")
        return 1

    try:
        ratios = normalize_ratios(args.train_ratio, args.validation_ratio, args.test_ratio)
    except ValueError as exc:
        print(f"CONFIGURATION ERROR: {exc}")
        return 2
    sizes = compute_split_sizes(len(episode_stats), args.train_ratio, args.validation_ratio, args.test_ratio)
    overall = aggregate(episode_stats)

    groups, cost = search_best_assignment(episode_stats, sizes, ratios, overall, thresholds,
                                          args.seed, args.search_iterations)
    warnings = split_warnings(groups, overall)

    write_splits_yaml(groups, args.output)
    diagnostics_path = args.output.with_name(args.output.stem + "_diagnostics.json")
    write_diagnostics_json(groups, overall, cost, args.seed, args.search_iterations, diagnostics_path)

    print_terminal_summary(groups, overall, warnings)
    print(f"\nOptimization score: {cost:.2f}  (seed={args.seed}, iterations={args.search_iterations})")
    print(f"\nWrote: {args.output}")
    print(f"Wrote: {diagnostics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
