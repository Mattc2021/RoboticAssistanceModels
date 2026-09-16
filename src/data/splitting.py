"""Group-key-based dataset splitting.

The one rule that matters: never split individual frames from the same
sequence across train/val/test -- that leaks the answer, since adjacent
frames are nearly identical. Split by a *group key* (sequence_id,
session_id, environment_id, object_instance_id, ...) instead, so every
record sharing that key lands in the same split.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

SUPPORTED_GROUP_KEYS = ["sequence_id", "session_id", "environment_id", "object_instance_id", "sample_id"]


def _group_hash_fraction(group_key_value: str, salt: str = "") -> float:
    """Deterministic pseudo-random value in [0, 1) for a group key, stable
    across repeated runs (no reliance on Python's randomized hash() or an
    RNG seed the caller has to remember to fix)."""
    digest = hashlib.sha256(f"{salt}|{group_key_value}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def split_by_group(
    records: list[dict],
    *,
    group_by: str,
    ratios: dict[str, float] | None = None,
    salt: str = "",
) -> dict[str, list[str]]:
    """Assign each record's `group_by` value to a split, then return the
    group-key VALUES per split (not full records) -- every record sharing
    a group key value is guaranteed to land in the same split.
    """
    if group_by not in SUPPORTED_GROUP_KEYS:
        raise ValueError(f"Unsupported group_by={group_by!r}; supported: {SUPPORTED_GROUP_KEYS}")

    ratios = ratios or {"train": 0.7, "validation": 0.15, "test": 0.15}
    total = sum(ratios.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    group_values = sorted({str(r[group_by]) for r in records if r.get(group_by) not in (None, "")})

    boundaries: list[tuple[str, float, float]] = []
    cumulative = 0.0
    for split_name, ratio in ratios.items():
        boundaries.append((split_name, cumulative, cumulative + ratio))
        cumulative += ratio

    assignment: dict[str, list[str]] = {name: [] for name in ratios}
    for value in group_values:
        frac = _group_hash_fraction(value, salt=salt)
        for split_name, lo, hi in boundaries:
            if lo <= frac < hi or (split_name == boundaries[-1][0] and frac == 1.0):
                assignment[split_name].append(value)
                break

    return assignment


def write_split_manifest(path: Path, assignment: dict[str, list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(assignment, default_flow_style=False, sort_keys=False), encoding="utf-8")


def load_split_manifest(path: Path) -> dict[str, list[str]]:
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def group_key_to_split(assignment: dict[str, list[str]]) -> dict[str, str]:
    """Invert a {split: [group_key_values]} manifest into {group_key_value: split}."""
    lookup: dict[str, str] = {}
    for split_name, values in assignment.items():
        for value in values:
            lookup[value] = split_name
    return lookup
