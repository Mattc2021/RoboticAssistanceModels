"""Build an explicit training-data manifest for promoted PHYSICAL TELEOP
episodes (source == "teleop" only -- see docs/vla.md's provenance table).

    python scripts/build_teleop_manifest.py \\
        --episodes-dir datasets/custom/vla/rover_episodes/<collection_name> \\
        --splits datasets/custom/vla/splits/<collection_name>.yaml \\
        --output datasets/custom/vla/manifests/<collection_name>_manifest.csv

Never deletes or modifies raw or promoted data. An episode is excluded from
training (include_in_training = false) for one of two reasons, both
recorded, never silently:

  * automatic: validate_episode_directory() found an ERROR-severity issue
    (e.g. a dropped/corrupted frame, a non-finite action) -- recorded as
    "validation_errors: <codes>".
  * manual: an episode_id listed in --exclusions (a YAML mapping
    episode_id -> reason), for judgment calls this script cannot make on
    its own -- camera stream failure, telemetry/command loss, timestamp
    corruption, accidental operator input, or a safety intervention that
    makes the action ambiguous. See docs/teleop_collection.md.

Exits 1 (not an error, just a signal to look) if any episode under
--episodes-dir is not source == "teleop" -- those are filtered out of the
manifest by default so a physical-training manifest never silently absorbs
synthetic_fixture or simulated episodes. Pass --include-all-sources to
build a manifest across sources anyway (for debugging only).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml

from vla.validation import validate_episode_directory

MANIFEST_FIELDS = [
    "episode_id", "source_run", "schema_version", "source", "object_category",
    "object_instance_id", "environment_id", "success", "action_source",
    "usable_frame_count", "split", "include_in_training", "exclusion_reason",
]


def _load_split_lookup(splits_path: Optional[Path]) -> dict[str, str]:
    if splits_path is None or not Path(splits_path).is_file():
        return {}
    manifest = yaml.safe_load(Path(splits_path).read_text(encoding="utf-8")) or {}
    lookup: dict[str, str] = {}
    for split_name, episode_ids in manifest.items():
        for episode_id in episode_ids:
            lookup[episode_id] = split_name
    return lookup


def _load_manual_exclusions(exclusions_path: Optional[Path]) -> dict[str, str]:
    if exclusions_path is None or not Path(exclusions_path).is_file():
        return {}
    data = yaml.safe_load(Path(exclusions_path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{exclusions_path} must be a mapping of episode_id -> reason")
    return {str(k): str(v) for k, v in data.items()}


def build_manifest(
    episodes_dir: Path, *, splits_path: Optional[Path] = None, exclusions_path: Optional[Path] = None,
    include_all_sources: bool = False,
) -> tuple[list[dict], list[str]]:
    """Returns (rows, skipped_non_teleop_episode_ids). Never touches disk
    under episodes_dir -- read-only, like the validator it reuses."""
    split_lookup = _load_split_lookup(splits_path)
    manual_exclusions = _load_manual_exclusions(exclusions_path)

    rows: list[dict] = []
    skipped_non_teleop: list[str] = []
    for metadata_path in sorted(Path(episodes_dir).glob("*/metadata.yaml")):
        episode_dir = metadata_path.parent
        raw = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
        meta = raw.get("metadata", {})
        episode_id = raw["episode_id"]

        if meta.get("source") != "teleop" and not include_all_sources:
            skipped_non_teleop.append(episode_id)
            continue

        report = validate_episode_directory(episode_dir)
        error_codes = sorted({issue.code for issue in report["issues"] if issue.severity == "ERROR"})

        include = True
        reasons = []
        if error_codes:
            include = False
            reasons.append(f"validation_errors: {','.join(error_codes)}")
        if episode_id in manual_exclusions:
            include = False
            reasons.append(manual_exclusions[episode_id])

        rows.append({
            "episode_id": episode_id,
            "source_run": meta.get("source_run") or "",
            "schema_version": meta.get("schema_version") or "",
            "source": meta.get("source") or "",
            "object_category": meta.get("object_category") or "",
            "object_instance_id": meta.get("object_instance_id") or "",
            "environment_id": meta.get("environment_id") or "",
            "success": meta.get("success"),
            "action_source": meta.get("action_source") or "",
            "usable_frame_count": report["num_steps"],
            "split": split_lookup.get(episode_id, ""),
            "include_in_training": include,
            "exclusion_reason": "; ".join(reasons),
        })
    return rows, skipped_non_teleop


def write_manifest_csv(rows: list[dict], output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="manifest CSV path")
    parser.add_argument("--splits", type=Path, default=None, help="split manifest from scripts/create_vla_splits.py")
    parser.add_argument("--exclusions", type=Path, default=None, help="YAML mapping episode_id -> manual exclusion reason")
    parser.add_argument("--include-all-sources", action="store_true", help="debug only -- do not filter to source=='teleop'")
    args = parser.parse_args()

    if not args.episodes_dir.is_dir():
        print(f"Episodes directory not found: {args.episodes_dir}")
        return 2

    rows, skipped_non_teleop = build_manifest(
        args.episodes_dir, splits_path=args.splits, exclusions_path=args.exclusions,
        include_all_sources=args.include_all_sources,
    )
    write_manifest_csv(rows, args.output)

    included = sum(1 for r in rows if r["include_in_training"])
    print(f"Manifest: {args.output}")
    print(f"Episodes in manifest: {len(rows)}   include_in_training=True: {included}   excluded: {len(rows) - included}")
    if skipped_non_teleop:
        print(f"Skipped {len(skipped_non_teleop)} non-teleop episode(s) (not physical data): {skipped_non_teleop}")
        print("Pass --include-all-sources to include them anyway (debug only).")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
