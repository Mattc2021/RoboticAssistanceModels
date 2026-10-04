"""Split a generated RoverEpisode dataset into train/val/test manifests,
by whole episode -- never by frame.

Default grouping is per-episode (`--group-by episode`), which is always
safe and non-degenerate regardless of how many distinct objects/
environments exist. `--group-by object` or `--group-by environment`
additionally guarantee that every episode of the same object instance (or
environment) lands in the same split -- a stricter generalization split,
recommended once the object/environment catalog is large enough that this
doesn't starve a split (with only a handful of distinct objects, grouping
by object can leave val/test empty; this script reports that plainly
rather than silently producing a degenerate split).

Usage:
    python scripts/create_vla_splits.py --episodes-dir datasets/custom/vla/rover_episodes/approach_v1 \\
        --output datasets/custom/vla/splits/approach_v1.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml

from data.splitting import group_key_to_split, split_by_group, write_split_manifest

_GROUP_BY_TO_RECORD_KEY = {
    "episode": "sample_id",
    "object": "object_instance_id",
    "environment": "environment_id",
}


def _load_episode_records(episodes_dir: Path) -> list[dict]:
    records = []
    for metadata_path in sorted(episodes_dir.glob("*/metadata.yaml")):
        raw = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
        meta = raw["metadata"]
        records.append({
            "episode_id": raw["episode_id"],
            "sample_id": raw["episode_id"],
            "object_instance_id": meta.get("object_instance_id"),
            "environment_id": meta.get("environment_id"),
        })
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="split manifest YAML path")
    parser.add_argument("--group-by", choices=["episode", "object", "environment"], default="episode")
    parser.add_argument("--train", type=float, default=0.7)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--salt", default="", help="changes the deterministic hash assignment without changing ratios")
    args = parser.parse_args()

    records = _load_episode_records(args.episodes_dir)
    if not records:
        print(f"No episodes found under {args.episodes_dir} (looked for */metadata.yaml)")
        return 1

    group_key = _GROUP_BY_TO_RECORD_KEY[args.group_by]
    if any(r[group_key] is None for r in records):
        print(f"--group-by {args.group_by} requires every episode's metadata to set {group_key!r}; some are missing it.")
        return 1

    ratios = {"train": args.train, "validation": args.val, "test": args.test}
    assignment = split_by_group(records, group_by=group_key, ratios=ratios, salt=args.salt)
    lookup = group_key_to_split(assignment)

    episode_splits: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    for record in records:
        split_name = lookup[record[group_key]]
        episode_splits[split_name].append(record["episode_id"])

    # Sanity check: no episode ID appears in more than one split.
    seen: dict[str, str] = {}
    for split_name, episode_ids in episode_splits.items():
        for episode_id in episode_ids:
            if episode_id in seen:
                raise RuntimeError(f"leakage detected: {episode_id} in both {seen[episode_id]!r} and {split_name!r}")
            seen[episode_id] = split_name

    write_split_manifest(args.output, episode_splits)

    print(f"Grouped by: {args.group_by} ({group_key})")
    for split_name, episode_ids in episode_splits.items():
        print(f"  {split_name}: {len(episode_ids)} episodes")
    empty_splits = [s for s, ids in episode_splits.items() if not ids]
    if empty_splits:
        print(f"\nWARNING: {empty_splits} ended up empty -- with only "
              f"{len(set(r[group_key] for r in records))} distinct {group_key!r} value(s), "
              f"grouping this way can starve a split. Consider --group-by episode instead.")
    print(f"\nWrote split manifest: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
