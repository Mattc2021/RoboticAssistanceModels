#!/usr/bin/env python
"""Aggregate grounding/tracking failure logs into one hard-negatives dataset.

Discovers whichever failure-log formats are actually present under
--outputs (does not assume every run directory has the same files),
normalizes them into a canonical failure taxonomy, and deduplicates the
same underlying failure when independently observed by more than one
stage (e.g. a RefCOCO regression seen by both reranker versions). Stage
keys are listed in src/data/hard_negatives.py.

Example:
    python scripts/aggregate_failures.py --outputs outputs/ --output datasets/custom/hard_negatives/v1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from data.hard_negatives import aggregate_failures, discover_experiment_dirs, write_negatives_csv  # noqa: E402
from data.manifest import write_metadata  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", type=Path, default=_REPO_ROOT / "outputs")
    parser.add_argument("--output", type=Path, default=_REPO_ROOT / "datasets" / "custom" / "hard_negatives" / "v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    discovered = discover_experiment_dirs(args.outputs)
    total_sources = sum(len(v) for v in discovered.values())
    print(f"Scanning {args.outputs} ...")
    for source_type, dirs in discovered.items():
        print(f"  {source_type}: {len(dirs)} run(s)")

    if total_sources == 0:
        print("\nNo failure logs found. Nothing to aggregate.")
        return

    records = aggregate_failures(args.outputs)
    args.output.mkdir(parents=True, exist_ok=True)
    write_negatives_csv(args.output / "negatives.csv", records)

    failure_type_counts: dict[str, int] = {}
    multi_stage = 0
    for r in records:
        failure_type_counts[r.failure_type] = failure_type_counts.get(r.failure_type, 0) + 1
        if len(r.observed_in) > 1:
            multi_stage += 1

    print(f"\n{len(records)} hard negatives written to {args.output / 'negatives.csv'}")
    print(f"({multi_stage} observed by more than one experiment stage, merged into one record each)")
    print("\nBy canonical failure type:")
    for ftype, count in sorted(failure_type_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {ftype}: {count}")

    write_metadata(
        args.output / "metadata.yaml",
        name="hard_negatives",
        version=1,
        created_by_script="scripts/aggregate_failures.py",
        source_sessions=[str(p) for dirs in discovered.values() for p in dirs],
        counts={"negative_count": len(records)},
        modalities=["language", "bbox"],
        purpose=["future_targeted_finetuning"],
        repo_root=_REPO_ROOT,
    )
    print(f"\nWrote {args.output / 'metadata.yaml'}")


if __name__ == "__main__":
    main()
