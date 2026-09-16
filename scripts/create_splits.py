#!/usr/bin/env python
"""Create a train/validation/test split for a curated dataset, grouped by
a key that prevents leakage (never split individual frames of one
sequence across splits -- see src/data/splitting.py).

Example:
    python scripts/create_splits.py --dataset rover_tracking --path datasets/custom/tracking/v1 \\
        --group-by sequence_id --output datasets/splits/rover_tracking_v1.yaml
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from data.splitting import SUPPORTED_GROUP_KEYS, split_by_group, write_split_manifest  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--path", type=Path, required=True, help="Curated dataset directory")
    parser.add_argument("--records-file", default=None, help="sequences.csv/samples.csv; inferred if omitted")
    parser.add_argument("--group-by", choices=SUPPORTED_GROUP_KEYS, required=True)
    parser.add_argument("--train", type=float, default=0.7)
    parser.add_argument("--validation", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--salt", default="", help="Change to get a different (still deterministic) split")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _infer_records_file(path: Path) -> str:
    for candidate in ("sequences.csv", "samples.csv", "negatives.csv"):
        if (path / candidate).is_file():
            return candidate
    raise FileNotFoundError(f"No sequences.csv/samples.csv/negatives.csv found under {path}")


def main() -> None:
    args = parse_args()
    records_file = args.records_file or _infer_records_file(args.path)

    with (args.path / records_file).open(encoding="utf-8") as f:
        records = list(csv.DictReader(f))

    if not records:
        print(f"No records found in {args.path / records_file}")
        sys.exit(1)

    ratios = {"train": args.train, "validation": args.validation, "test": args.test}
    assignment = split_by_group(records, group_by=args.group_by, ratios=ratios, salt=args.salt)

    write_split_manifest(args.output, assignment)

    print(f"Split {len(records)} records (grouped by {args.group_by}) from {args.path / records_file}:")
    for split_name, values in assignment.items():
        print(f"  {split_name}: {len(values)} {args.group_by} value(s)")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
