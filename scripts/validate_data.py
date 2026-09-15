#!/usr/bin/env python
"""Validate a curated dataset, or report registry-wide dataset status.

Examples:
    python scripts/validate_data.py --path outputs/tmp/rover_tracking_test
    python scripts/validate_data.py --dataset rover_tracking
    python scripts/validate_data.py --status
    python scripts/validate_data.py --dataset rover_tracking --summary
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from data.registry import list_datasets  # noqa: E402
from data.validation import (  # noqa: E402
    validate_grounding_dataset,
    validate_hard_negatives_dataset,
    validate_tracking_dataset,
    write_validation_report,
)

VALIDATORS = {
    "tracking": validate_tracking_dataset,
    "grounding": validate_grounding_dataset,
    "hard_negatives": validate_hard_negatives_dataset,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=None, help="Dataset name as it appears in configs/datasets.yaml")
    parser.add_argument("--path", type=Path, default=None, help="Direct path to a curated dataset directory")
    parser.add_argument(
        "--type", choices=list(VALIDATORS), default=None,
        help="Validator to use; inferred from the directory's files if omitted",
    )
    parser.add_argument("--status", action="store_true", help="Print every registry dataset's status and exit")
    parser.add_argument("--summary", action="store_true", help="Print dataset statistics instead of/alongside validation")
    return parser.parse_args()


def infer_dataset_type(path: Path) -> str | None:
    if (path / "sequences.csv").is_file():
        return "tracking"
    if (path / "negatives.csv").is_file():
        return "hard_negatives"
    if (path / "samples.csv").is_file():
        return "grounding"
    return None


def print_status_table() -> None:
    datasets = list_datasets()
    name_width = max((len(d.get("name", "")) for d in datasets), default=20)
    print(f"{'Dataset':<{name_width}}  Status")
    for d in datasets:
        print(f"{d.get('name', '?'):<{name_width}}  {d.get('status', '?')}")


def print_summary(dataset_type: str, path: Path) -> None:
    if dataset_type == "tracking":
        sequences = _load_csv(path / "sequences.csv")
        frames = _load_csv(path / "frames.csv")
        durations = [float(s["duration_seconds"]) for s in sequences if s.get("duration_seconds")]
        print(f"Sequences: {len(sequences)}")
        print(f"Frames: {len(frames)}")
        print(f"Unique prompts: {len({s['prompt'] for s in sequences})}")
        print(f"Unique target categories: {len({s['target_category'] for s in sequences if s.get('target_category')})}")
        print(f"Average sequence duration (s): {statistics.fmean(durations) if durations else 0.0:.2f}")
        print(f"Occlusion sequences: {sum(1 for s in sequences if s.get('contains_occlusion') == 'True')}")
        print(f"Camera-motion sequences: {sum(1 for s in sequences if s.get('contains_camera_motion') == 'True')}")
        print(f"Target-motion sequences: {sum(1 for s in sequences if s.get('contains_target_motion') == 'True')}")
        print(f"Successful acquisitions: {sum(1 for s in sequences if s.get('acquisition_success') == 'True')}")
        print(f"Identity switches (total): {sum(int(s.get('identity_switch_count') or 0) for s in sequences)}")
        reacq = [s for s in sequences if s.get("reacquisition_attempted") == "True"]
        print(f"Reacquisition attempts: {len(reacq)}")
        print(f"Reacquisition successes: {sum(1 for s in reacq if s.get('reacquisition_success') == 'True')}")
    elif dataset_type == "grounding":
        samples = _load_csv(path / "samples.csv")
        from grounding.expression_parser import classify_expression, parse_expression

        spatial = sum(1 for s in samples if parse_expression(s["prompt"]).supported)
        print(f"Images/samples: {len(samples)}")
        print(f"Unique expressions: {len({s['prompt'] for s in samples})}")
        print(f"Unique target categories: {len({s['target_category'] for s in samples if s.get('target_category')})}")
        print(f"Spatial expressions: {spatial}")
        print(f"Failures: {sum(1 for s in samples if s.get('outcome') == 'FAILURE')}")
    elif dataset_type == "hard_negatives":
        negatives = _load_csv(path / "negatives.csv")
        print(f"Negatives: {len(negatives)}")
        print(f"Unique failure types: {len({n['failure_type'] for n in negatives})}")
        print(f"Unique source stages: {len({n['source_stage'] for n in negatives})}")


def _load_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    args = parse_args()

    if args.status:
        print_status_table()
        return

    path = args.path
    if path is None and args.dataset is not None:
        from data.registry import get_dataset

        entry = get_dataset(args.dataset)
        if entry is None or not entry.get("local_path"):
            print(f"No local_path found in the registry for dataset {args.dataset!r}")
            sys.exit(1)
        path = _REPO_ROOT / entry["local_path"]

    if path is None:
        print("Provide --path, --dataset, or --status")
        sys.exit(1)

    dataset_type = args.type or infer_dataset_type(path)
    if dataset_type is None:
        print(f"Could not infer dataset type at {path} (no sequences.csv/samples.csv/negatives.csv found)")
        sys.exit(1)

    if args.summary:
        print_summary(dataset_type, path)
        if not args.status:
            return

    report = VALIDATORS[dataset_type](path)
    report["dataset"] = args.dataset or str(path)
    write_validation_report(report, path / "validation_report.json")

    print(f"\nDataset: {report['dataset']}")
    print(f"Schema version: {report['schema_version']}")
    print(f"Valid: {report['valid']}")
    print(f"Errors: {report['errors']}   Warnings: {report['warnings']}")
    for issue in report["issues"][:30]:
        print(f"  [{issue['severity']}] {issue['code']}: {issue['detail']}")
    if len(report["issues"]) > 30:
        print(f"  ... and {len(report['issues']) - 30} more (see validation_report.json)")

    print("\nVALIDATION PASSED" if report["valid"] else "\nVALIDATION FAILED")
    sys.exit(0 if report["valid"] else 1)


if __name__ == "__main__":
    main()
