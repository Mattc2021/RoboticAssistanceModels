#!/usr/bin/env python
"""Promote a raw live_grounding.py session into a curated dataset.

Raw session directories under outputs/ are never modified -- this only
reads from --session and writes to --output (or the registry default for
--dataset). Always try --dry-run first.

Examples:
    python scripts/promote_session.py --session outputs/live_tracking/tracking_20260914_201500 \\
        --dataset tracking --dry-run

    python scripts/promote_session.py --session outputs/live_tracking/tracking_20260914_201500 \\
        --dataset tracking
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from data.manifest import write_metadata  # noqa: E402
from data.promotion import promote_grounding_session, promote_tracking_session  # noqa: E402

DEFAULT_OUTPUT_ROOTS = {
    "tracking": _REPO_ROOT / "datasets" / "custom" / "tracking" / "v1",
    "grounding": _REPO_ROOT / "datasets" / "custom" / "grounding" / "v1",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", type=Path, required=True, help="Raw session directory under outputs/")
    parser.add_argument("--dataset", choices=["tracking", "grounding"], required=True)
    parser.add_argument("--output", type=Path, default=None, help="Defaults to datasets/custom/<dataset>/v1/")
    parser.add_argument("--media-mode", choices=["reference", "copy"], default="reference")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output or DEFAULT_OUTPUT_ROOTS[args.dataset]

    promote_fn = promote_tracking_session if args.dataset == "tracking" else promote_grounding_session
    result = promote_fn(args.session, output_dir, media_mode=args.media_mode, dry_run=args.dry_run)

    print(f"Session: {args.session}")
    if result.errors:
        print("PROMOTION FAILED")
        for err in result.errors:
            print(f"  ERROR: {err}")
        sys.exit(1)

    print(f"Frames/rows found: {result.frames_found}")
    print(f"Valid: {result.valid_frames}   Invalid: {result.invalid_frames}")
    if args.dataset == "tracking":
        print(f"Target sequences: {result.sequences_found}")
    else:
        print(f"Samples: {result.samples_found}")

    if result.warnings:
        print(f"\nWarnings ({len(result.warnings)}):")
        for w in result.warnings[:20]:
            print(f"  {w}")
        if len(result.warnings) > 20:
            print(f"  ... and {len(result.warnings) - 20} more")

    if args.dry_run:
        if args.dataset == "tracking":
            print(f"\nWould create: {result.sequences_found} tracking sequences, {result.valid_frames} frame records")
        else:
            print(f"\nWould create: {result.samples_found} grounding samples")
        print("\nNo files written (--dry-run)")
        return

    print(f"\nNew records: {result.new_records}   Already present: {result.existing_records}")

    write_metadata(
        output_dir / "metadata.yaml",
        name=f"rover_{args.dataset}",
        version=1,
        created_by_script="scripts/promote_session.py",
        source_sessions=[str(args.session)],
        counts={"sample_count" if args.dataset == "grounding" else "sequence_count": result.new_records + result.existing_records},
        modalities=["rgb", "language", "bbox"],
        purpose=[f"{args.dataset}_evaluation"],
        repo_root=_REPO_ROOT,
    )
    print(f"\nPROMOTION PASSED -- wrote to {output_dir}")


if __name__ == "__main__":
    main()
