"""Validate one persisted RoverEpisode directory, or a directory of them.

    python scripts/validate_vla_dataset.py --path tests/vla/fixtures/simple_rover_episode
    python scripts/validate_vla_dataset.py --path datasets/custom/vla/some_run --dataset

Exit code 0 if valid, 1 if not (same convention as scripts/validate_data.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla.config import load_vla_config
from vla.schemas import PHYSICAL_TELEOP_SCHEMA_VERSION
from vla.teleop.config import DEFAULT_TELEOP_CONFIG, TeleopConfigError, load_teleop_config
from vla.validation import action_bounds_from_config, validate_dataset, validate_episode_directory, validate_teleop_promoted_episode


def _print_issues(label: str, issues: list) -> None:
    for issue in issues:
        print(f"  [{issue.severity}] {label}: {issue.code} -- {issue.detail}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, required=True, help="one episode dir, or a dataset dir of episode dirs")
    parser.add_argument("--dataset", action="store_true", help="treat --path as a directory of episode directories")
    parser.add_argument("--require-front-right", action="store_true")
    parser.add_argument("--no-action-bounds", action="store_true", help="skip configs/vla.yaml action-bounds check")
    parser.add_argument("--teleop", action="store_true", help="also apply physical-teleop checks (source, provenance, schema match, minimum frames)")
    parser.add_argument("--teleop-config", type=Path, default=DEFAULT_TELEOP_CONFIG, help="source of wheel_velocity_bounds for --teleop")
    parser.add_argument("--schema-version", default=PHYSICAL_TELEOP_SCHEMA_VERSION,
                       help="expected schema for --teleop (default: 3.0, the current physical rover contract)")
    parser.add_argument("--vla-config", type=Path, default=None,
                       help="configs/vla.yaml-shaped file, for --teleop's body-space action bounds "
                            "(schema 1.0/3.0 only; default: configs/vla.yaml)")
    parser.add_argument("--min-usable-frames", type=int, default=10)
    parser.add_argument("--report", type=Path, default=None, help="write a JSON report here")
    args = parser.parse_args()

    if args.teleop:
        wheel_velocity_bounds = None
        teleop_action_bounds = None
        if not args.no_action_bounds:
            try:
                wheel_velocity_bounds = load_teleop_config(args.teleop_config).wheel_velocity_bounds
            except TeleopConfigError as exc:
                print(f"CONFIGURATION ERROR reading {args.teleop_config}: {exc}")
                return 2
            teleop_action_bounds = action_bounds_from_config(load_vla_config(args.vla_config))
        episode_dirs = sorted(p.parent for p in args.path.glob("*/metadata.yaml")) if args.dataset else [args.path]
        errors = 0
        warnings = 0
        for d in episode_dirs:
            issues = validate_teleop_promoted_episode(d, expected_schema_version=args.schema_version,
                                                      min_usable_frames=args.min_usable_frames,
                                                      action_bounds=teleop_action_bounds,
                                                      wheel_velocity_bounds=wheel_velocity_bounds)
            _print_issues(d.name, issues)
            errors += sum(1 for i in issues if i.severity == "ERROR")
            warnings += sum(1 for i in issues if i.severity == "WARNING")
        print(f"Teleop checks -- episodes: {len(episode_dirs)}   Errors: {errors}   Warnings: {warnings}")
        print("\nVALIDATION PASSED" if errors == 0 else "\nVALIDATION FAILED")
        return 0 if errors == 0 else 1

    action_bounds = None if args.no_action_bounds else action_bounds_from_config(load_vla_config())

    if args.dataset:
        report = validate_dataset(args.path, action_bounds=action_bounds)
        print(f"Dataset: {args.path}")
        print(f"Episodes: {report['num_episodes']}")
        for name, episode_report in report["episodes"].items():
            if episode_report["issues"]:
                _print_issues(name, episode_report["issues"])
        _print_issues("(cross-episode)", report["cross_episode_issues"])
        print(f"Errors: {report['errors']}   Warnings: {report['warnings']}")
        valid = report["valid"]
    else:
        report = validate_episode_directory(args.path, action_bounds=action_bounds, require_front_right=args.require_front_right)
        errors = sum(1 for i in report["issues"] for _ in [i] if i.severity == "ERROR")
        warnings = sum(1 for i in report["issues"] if i.severity == "WARNING")
        print(f"Episode: {args.path}")
        print(f"Episode ID: {report['episode_id']}")
        print(f"Steps: {report['num_steps']}")
        _print_issues(str(args.path.name), report["issues"])
        stats = report["temporal_stats"]
        if stats.get("mean_hz") is not None:
            print(f"Mean Hz: {stats['mean_hz']:.2f}   Median Hz: {stats['median_hz']:.2f}   "
                  f"P95 dt: {stats['p95_dt_s']:.4f}s   Largest gap: {stats['largest_gap_s']:.4f}s")
        print(f"Errors: {errors}   Warnings: {warnings}")
        valid = errors == 0

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)

        def _serialize(obj):
            if hasattr(obj, "__dict__"):
                return obj.__dict__
            return str(obj)

        args.report.write_text(json.dumps(report, indent=2, default=_serialize), encoding="utf-8")
        print(f"\nWrote report: {args.report}")

    print("\nVALIDATION PASSED" if valid else "\nVALIDATION FAILED")
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
