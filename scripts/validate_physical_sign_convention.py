"""Part of the continuous-action SmolVLA deployment-path investigation (docs/devlog.md):
log ONE manually-run physical sign-validation command per invocation.

This tool is PREPARED but NOT meant to be run automatically -- it exists so
an operator, with the rover powered and clear of obstacles, can manually
command one axis at a time and record what actually happened, to resolve
whether the software's [v, omega] sign convention
(tests/vla/test_conventions.py) matches the real rover's wiring BEFORE any
VLA output is ever connected to motor control.

Never infers physical direction -- --operator-interpretation must be typed
by the human who watched the rover move. Never flips any dataset or
config sign; only appends one row to a CSV log.

Run ONE of these four commands at a time, watch the rover, then log it:

    python scripts/validate_physical_sign_convention.py \\
        --linear-x 0.1 --left-wheel-velocity <measured> --right-wheel-velocity <measured> \\
        --operator-interpretation forward

    python scripts/validate_physical_sign_convention.py \\
        --linear-x -0.1 --left-wheel-velocity <measured> --right-wheel-velocity <measured> \\
        --operator-interpretation backward

    python scripts/validate_physical_sign_convention.py \\
        --angular-z 0.3 --left-wheel-velocity <measured> --right-wheel-velocity <measured> \\
        --operator-interpretation left

    python scripts/validate_physical_sign_convention.py \\
        --angular-z -0.3 --left-wheel-velocity <measured> --right-wheel-velocity <measured> \\
        --operator-interpretation right

Then review all logged commands together:

    python scripts/validate_physical_sign_convention.py --summarize --log <path>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla.sign_validation import (
    OPERATOR_INTERPRETATIONS,
    append_record,
    expected_interpretation,
    load_records,
    make_record,
    summarize_sign_validation,
)

DEFAULT_LOG_PATH = ROOT / "outputs" / "vla" / "sign_validation" / "sign_validation_log.csv"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--summarize", action="store_true", help="print a summary of an existing log instead of logging a new command")
    parser.add_argument("--linear-x", type=float, default=0.0)
    parser.add_argument("--angular-z", type=float, default=0.0)
    parser.add_argument("--left-wheel-velocity", type=float, default=None)
    parser.add_argument("--right-wheel-velocity", type=float, default=None)
    parser.add_argument("--operator-interpretation", choices=OPERATOR_INTERPRETATIONS, default=None)
    args = parser.parse_args()

    if args.summarize:
        if not args.log.is_file():
            print(f"No log found at {args.log}")
            return 1
        records = load_records(args.log)
        summary = summarize_sign_validation(records)
        print(f"Records: {summary['num_records']}   Mismatches: {summary['num_mismatches']}")
        for row in summary["mismatches"]:
            r = row["record"]
            print(
                f"  MISMATCH: commanded linear.x={r.commanded_linear_x} angular.z={r.commanded_angular_z} "
                f"-> operator said {r.operator_interpretation!r}, software convention expects "
                f"{row['expected_interpretation']!r}"
            )
        print("ALL MATCH -- physical wiring agrees with the software sign convention" if summary["all_match"]
              else "MISMATCH FOUND -- resolve before connecting VLA output to motor control")
        return 0

    if args.operator_interpretation is None or args.left_wheel_velocity is None or args.right_wheel_velocity is None:
        print("--operator-interpretation, --left-wheel-velocity, and --right-wheel-velocity are required "
              "unless --summarize is given")
        return 2

    record = make_record(
        commanded_linear_x=args.linear_x, commanded_angular_z=args.angular_z,
        left_wheel_velocity=args.left_wheel_velocity, right_wheel_velocity=args.right_wheel_velocity,
        operator_interpretation=args.operator_interpretation,
    )
    append_record(args.log, record)
    expected = expected_interpretation(record)
    print(f"Logged: linear.x={record.commanded_linear_x} angular.z={record.commanded_angular_z} "
          f"left_wheel={record.left_wheel_velocity} right_wheel={record.right_wheel_velocity} "
          f"operator_interpretation={record.operator_interpretation!r}")
    print(f"Software convention expects: {expected!r}  ({'MATCH' if expected == record.operator_interpretation else 'MISMATCH'})")
    print(f"Wrote: {args.log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
