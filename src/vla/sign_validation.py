"""Part 9 of the continuous-action SmolVLA deployment-path investigation:
tooling to RESOLVE whether the physical rover's real wheel response
actually matches the software sign convention this codebase already
assumes and tests (tests/vla/test_conventions.py):

    positive linear_velocity_mps    -> forward
    negative linear_velocity_mps    -> reverse
    positive angular_velocity_radps -> counterclockwise / left turn
    negative angular_velocity_radps -> clockwise / right turn

This module NEVER infers physical direction from the commanded/measured
numbers -- every record's `operator_interpretation` is exactly what a
human operator typed after watching the rover move for that one test
command. Comparing that against the expected convention (below) is
reporting a disagreement for a human to resolve, not the tool deciding
physical reality on its own.

Prepared but NOT executed: this dev environment has no physical rover, so
nothing here has been run against real hardware. See
scripts/validate_physical_sign_convention.py for the (also unexecuted)
CLI entry point.
"""
from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

OPERATOR_INTERPRETATIONS = ("forward", "backward", "left", "right", "no_motion")

SIGN_VALIDATION_CSV_FIELDS = (
    "timestamp", "commanded_linear_x", "commanded_angular_z",
    "left_wheel_velocity", "right_wheel_velocity", "operator_interpretation",
)

# What tests/vla/test_conventions.py already freezes -- the expectation this tool checks
# the operator's REAL observation against, never the other way around.
_EXPECTED_INTERPRETATION_FOR_SIGN = {
    ("linear", "positive"): "forward",
    ("linear", "negative"): "backward",
    ("angular", "positive"): "left",
    ("angular", "negative"): "right",
}


@dataclass(frozen=True)
class SignValidationRecord:
    commanded_linear_x: float
    commanded_angular_z: float
    left_wheel_velocity: float
    right_wheel_velocity: float
    operator_interpretation: str
    timestamp: Optional[float] = None

    def __post_init__(self) -> None:
        if self.operator_interpretation not in OPERATOR_INTERPRETATIONS:
            raise ValueError(
                f"operator_interpretation must be one of {OPERATOR_INTERPRETATIONS}, "
                f"got {self.operator_interpretation!r}"
            )
        if self.commanded_linear_x != 0 and self.commanded_angular_z != 0:
            raise ValueError(
                "a sign-validation command must isolate ONE axis at a time "
                "(commanded_linear_x and commanded_angular_z cannot both be nonzero)"
            )


def make_record(
    commanded_linear_x: float, commanded_angular_z: float,
    left_wheel_velocity: float, right_wheel_velocity: float,
    operator_interpretation: str, *, timestamp: Optional[float] = None,
) -> SignValidationRecord:
    return SignValidationRecord(
        commanded_linear_x=commanded_linear_x, commanded_angular_z=commanded_angular_z,
        left_wheel_velocity=left_wheel_velocity, right_wheel_velocity=right_wheel_velocity,
        operator_interpretation=operator_interpretation,
        timestamp=timestamp if timestamp is not None else time.time(),
    )


def append_record(path: Path, record: SignValidationRecord) -> None:
    """Append-only -- never truncates or rewrites prior rows, so a multi-command
    validation session accumulates one row per tested command."""
    path = Path(path)
    is_new = not path.is_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SIGN_VALIDATION_CSV_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(asdict(record))


def load_records(path: Path) -> list[SignValidationRecord]:
    with Path(path).open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [
            SignValidationRecord(
                commanded_linear_x=float(row["commanded_linear_x"]),
                commanded_angular_z=float(row["commanded_angular_z"]),
                left_wheel_velocity=float(row["left_wheel_velocity"]),
                right_wheel_velocity=float(row["right_wheel_velocity"]),
                operator_interpretation=row["operator_interpretation"],
                timestamp=float(row["timestamp"]) if row["timestamp"] else None,
            )
            for row in reader
        ]


def expected_interpretation(record: SignValidationRecord) -> Optional[str]:
    """What the SOFTWARE convention predicts for this one command -- used only to compare
    against the operator's own real observation, never to replace it."""
    if record.commanded_linear_x != 0:
        return _EXPECTED_INTERPRETATION_FOR_SIGN[("linear", "positive" if record.commanded_linear_x > 0 else "negative")]
    if record.commanded_angular_z != 0:
        return _EXPECTED_INTERPRETATION_FOR_SIGN[("angular", "positive" if record.commanded_angular_z > 0 else "negative")]
    return "no_motion"


def summarize_sign_validation(records: list[SignValidationRecord]) -> dict:
    """Per-record MATCH/MISMATCH against the software convention, plus an overall verdict.
    A single MISMATCH is a real, actionable finding -- it means either the rover's physical
    wiring (motor direction, wheel-side swap) or the software convention itself needs
    correcting, resolved by a human, never by this tool flipping a sign automatically."""
    rows = []
    for record in records:
        expected = expected_interpretation(record)
        rows.append({
            "record": record, "expected_interpretation": expected,
            "match": record.operator_interpretation == expected,
        })
    mismatches = [r for r in rows if not r["match"]]
    return {
        "num_records": len(records),
        "num_mismatches": len(mismatches),
        "all_match": len(mismatches) == 0 and len(records) > 0,
        "mismatches": mismatches,
    }
