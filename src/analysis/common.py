"""Shared EDA utilities: table/plot writers, temporal statistics, and the
data-quality record shape every *_eda.py module reports through. Nothing
here mutates an input dataset -- every function reads and returns/writes
new files under a caller-supplied output path.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DPI = 150
FIGSIZE_WIDE = (9, 5)
FIGSIZE_SQUARE = (7, 6)

REFERENCE_ARM_LABEL = "REFERENCE ARM DATASET - SOFTWARE VALIDATION ONLY"
# These match vla.lerobot_writer.action_schema_label()'s machine labels exactly, so EDA output
# and the written LeRobot dataset metadata always agree on what a schema is called.
LEGACY_VELOCITY_SCHEMA_LABEL = "LEGACY_VELOCITY_ACTION_SCHEMA_1_0"
WHEEL_VELOCITY_SCHEMA_LABEL = "WHEEL_VELOCITY_ACTION_SCHEMA_2_0"
DATA_NOT_YET_AVAILABLE = "DATA NOT YET AVAILABLE"


@dataclass(frozen=True)
class DataQualityIssue:
    dataset: str
    check: str
    count: int
    severity: str  # "INFO" | "WARNING" | "ERROR"
    notes: str = ""


def ensure_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_fig(fig, path: Path) -> None:
    """Writes a PNG at report-ready resolution and closes the figure --
    callers never need to remember to close() themselves."""
    path = Path(path)
    ensure_dir(path.parent)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def write_csv_table(rows: list[dict], path: Path, fieldnames: Optional[list[str]] = None) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    if not rows:
        # Still write a header-only file so downstream tooling never has to
        # special-case "the table doesn't exist" vs. "the table is empty".
        with path.open("w", newline="", encoding="utf-8") as f:
            if fieldnames:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        return
    fieldnames = fieldnames or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_data_quality_csv(issues: list[DataQualityIssue], path: Path) -> None:
    write_csv_table([asdict(i) for i in issues], path, fieldnames=["dataset", "check", "count", "severity", "notes"])


def write_json(obj: Any, path: Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


def descriptive_stats(values: Sequence[float]) -> dict:
    """count/mean/median/std/min/max/P25/P75/P95. Returns a dict of Nones
    (never fabricated numbers) if `values` is empty."""
    values = list(values)
    if not values:
        return {"count": 0, "mean": None, "median": None, "std": None, "min": None, "max": None, "p25": None, "p75": None, "p95": None}
    sorted_values = sorted(values)

    def _pct(p: float) -> float:
        if len(sorted_values) == 1:
            return sorted_values[0]
        idx = p * (len(sorted_values) - 1)
        lo, hi = int(math.floor(idx)), int(math.ceil(idx))
        if lo == hi:
            return sorted_values[lo]
        frac = idx - lo
        return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac

    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "p25": _pct(0.25),
        "p75": _pct(0.75),
        "p95": _pct(0.95),
    }


def temporal_stats(timestamps: Sequence[float], gap_threshold_s: Optional[float] = None) -> dict:
    """mean/median Hz, median/P95/max dt, and a count of gaps exceeding
    `gap_threshold_s` (if given) -- informational, never assumes a constant
    sample rate is required."""
    timestamps = sorted(float(t) for t in timestamps)
    if len(timestamps) < 2:
        return {
            "num_samples": len(timestamps), "mean_hz": None, "median_hz": None,
            "median_dt_s": None, "p95_dt_s": None, "max_dt_s": None, "num_gaps_above_threshold": None,
        }
    deltas = [b - a for a, b in zip(timestamps, timestamps[1:])]
    positive_deltas = [d for d in deltas if d > 0]
    mean_dt = statistics.mean(positive_deltas) if positive_deltas else None
    median_dt = statistics.median(positive_deltas) if positive_deltas else None
    stats = descriptive_stats(deltas)
    return {
        "num_samples": len(timestamps),
        "mean_hz": (1.0 / mean_dt) if mean_dt else None,
        "median_hz": (1.0 / median_dt) if median_dt else None,
        "median_dt_s": median_dt,
        "p95_dt_s": stats["p95"],
        "max_dt_s": stats["max"],
        "num_gaps_above_threshold": (
            sum(1 for d in deltas if d > gap_threshold_s) if gap_threshold_s is not None else None
        ),
    }


def pearson_correlation(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """A descriptive diagnostic only -- callers must not read this as
    evidence of a linear relationship or causation."""
    import numpy as np

    xs, ys = list(xs), list(ys)
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    if statistics.pstdev(xs) == 0 or statistics.pstdev(ys) == 0:
        return None
    return float(np.corrcoef(xs, ys)[0, 1])


def apply_readable_axes(ax, *, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
