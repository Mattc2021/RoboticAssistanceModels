#!/usr/bin/env python
"""Compute live-evaluation metrics from a pre-tracking live_grounding.py session log.

Example:
    python scripts/summarize_live_session.py outputs/live_grounding/session_20260911_140000
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from grounding.expression_parser import parse_expression_v2  # noqa: E402


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def load_rows(session_dir: Path) -> list[dict]:
    path = session_dir / "session_log.csv"
    if not path.is_file():
        raise FileNotFoundError(f"No session_log.csv found in {session_dir}")
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def is_spatial_command(prompt: str) -> bool:
    return parse_expression_v2(prompt).supported


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    successes = [r for r in rows if r["outcome"] == "SUCCESS"]
    failures = [r for r in rows if r["outcome"] == "FAILURE"]

    def competing(r: dict) -> int | None:
        return int(r["num_competing_objects"]) if r["num_competing_objects"] not in ("", None) else None

    single = [r for r in rows if (competing(r) or 0) <= 1]
    multi = [r for r in rows if (competing(r) or 0) >= 2]
    spatial = [r for r in rows if is_spatial_command(r["prompt"])]

    def success_rate(subset: list[dict]) -> float:
        if not subset:
            return 0.0
        return sum(1 for r in subset if r["outcome"] == "SUCCESS") / len(subset)

    latencies = [float(r["total_latency_ms"]) for r in rows if r["total_latency_ms"]]
    failed_detections = sum(1 for r in rows if r["num_candidates"] == "0")
    wrong_instance = sum(1 for r in failures if r["failure_type"] == "WRONG_INSTANCE")

    failure_breakdown: dict[str, int] = {}
    for r in failures:
        failure_breakdown[r["failure_type"]] = failure_breakdown.get(r["failure_type"], 0) + 1

    return {
        "number_commands": n,
        "live_target_selection_success_rate": success_rate(rows),
        "single_object_success_rate": success_rate(single),
        "multi_instance_success_rate": success_rate(multi),
        "spatial_command_success_rate": success_rate(spatial),
        "failed_detection_rate": (failed_detections / n) if n else 0.0,
        "wrong_instance_rate": (wrong_instance / len(failures)) if failures else 0.0,
        "median_latency_ms": statistics.median(latencies) if latencies else 0.0,
        "p95_latency_ms": _percentile(latencies, 95),
        "effective_fps": (1000.0 / statistics.median(latencies)) if latencies else 0.0,
        "num_successes": len(successes),
        "num_failures": len(failures),
        "num_single_object_commands": len(single),
        "num_multi_instance_commands": len(multi),
        "num_spatial_commands": len(spatial),
        "failure_breakdown": failure_breakdown,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_dir", type=Path)
    args = parser.parse_args()

    rows = load_rows(args.session_dir)
    if not rows:
        print(f"No judged commands (ok/fail) logged in {args.session_dir}/session_log.csv yet.")
        sys.exit(1)

    metrics = summarize(rows)
    print(f"Session: {args.session_dir}")
    print(f"Commands judged: {metrics['number_commands']}\n")
    for key, value in metrics.items():
        print(f"  {key}: {value}")

    out_path = args.session_dir / "live_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
