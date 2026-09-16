#!/usr/bin/env python
"""Compute Day 4.75 tracking metrics from a live_grounding.py session directory.

Reads frames.csv (per-frame state), events.csv (state transitions/identity
switches), and failures.csv (manual ok/fail judgments, if any) from a
session directory and writes summary.json.

Example:
    python scripts/summarize_tracking_session.py outputs/live_tracking/tracking_20260914_201500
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


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def _to_bool(value: str) -> bool:
    return value == "True"


def _to_float(value: str) -> float | None:
    return float(value) if value not in ("", None) else None


def load_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarize(frames: list[dict], events: list[dict], failures: list[dict]) -> dict:
    if not frames:
        return {"number_frames": 0}

    frames = sorted(frames, key=lambda r: int(r["frame_id"]))
    timestamps = [float(r["timestamp"]) for r in frames]
    duration_s = max(timestamps) - min(timestamps) if len(timestamps) > 1 else 0.0

    # --- Acquisition -------------------------------------------------------
    acquisition_rows = [
        r for r in frames
        if r["bbox_source"] == "grounding" and not _to_bool(r["semantic_verification"]) and not _to_bool(r["reacquisition_attempt"])
    ]
    acquisition_success = [r for r in acquisition_rows if _to_bool(r["target_visible"])]
    acquisition_latencies = [float(r["dino_latency_ms"]) for r in acquisition_rows]

    # --- Tracking ------------------------------------------------------------
    post_acquisition = [r for r in frames if r["target_state"] in ("TRACKING", "VERIFYING")]
    retained = [r for r in post_acquisition if _to_bool(r["target_visible"])]
    lost_events = [e for e in events if e["event_type"] == "STATE_CHANGE" and e["detail"].endswith("-> LOST")]
    tracking_starts = [
        e for e in events if e["event_type"] == "STATE_CHANGE" and e["detail"].endswith("-> TRACKING")
    ]
    identity_switches = [r for r in frames if _to_bool(r["identity_switch"])]
    visible_frames = [r for r in frames if _to_bool(r["target_visible"])]

    pure_tracking_rows = [r for r in frames if r["bbox_source"] == "tracking"]
    tracker_latencies_pure = [float(r["tracker_latency_ms"]) for r in pure_tracking_rows if r["tracker_latency_ms"]]

    track_durations = _track_durations(frames)

    # --- Reacquisition -------------------------------------------------------
    reacquisition_attempts = [r for r in frames if _to_bool(r["reacquisition_attempt"])]
    reacquisition_successes = [r for r in reacquisition_attempts if _to_bool(r["reacquisition_success"])]
    reacquisition_time_s, dino_calls_per_reacquisition = _reacquisition_stats(events, frames)

    # --- Stability -----------------------------------------------------------
    jitters = [float(r["bbox_jitter"]) for r in frames if r["bbox_jitter"] not in ("", None)]
    center_x = [float(r["bbox_center_x"]) for r in visible_frames if r["bbox_center_x"] not in ("", None)]
    center_y = [float(r["bbox_center_y"]) for r in visible_frames if r["bbox_center_y"] not in ("", None)]

    # --- Compute ---------------------------------------------------------------
    dino_rows = [r for r in frames if _to_bool(r["dino_called"])]
    dino_latencies = [float(r["dino_latency_ms"]) for r in dino_rows]
    all_tracker_latencies = [float(r["tracker_latency_ms"]) for r in frames if float(r["tracker_latency_ms"] or 0) > 0]

    # --- Manual judgments (failures.csv) -- same convention as Day 4 --------
    successes = [r for r in failures if r["outcome"] == "SUCCESS"]
    judged_failures = [r for r in failures if r["outcome"] == "FAILURE"]
    wrong_instance = [r for r in judged_failures if r["failure_type"] == "WRONG_INSTANCE"]

    def rate(numerator: list, denominator: list) -> float:
        return len(numerator) / len(denominator) if denominator else 0.0

    return {
        "number_frames": len(frames),
        "session_duration_s": round(duration_s, 1),
        "acquisition": {
            "attempt_count": len(acquisition_rows),
            "initial_acquisition_success_rate": rate(acquisition_success, acquisition_rows),
            "initial_acquisition_latency_ms_mean": statistics.fmean(acquisition_latencies) if acquisition_latencies else 0.0,
            "failed_detection_rate": 1.0 - rate(acquisition_success, acquisition_rows) if acquisition_rows else 0.0,
            "wrong_instance_rate_of_judged_failures": rate(wrong_instance, judged_failures),
            "judged_success_rate": rate(successes, failures),
        },
        "tracking": {
            "target_retention_rate": rate(retained, post_acquisition),
            "lost_target_rate_per_acquisition": rate(lost_events, tracking_starts),
            "identity_switch_rate_per_visible_frame": rate(identity_switches, visible_frames),
            "mean_track_duration_s": statistics.fmean(track_durations) if track_durations else 0.0,
            "num_tracks": len(track_durations),
            "tracker_fps_pure_tracking": (1000.0 / statistics.fmean(tracker_latencies_pure)) if tracker_latencies_pure else 0.0,
            "tracker_latency_ms_p50_pure_tracking": _percentile(tracker_latencies_pure, 50),
            "tracker_latency_ms_p95_pure_tracking": _percentile(tracker_latencies_pure, 95),
        },
        "reacquisition": {
            "attempt_count": len(reacquisition_attempts),
            "reacquisition_success_rate": rate(reacquisition_successes, reacquisition_attempts),
            "mean_reacquisition_time_s": statistics.fmean(reacquisition_time_s) if reacquisition_time_s else 0.0,
            "mean_dino_calls_per_reacquisition": statistics.fmean(dino_calls_per_reacquisition) if dino_calls_per_reacquisition else 0.0,
        },
        "stability": {
            "mean_bbox_jitter": statistics.fmean(jitters) if jitters else 0.0,
            "p95_bbox_jitter": _percentile(jitters, 95),
            "center_x_variance": statistics.variance(center_x) if len(center_x) > 1 else 0.0,
            "center_y_variance": statistics.variance(center_y) if len(center_y) > 1 else 0.0,
        },
        "compute": {
            "dino_calls_per_sec": (len(dino_rows) / duration_s) if duration_s > 0 else 0.0,
            "dino_latency_ms_p50": _percentile(dino_latencies, 50),
            "dino_latency_ms_p95": _percentile(dino_latencies, 95),
            "tracker_latency_ms_p50_all_calls": _percentile(all_tracker_latencies, 50),
            "tracker_latency_ms_p95_all_calls": _percentile(all_tracker_latencies, 95),
            "effective_target_update_fps": (len(frames) / duration_s) if duration_s > 0 else 0.0,
        },
    }


def _track_durations(frames: list[dict]) -> list[float]:
    """Contiguous target_visible==True runs, measured in wall-clock seconds."""
    durations = []
    start_ts = None
    prev_ts = None
    for r in frames:
        visible = _to_bool(r["target_visible"])
        ts = float(r["timestamp"])
        if visible and start_ts is None:
            start_ts = ts
        elif not visible and start_ts is not None:
            durations.append(prev_ts - start_ts)
            start_ts = None
        prev_ts = ts
    if start_ts is not None and prev_ts is not None:
        durations.append(prev_ts - start_ts)
    return [d for d in durations if d > 0]


def _reacquisition_stats(events: list[dict], frames: list[dict]) -> tuple[list[float], list[int]]:
    """For each LOST -> (eventual) TRACKING transition, elapsed time and
    number of reacquisition_attempt frames in between."""
    state_changes = sorted(
        (e for e in events if e["event_type"] == "STATE_CHANGE"),
        key=lambda e: float(e["timestamp"]),
    )
    times, counts = [], []
    lost_ts = None
    for e in state_changes:
        ts = float(e["timestamp"])
        if e["detail"].endswith("-> LOST"):
            lost_ts = ts
        elif e["detail"].startswith("REACQUIRING -> TRACKING") and lost_ts is not None:
            times.append(ts - lost_ts)
            attempts = sum(
                1 for r in frames if _to_bool(r["reacquisition_attempt"]) and lost_ts <= float(r["timestamp"]) <= ts
            )
            counts.append(attempts)
            lost_ts = None
    return times, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_dir", type=Path)
    args = parser.parse_args()

    frames = load_csv(args.session_dir / "frames.csv")
    events = load_csv(args.session_dir / "events.csv")
    failures = load_csv(args.session_dir / "failures.csv")

    if not frames:
        print(f"No frames.csv found (or it's empty) in {args.session_dir}")
        sys.exit(1)

    metrics = summarize(frames, events, failures)
    print(f"Session: {args.session_dir}")
    print(json.dumps(metrics, indent=2))

    out_path = args.session_dir / "summary.json"
    out_path.write_text(json.dumps(metrics, indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
