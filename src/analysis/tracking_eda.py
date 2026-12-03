"""EDA for the project's own live-session outputs: tracking sessions'
`outputs/live_tracking/<session>/{frames,events,failures}.csv` and
pre-tracking grounding sessions' `outputs/live_grounding/<session>/session_log.csv`. Reads only -- never
writes into a session directory, never infers a field that isn't actually
logged (e.g. a session with no `target_state` column reports "not
available", not a guessed state).
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt

from analysis.common import apply_readable_axes, save_fig, temporal_stats

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIVE_TRACKING_DIR = REPO_ROOT / "outputs" / "live_tracking"
DEFAULT_LIVE_GROUNDING_DIR = REPO_ROOT / "outputs" / "live_grounding"


def discover_tracking_sessions(live_tracking_dir: Optional[Path] = None) -> list[Path]:
    live_tracking_dir = Path(live_tracking_dir) if live_tracking_dir else DEFAULT_LIVE_TRACKING_DIR
    if not live_tracking_dir.is_dir():
        return []
    return sorted(d for d in live_tracking_dir.iterdir() if d.is_dir() and (d / "frames.csv").is_file())


def discover_live_grounding_sessions(live_grounding_dir: Optional[Path] = None) -> list[Path]:
    live_grounding_dir = Path(live_grounding_dir) if live_grounding_dir else DEFAULT_LIVE_GROUNDING_DIR
    if not live_grounding_dir.is_dir():
        return []
    return sorted(d for d in live_grounding_dir.iterdir() if d.is_dir() and (d / "session_log.csv").is_file())


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_tracking_session_summary(session_dir: Path) -> dict:
    session_dir = Path(session_dir)
    frames = _read_csv(session_dir / "frames.csv")
    events = _read_csv(session_dir / "events.csv")
    failures = _read_csv(session_dir / "failures.csv")

    timestamps = [float(r["timestamp"]) for r in frames if r.get("timestamp")]
    stats = temporal_stats(timestamps)
    duration_s = (timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else None

    state_counts = dict(Counter(r["target_state"] for r in frames if r.get("target_state")))
    event_counts = dict(Counter(r["event_type"] for r in events if r.get("event_type")))
    identity_switch_count = sum(1 for r in frames if r.get("identity_switch", "").lower() == "true")
    failure_outcome_counts = dict(Counter(r["outcome"] for r in failures if r.get("outcome")))

    return {
        "session_id": session_dir.name,
        "frame_count": len(frames),
        "duration_s": duration_s,
        "temporal_stats": stats,
        "state_counts": state_counts,
        "event_counts": event_counts,
        "identity_switch_count": identity_switch_count,
        "judged_failure_count": len(failures),
        "failure_outcome_counts": failure_outcome_counts,
    }


def load_live_grounding_session_summary(session_dir: Path) -> dict:
    session_dir = Path(session_dir)
    rows = _read_csv(session_dir / "session_log.csv")
    outcome_counts = dict(Counter(r["outcome"] for r in rows if r.get("outcome")))
    return {"session_id": session_dir.name, "command_count": len(rows), "outcome_counts": outcome_counts}


# --- plots --------------------------------------------------------------------


def plot_session_frame_counts(summaries: list[dict], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [s["session_id"] for s in summaries]
    counts = [s["frame_count"] for s in summaries]
    ax.bar(labels, counts, color="#4C72B0")
    apply_readable_axes(ax, title="Tracking sessions: frame count", xlabel="Session", ylabel="Number of frames")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    save_fig(fig, output_path)


def plot_session_durations(summaries: list[dict], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [s["session_id"] for s in summaries]
    durations = [s["duration_s"] or 0.0 for s in summaries]
    ax.bar(labels, durations, color="#55A868")
    apply_readable_axes(ax, title="Tracking sessions: duration", xlabel="Session", ylabel="Duration (seconds)")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    save_fig(fig, output_path)


def plot_state_frequency(summaries: list[dict], output_path: Path) -> None:
    """Only the states actually present across the given sessions' own
    frames.csv files are plotted -- no fixed state list is assumed."""
    totals = Counter()
    for s in summaries:
        totals.update(s["state_counts"])
    if not totals:
        return
    items = totals.most_common()
    fig, ax = plt.subplots(figsize=(9, 5))
    names = [k for k, _ in items]
    counts = [v for _, v in items]
    ax.bar(names, counts, color="#C44E52")
    apply_readable_axes(ax, title="Tracking state frequency (states actually logged)", xlabel="Target state", ylabel="Number of frames")
    save_fig(fig, output_path)


def plot_event_counts(summaries: list[dict], output_path: Path) -> None:
    totals = Counter()
    for s in summaries:
        totals.update(s["event_counts"])
    if not totals:
        return
    items = totals.most_common()
    fig, ax = plt.subplots(figsize=(9, 5))
    names = [k for k, _ in items]
    counts = [v for _, v in items]
    ax.bar(names, counts, color="#8172B2")
    apply_readable_axes(ax, title="Tracking events (counts across all sessions)", xlabel="Event type", ylabel="Count")
    save_fig(fig, output_path)
