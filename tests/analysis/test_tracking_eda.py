import csv
from pathlib import Path

from analysis.tracking_eda import (
    discover_live_grounding_sessions,
    discover_tracking_sessions,
    load_live_grounding_session_summary,
    load_tracking_session_summary,
    plot_event_counts,
    plot_session_durations,
    plot_session_frame_counts,
    plot_state_frequency,
)

FRAME_FIELDS = ["frame_id", "timestamp", "target_state", "identity_switch"]
EVENT_FIELDS = ["timestamp", "event_type"]
FAILURE_FIELDS = ["timestamp", "outcome"]


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _build_session(session_dir: Path, *, n_frames=5, states=None, identity_switches=0, failures=None) -> Path:
    states = states or ["TRACKING"] * n_frames
    rows = []
    for i in range(n_frames):
        rows.append({"frame_id": i, "timestamp": i * 0.1, "target_state": states[i % len(states)],
                     "identity_switch": "True" if i < identity_switches else "False"})
    _write_csv(session_dir / "frames.csv", FRAME_FIELDS, rows)
    _write_csv(session_dir / "events.csv", EVENT_FIELDS, [{"timestamp": 0.0, "event_type": "SESSION_START"}])
    _write_csv(session_dir / "failures.csv", FAILURE_FIELDS, failures or [])
    return session_dir


# --- missing files / empty dataset ----------------------------------------------


def test_discover_tracking_sessions_missing_dir_returns_empty(tmp_path):
    assert discover_tracking_sessions(tmp_path / "does_not_exist") == []


def test_discover_tracking_sessions_skips_dirs_without_frames_csv(tmp_path):
    (tmp_path / "not_a_session").mkdir()
    assert discover_tracking_sessions(tmp_path) == []


def test_discover_live_grounding_sessions_missing_dir_returns_empty(tmp_path):
    assert discover_live_grounding_sessions(tmp_path / "does_not_exist") == []


def test_load_tracking_session_summary_empty_frames_csv(tmp_path):
    session_dir = _build_session(tmp_path / "s1", n_frames=0)
    summary = load_tracking_session_summary(session_dir)
    assert summary["frame_count"] == 0
    assert summary["duration_s"] is None
    assert summary["temporal_stats"]["mean_hz"] is None


# --- real tiny fixture: state/event/temporal stats -------------------------------


def test_load_tracking_session_summary_real_fixture(tmp_path):
    session_dir = _build_session(tmp_path / "s1", n_frames=10, states=["TRACKING", "LOST"], identity_switches=2)
    summary = load_tracking_session_summary(session_dir)
    assert summary["frame_count"] == 10
    assert summary["state_counts"]["TRACKING"] == 5
    assert summary["state_counts"]["LOST"] == 5
    assert summary["identity_switch_count"] == 2
    assert summary["event_counts"] == {"SESSION_START": 1}
    assert summary["temporal_stats"]["mean_hz"] is not None


def test_load_tracking_session_summary_only_logged_states_appear(tmp_path):
    """No fixed state list is assumed -- only states actually present."""
    session_dir = _build_session(tmp_path / "s1", n_frames=3, states=["TRACKING"])
    summary = load_tracking_session_summary(session_dir)
    assert set(summary["state_counts"].keys()) == {"TRACKING"}


def test_load_tracking_session_summary_judged_failures(tmp_path):
    session_dir = _build_session(tmp_path / "s1", n_frames=2, failures=[{"timestamp": 0.0, "outcome": "SUCCESS"}])
    summary = load_tracking_session_summary(session_dir)
    assert summary["judged_failure_count"] == 1
    assert summary["failure_outcome_counts"] == {"SUCCESS": 1}


def test_load_live_grounding_session_summary(tmp_path):
    session_dir = tmp_path / "lg1"
    session_dir.mkdir()
    _write_csv(session_dir / "session_log.csv", ["outcome"], [{"outcome": "SUCCESS"}, {"outcome": "FAILURE"}])
    summary = load_live_grounding_session_summary(session_dir)
    assert summary["command_count"] == 2
    assert summary["outcome_counts"] == {"SUCCESS": 1, "FAILURE": 1}


# --- plot generation from a tiny fixture ----------------------------------------


def test_plots_from_tiny_fixture(tmp_path):
    session_dir = _build_session(tmp_path / "s1", n_frames=5, states=["TRACKING", "LOST"])
    summaries = [load_tracking_session_summary(session_dir)]
    plot_session_frame_counts(summaries, tmp_path / "06.png")
    plot_session_durations(summaries, tmp_path / "07.png")
    plot_state_frequency(summaries, tmp_path / "08.png")
    plot_event_counts(summaries, tmp_path / "09.png")
    for name in ("06.png", "07.png", "08.png", "09.png"):
        assert (tmp_path / name).is_file()


def test_plot_state_frequency_no_states_writes_nothing(tmp_path):
    summaries = [{"state_counts": {}}]
    out = tmp_path / "08.png"
    plot_state_frequency(summaries, out)
    assert not out.exists()


# --- EDA must never mutate its inputs --------------------------------------------


def test_load_tracking_session_summary_does_not_modify_session_files(tmp_path):
    session_dir = _build_session(tmp_path / "s1", n_frames=5)
    before = {p.name: p.read_bytes() for p in session_dir.iterdir()}

    load_tracking_session_summary(session_dir)

    after = {p.name: p.read_bytes() for p in session_dir.iterdir()}
    assert before == after
