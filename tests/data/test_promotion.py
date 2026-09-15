import csv
from pathlib import Path

from data.promotion import promote_grounding_session, promote_tracking_session

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "live_tracking"
NOMINAL_SESSION = FIXTURES_DIR / "nominal"


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# --- Valid session -----------------------------------------------------------


def test_valid_session_promotes_successfully(tmp_path):
    result = promote_tracking_session(NOMINAL_SESSION, tmp_path / "out")
    assert result.ok
    assert result.sequences_found == 2
    assert result.frames_found == 13
    assert (tmp_path / "out" / "sequences.csv").is_file()
    assert (tmp_path / "out" / "frames.csv").is_file()


def test_dry_run_writes_no_files(tmp_path):
    out_dir = tmp_path / "out"
    result = promote_tracking_session(NOMINAL_SESSION, out_dir, dry_run=True)
    assert result.ok
    assert result.sequences_found == 2
    assert not out_dir.exists()


# --- Missing required file ---------------------------------------------------


def test_missing_frames_csv_fails_promotion(tmp_path):
    empty_session = tmp_path / "empty_session"
    empty_session.mkdir()
    result = promote_tracking_session(empty_session, tmp_path / "out")
    assert not result.ok
    assert any("missing required file" in e for e in result.errors)


def test_missing_session_log_fails_grounding_promotion(tmp_path):
    empty_session = tmp_path / "empty_session"
    empty_session.mkdir()
    result = promote_grounding_session(empty_session, tmp_path / "out")
    assert not result.ok


# --- Malformed bbox -----------------------------------------------------------

FRAME_FIELDS = [
    "frame_id", "timestamp", "session_id", "target_id", "prompt", "target_state", "bbox_source",
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "bbox_center_x", "bbox_center_y", "bbox_width", "bbox_height",
    "target_visible", "tracker_success", "detector_confidence", "reranker_score",
    "dino_called", "dino_latency_ms", "tracker_latency_ms",
    "semantic_verification", "reacquisition_attempt", "reacquisition_success",
    "identity_switch", "bbox_jitter",
]


def _frame_row(**overrides) -> dict:
    row = {k: "" for k in FRAME_FIELDS}
    row.update(
        {
            "frame_id": "1", "timestamp": "1000.0", "session_id": "s", "target_id": "1", "prompt": "widget",
            "target_state": "TRACKING", "bbox_source": "grounding",
            "target_visible": "True", "tracker_success": "True", "dino_called": "True",
            "dino_latency_ms": "0", "tracker_latency_ms": "0",
            "semantic_verification": "False", "reacquisition_attempt": "False",
            "reacquisition_success": "False", "identity_switch": "False",
        }
    )
    row.update(overrides)
    return row


def test_malformed_bbox_is_rejected_not_repaired(tmp_path):
    session = tmp_path / "session"
    # x2 < x1: malformed. Must be reported and excluded, never coordinate-swapped.
    _write_csv(
        session / "frames.csv", FRAME_FIELDS,
        [_frame_row(bbox_x1="100", bbox_y1="100", bbox_x2="50", bbox_y2="200")],
    )
    result = promote_tracking_session(session, tmp_path / "out")
    assert result.ok
    assert result.invalid_frames == 1
    assert result.valid_frames == 0
    assert any("malformed" in w.lower() for w in result.warnings)

    frames = list(csv.DictReader((tmp_path / "out" / "frames.csv").open(encoding="utf-8")))
    assert frames[0]["bbox_x1"] == ""  # excluded, not silently swapped to (50,100,100,200)


def test_malformed_grounding_bbox_is_rejected(tmp_path):
    session = tmp_path / "session"
    _write_csv(
        session / "session_log.csv",
        ["timestamp", "prompt", "num_candidates", "selected_bbox", "outcome", "failure_type", "num_competing_objects"],
        [{"timestamp": "t", "prompt": "widget", "num_candidates": "1", "selected_bbox": "[100, 100, 50, 200]",
          "outcome": "SUCCESS", "failure_type": "", "num_competing_objects": ""}],
    )
    result = promote_grounding_session(session, tmp_path / "out")
    assert result.ok
    assert result.invalid_frames == 1


# --- Repeated promotion -> no duplicates -------------------------------------


def test_repeated_promotion_creates_no_duplicates(tmp_path):
    out_dir = tmp_path / "out"
    first = promote_tracking_session(NOMINAL_SESSION, out_dir)
    second = promote_tracking_session(NOMINAL_SESSION, out_dir)

    assert first.new_records == 2
    assert first.existing_records == 0
    assert second.new_records == 0
    assert second.existing_records == 2

    sequences = list(csv.DictReader((out_dir / "sequences.csv").open(encoding="utf-8")))
    frames = list(csv.DictReader((out_dir / "frames.csv").open(encoding="utf-8")))
    assert len(sequences) == 2
    assert len(frames) == 13


def test_promoting_two_different_sessions_accumulates(tmp_path):
    out_dir = tmp_path / "out"
    promote_tracking_session(NOMINAL_SESSION, out_dir)

    other_session = tmp_path / "other_session"
    _write_csv(
        other_session / "frames.csv", FRAME_FIELDS,
        [_frame_row(frame_id="1", session_id="other", target_id="9", prompt="a cup")],
    )
    result = promote_tracking_session(other_session, out_dir)

    assert result.new_records == 1
    sequences = list(csv.DictReader((out_dir / "sequences.csv").open(encoding="utf-8")))
    assert len(sequences) == 3  # 2 from nominal + 1 new


# --- Grounding session promotion ---------------------------------------------


def test_grounding_session_promotes_judged_commands(tmp_path):
    session = tmp_path / "session"
    _write_csv(
        session / "session_log.csv",
        ["timestamp", "prompt", "num_candidates", "selected_bbox", "outcome", "failure_type", "num_competing_objects"],
        [
            {"timestamp": "t1", "prompt": "red backpack", "num_candidates": "1", "selected_bbox": "[10, 10, 50, 50]",
             "outcome": "SUCCESS", "failure_type": "", "num_competing_objects": "1"},
            {"timestamp": "t2", "prompt": "blue scissors", "num_candidates": "0", "selected_bbox": "",
             "outcome": "FAILURE", "failure_type": "NO_DETECTION", "num_competing_objects": "2"},
        ],
    )
    result = promote_grounding_session(session, tmp_path / "out")
    assert result.ok
    assert result.samples_found == 2
    assert result.new_records == 2

    samples = list(csv.DictReader((tmp_path / "out" / "samples.csv").open(encoding="utf-8")))
    assert samples[0]["target_category"] == "backpack"
    assert samples[1]["failure_type"] == "NO_DETECTION"
