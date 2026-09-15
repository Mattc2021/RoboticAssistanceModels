from pathlib import Path

from data.promotion import promote_tracking_session
from data.validation import (
    validate_bbox,
    validate_media_reference,
    validate_sequence_summary,
    validate_tracking_dataset,
    validate_tracking_sequence_continuity,
    validate_unique_ids,
)

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "live_tracking"
NOMINAL_SESSION = FIXTURES_DIR / "nominal"


# --- bbox validation ----------------------------------------------------------


def test_validate_bbox_none_is_valid():
    assert validate_bbox(None) is None


def test_validate_bbox_well_formed_is_valid():
    assert validate_bbox((10.0, 10.0, 50.0, 50.0)) is None


def test_validate_bbox_x2_lte_x1_is_invalid():
    issue = validate_bbox((50.0, 10.0, 10.0, 50.0))
    assert issue is not None
    assert issue.code == "INVALID_BBOX"


def test_validate_bbox_negative_coordinate_is_invalid():
    issue = validate_bbox((-5.0, 10.0, 50.0, 50.0))
    assert issue is not None


def test_validate_bbox_exceeding_image_bounds_is_invalid():
    issue = validate_bbox((0.0, 0.0, 200.0, 200.0), image_width=100, image_height=100)
    assert issue is not None


def test_validate_bbox_wrong_length_is_invalid():
    issue = validate_bbox((1.0, 2.0, 3.0))
    assert issue is not None


# --- media references -----------------------------------------------------


def test_validate_media_reference_none_is_valid():
    assert validate_media_reference(None) is None


def test_validate_media_reference_missing_file_is_invalid(tmp_path):
    issue = validate_media_reference("does_not_exist.jpg", base_dir=tmp_path)
    assert issue is not None
    assert issue.code == "MISSING_MEDIA"


def test_validate_media_reference_existing_file_is_valid(tmp_path):
    (tmp_path / "img.jpg").write_bytes(b"fake")
    assert validate_media_reference("img.jpg", base_dir=tmp_path) is None


def test_validate_media_reference_handles_frame_index_suffix(tmp_path):
    (tmp_path / "video.mp4").write_bytes(b"fake")
    assert validate_media_reference("video.mp4#frame_index=42", base_dir=tmp_path) is None


# --- unique IDs -----------------------------------------------------------


def test_unique_ids_no_issues_when_all_distinct():
    records = [{"id": "a", "x": 1}, {"id": "b", "x": 2}]
    assert validate_unique_ids(records, "id") == []


def test_duplicate_id_identical_content_is_warning():
    records = [{"id": "a", "x": 1}, {"id": "a", "x": 1}]
    issues = validate_unique_ids(records, "id")
    assert len(issues) == 1
    assert issues[0].severity == "WARNING"


def test_duplicate_id_different_content_is_error():
    records = [{"id": "a", "x": 1}, {"id": "a", "x": 2}]
    issues = validate_unique_ids(records, "id")
    assert len(issues) == 1
    assert issues[0].severity == "ERROR"


# --- tracking continuity ---------------------------------------------------


def _frame(frame_id, timestamp, target_id="1", prompt="widget", visible="True"):
    return {"frame_id": str(frame_id), "timestamp": str(timestamp), "target_id": target_id, "prompt": prompt, "target_visible": visible}


def test_temporary_loss_is_allowed():
    frames = [_frame(1, 0.0), _frame(2, 1.0, visible="False"), _frame(3, 2.0)]
    assert validate_tracking_sequence_continuity(frames) == []


def test_target_id_change_within_sequence_is_an_error():
    frames = [_frame(1, 0.0, target_id="1"), _frame(2, 1.0, target_id="2")]
    issues = validate_tracking_sequence_continuity(frames)
    assert any(i.code == "TARGET_ID_CHANGED" for i in issues)


def test_prompt_change_within_sequence_is_an_error():
    frames = [_frame(1, 0.0, prompt="widget"), _frame(2, 1.0, prompt="gadget")]
    issues = validate_tracking_sequence_continuity(frames)
    assert any(i.code == "PROMPT_CHANGED" for i in issues)


def test_nonmonotonic_timestamps_is_an_error():
    frames = [_frame(1, 5.0), _frame(2, 1.0)]
    issues = validate_tracking_sequence_continuity(frames)
    assert any(i.code == "NONMONOTONIC_TIMESTAMPS" for i in issues)


def test_out_of_order_frame_ids_is_an_error():
    frames = [_frame(2, 0.0), _frame(1, 1.0)]
    issues = validate_tracking_sequence_continuity(frames)
    assert any(i.code == "FRAME_ORDER" for i in issues)


def test_sequence_summary_frame_count_mismatch():
    sequence = {"start_frame": "1", "end_frame": "3", "frame_count": "5"}
    frames = [_frame(1, 0.0), _frame(2, 1.0), _frame(3, 2.0)]
    issues = validate_sequence_summary(sequence, frames)
    assert any(i.code == "FRAME_COUNT_MISMATCH" for i in issues)


def test_sequence_summary_invalid_range():
    sequence = {"start_frame": "5", "end_frame": "1", "frame_count": "0"}
    issues = validate_sequence_summary(sequence, [])
    assert any(i.code == "INVALID_SEQUENCE_RANGE" for i in issues)


# --- end-to-end dataset validation -----------------------------------------


def test_promoted_nominal_fixture_validates_clean(tmp_path):
    promote_tracking_session(NOMINAL_SESSION, tmp_path / "out")
    report = validate_tracking_dataset(tmp_path / "out")
    assert report["valid"] is True
    assert report["errors"] == 0
    assert report["sequences"] == 2
    assert report["frames"] == 13
