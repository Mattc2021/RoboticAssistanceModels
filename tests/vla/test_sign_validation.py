import pytest

from vla.sign_validation import (
    SignValidationRecord,
    append_record,
    expected_interpretation,
    load_records,
    make_record,
    summarize_sign_validation,
)


def test_record_rejects_unknown_interpretation():
    with pytest.raises(ValueError, match="operator_interpretation"):
        SignValidationRecord(
            commanded_linear_x=0.1, commanded_angular_z=0.0,
            left_wheel_velocity=1.0, right_wheel_velocity=1.0,
            operator_interpretation="sideways",
        )


def test_record_rejects_both_axes_nonzero():
    with pytest.raises(ValueError, match="ONE axis"):
        SignValidationRecord(
            commanded_linear_x=0.1, commanded_angular_z=0.1,
            left_wheel_velocity=1.0, right_wheel_velocity=1.0,
            operator_interpretation="forward",
        )


def test_expected_interpretation_matches_frozen_convention():
    # Mirrors tests/vla/test_conventions.py's frozen sign convention exactly.
    forward = make_record(0.1, 0.0, 1.0, 1.0, "forward")
    backward = make_record(-0.1, 0.0, -1.0, -1.0, "backward")
    left = make_record(0.0, 0.3, -1.0, 1.0, "left")
    right = make_record(0.0, -0.3, 1.0, -1.0, "right")
    no_motion = make_record(0.0, 0.0, 0.0, 0.0, "no_motion")

    assert expected_interpretation(forward) == "forward"
    assert expected_interpretation(backward) == "backward"
    assert expected_interpretation(left) == "left"
    assert expected_interpretation(right) == "right"
    assert expected_interpretation(no_motion) == "no_motion"


def test_append_and_load_records_roundtrip(tmp_path):
    path = tmp_path / "log.csv"
    r1 = make_record(0.1, 0.0, 1.0, 1.0, "forward", timestamp=100.0)
    r2 = make_record(0.0, 0.3, -1.0, 1.0, "left", timestamp=101.0)
    append_record(path, r1)
    append_record(path, r2)  # second call must APPEND, not overwrite

    loaded = load_records(path)
    assert len(loaded) == 2
    assert loaded[0].operator_interpretation == "forward"
    assert loaded[1].operator_interpretation == "left"
    assert loaded[0].timestamp == 100.0


def test_summarize_sign_validation_detects_mismatch():
    correct = make_record(0.1, 0.0, 1.0, 1.0, "forward")
    wrong = make_record(-0.1, 0.0, -1.0, -1.0, "forward")  # operator said forward but it was commanded backward
    summary = summarize_sign_validation([correct, wrong])
    assert summary["num_records"] == 2
    assert summary["num_mismatches"] == 1
    assert summary["all_match"] is False


def test_summarize_sign_validation_all_match():
    records = [
        make_record(0.1, 0.0, 1.0, 1.0, "forward"),
        make_record(-0.1, 0.0, -1.0, -1.0, "backward"),
        make_record(0.0, 0.3, -1.0, 1.0, "left"),
        make_record(0.0, -0.3, 1.0, -1.0, "right"),
    ]
    summary = summarize_sign_validation(records)
    assert summary["all_match"] is True
    assert summary["num_mismatches"] == 0


def test_summarize_sign_validation_empty_is_not_all_match():
    summary = summarize_sign_validation([])
    assert summary["all_match"] is False
    assert summary["num_records"] == 0
