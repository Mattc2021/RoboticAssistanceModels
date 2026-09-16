import sys
from pathlib import Path

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from summarize_tracking_session import summarize  # noqa: E402


def frame(
    frame_id, timestamp, *, target_state="TRACKING", bbox_source="tracking",
    target_visible="True", dino_called="False", dino_latency_ms="0.0",
    tracker_latency_ms="1.0", semantic_verification="False",
    reacquisition_attempt="False", reacquisition_success="False",
    identity_switch="False", bbox_jitter="", bbox_center_x="100.0", bbox_center_y="100.0",
):
    return {
        "frame_id": str(frame_id), "timestamp": str(timestamp), "target_state": target_state,
        "bbox_source": bbox_source, "target_visible": target_visible, "dino_called": dino_called,
        "dino_latency_ms": dino_latency_ms, "tracker_latency_ms": tracker_latency_ms,
        "semantic_verification": semantic_verification, "reacquisition_attempt": reacquisition_attempt,
        "reacquisition_success": reacquisition_success, "identity_switch": identity_switch,
        "bbox_jitter": bbox_jitter, "bbox_center_x": bbox_center_x, "bbox_center_y": bbox_center_y,
    }


def event(timestamp, event_type, detail=""):
    return {"timestamp": str(timestamp), "event_type": event_type, "detail": detail}


def test_empty_frames_returns_zero_count():
    assert summarize([], [], []) == {"number_frames": 0}


def test_acquisition_success_rate():
    frames = [
        frame(1, 0.0, target_state="ACQUIRING", bbox_source="grounding", target_visible="False", dino_called="True", dino_latency_ms="140.0"),
        frame(2, 0.1, target_state="TRACKING", bbox_source="grounding", target_visible="True", dino_called="True", dino_latency_ms="145.0"),
    ]
    metrics = summarize(frames, [], [])
    assert metrics["acquisition"]["attempt_count"] == 2
    assert metrics["acquisition"]["initial_acquisition_success_rate"] == pytest.approx(0.5)
    assert metrics["acquisition"]["initial_acquisition_latency_ms_mean"] == pytest.approx(142.5)
    assert metrics["acquisition"]["failed_detection_rate"] == pytest.approx(0.5)


def test_acquisition_excludes_verification_and_reacquisition_rows():
    frames = [
        frame(1, 0.0, target_state="TRACKING", bbox_source="grounding", target_visible="True", dino_called="True", semantic_verification="True"),
        frame(2, 0.1, target_state="TRACKING", bbox_source="reacquisition", target_visible="True", dino_called="True", reacquisition_attempt="True", reacquisition_success="True"),
    ]
    metrics = summarize(frames, [], [])
    assert metrics["acquisition"]["attempt_count"] == 0  # neither counts as a plain acquisition attempt


def test_target_retention_rate():
    frames = [
        frame(1, 0.0, target_state="TRACKING", target_visible="True"),
        frame(2, 0.1, target_state="TRACKING", target_visible="False"),
        frame(3, 0.2, target_state="VERIFYING", target_visible="True"),
    ]
    metrics = summarize(frames, [], [])
    assert metrics["tracking"]["target_retention_rate"] == pytest.approx(2 / 3)


def test_track_durations_and_identity_switch_rate():
    frames = [
        frame(1, 0.0, target_visible="True"),  # track 1: visible 0.0 -> 1.0 (duration 1.0s)
        frame(2, 1.0, target_visible="True"),
        frame(3, 2.0, target_visible="False"),  # gap
        frame(4, 3.0, target_visible="True", identity_switch="True"),  # track 2: visible 3.0 -> 4.0
        frame(5, 4.0, target_visible="True"),
    ]
    metrics = summarize(frames, [], [])
    assert metrics["tracking"]["num_tracks"] == 2
    assert metrics["tracking"]["mean_track_duration_s"] == pytest.approx(1.0)
    # 1 identity switch out of 4 visible frames
    assert metrics["tracking"]["identity_switch_rate_per_visible_frame"] == pytest.approx(0.25)


def test_lost_target_rate_from_events():
    events = [
        event(0.0, "STATE_CHANGE", "ACQUIRING -> TRACKING"),
        event(1.0, "STATE_CHANGE", "TRACKING -> LOST"),
        event(1.1, "STATE_CHANGE", "REACQUIRING -> TRACKING"),
    ]
    frames = [frame(1, 0.0)]
    metrics = summarize(frames, events, [])
    assert metrics["tracking"]["lost_target_rate_per_acquisition"] == pytest.approx(0.5)  # 1 lost / 2 "-> TRACKING"


def test_reacquisition_success_rate_and_timing():
    frames = [
        frame(1, 0.0, bbox_source="reacquisition", reacquisition_attempt="True", reacquisition_success="False", target_visible="False"),
        frame(2, 0.1, bbox_source="reacquisition", reacquisition_attempt="True", reacquisition_success="True", target_visible="True"),
    ]
    events = [
        event(0.0, "STATE_CHANGE", "TRACKING -> LOST"),
        event(0.1, "STATE_CHANGE", "REACQUIRING -> TRACKING"),
    ]
    metrics = summarize(frames, events, [])
    assert metrics["reacquisition"]["attempt_count"] == 2
    assert metrics["reacquisition"]["reacquisition_success_rate"] == pytest.approx(0.5)
    assert metrics["reacquisition"]["mean_reacquisition_time_s"] == pytest.approx(0.1)
    assert metrics["reacquisition"]["mean_dino_calls_per_reacquisition"] == pytest.approx(2.0)


def test_stability_jitter_and_variance():
    frames = [
        frame(1, 0.0, bbox_jitter="0.01", bbox_center_x="100.0", bbox_center_y="100.0"),
        frame(2, 0.1, bbox_jitter="0.02", bbox_center_x="110.0", bbox_center_y="90.0"),
        frame(3, 0.2, bbox_jitter="0.03", bbox_center_x="120.0", bbox_center_y="80.0"),
    ]
    metrics = summarize(frames, [], [])
    assert metrics["stability"]["mean_bbox_jitter"] == pytest.approx(0.02)
    assert metrics["stability"]["center_x_variance"] > 0
    assert metrics["stability"]["center_y_variance"] > 0


def test_compute_metrics():
    frames = [
        frame(1, 0.0, dino_called="True", dino_latency_ms="140.0", tracker_latency_ms="0.0"),
        frame(2, 1.0, dino_called="False", dino_latency_ms="0.0", tracker_latency_ms="2.0"),
    ]
    metrics = summarize(frames, [], [])
    assert metrics["compute"]["dino_calls_per_sec"] == pytest.approx(1.0)  # 1 call / 1s duration
    assert metrics["compute"]["effective_target_update_fps"] == pytest.approx(2.0)  # 2 frames / 1s


def test_judged_success_and_wrong_instance_rate():
    failures = [
        {"outcome": "SUCCESS", "failure_type": ""},
        {"outcome": "FAILURE", "failure_type": "WRONG_INSTANCE"},
        {"outcome": "FAILURE", "failure_type": "NO_DETECTION"},
    ]
    frames = [frame(1, 0.0)]
    metrics = summarize(frames, [], failures)
    assert metrics["acquisition"]["judged_success_rate"] == pytest.approx(1 / 3)
    assert metrics["acquisition"]["wrong_instance_rate_of_judged_failures"] == pytest.approx(1 / 2)
