import numpy as np

from tracking.opencv_tracker import OpenCVCSRTTracker


def _frame_with_square(top_left: tuple[int, int], size: int = 100) -> np.ndarray:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    x, y = top_left
    frame[y : y + size, x : x + size] = 255
    return frame


def test_not_active_before_initialize():
    tracker = OpenCVCSRTTracker()
    assert tracker.active is False


def test_active_after_initialize():
    tracker = OpenCVCSRTTracker()
    frame = _frame_with_square((100, 100))
    tracker.initialize(frame, (100.0, 100.0, 200.0, 200.0))
    assert tracker.active is True


def test_update_follows_a_moving_object():
    tracker = OpenCVCSRTTracker()
    frame1 = _frame_with_square((100, 100))
    tracker.initialize(frame1, (100.0, 100.0, 200.0, 200.0))

    frame2 = _frame_with_square((120, 110))
    ok, bbox = tracker.update(frame2)

    assert ok is True
    assert bbox is not None
    x1, y1, x2, y2 = bbox
    # Should have moved roughly toward the new square position, not stayed put.
    assert 105 < x1 < 140
    assert 95 < y1 < 130


def test_reset_deactivates():
    tracker = OpenCVCSRTTracker()
    frame = _frame_with_square((100, 100))
    tracker.initialize(frame, (100.0, 100.0, 200.0, 200.0))
    tracker.reset()
    assert tracker.active is False


def test_update_before_initialize_fails_gracefully():
    tracker = OpenCVCSRTTracker()
    frame = _frame_with_square((100, 100))
    ok, bbox = tracker.update(frame)
    assert ok is False
    assert bbox is None
