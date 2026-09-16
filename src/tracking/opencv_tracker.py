"""CSRT-based TargetTracker (OpenCV, via opencv-contrib-python).

CSRT is the spec's preferred starting point: it prioritizes accuracy and
robustness over raw FPS, appropriate for this proof-of-concept stage.
Tracker comparison (CSRT vs. KCF vs. a learned tracker) is explicitly out
of scope for Day 4.75 -- this is "one reliable lightweight tracker," not a
benchmarked choice, and swapping it later means writing one new class here,
not touching target_manager.py.

Requires `opencv-contrib-python` (plain `opencv-python` does not ship
CSRT/KCF).
"""
from __future__ import annotations

import cv2
import numpy as np

from tracking.base_tracker import BoxXYXY, TargetTracker


def _xyxy_to_xywh(box: BoxXYXY) -> tuple[int, int, int, int]:
    # cv2's tracker.init() requires integer pixel coordinates.
    x1, y1, x2, y2 = box
    return (int(round(x1)), int(round(y1)), int(round(x2 - x1)), int(round(y2 - y1)))


def _xywh_to_xyxy(box) -> BoxXYXY:
    x, y, w, h = box
    return (float(x), float(y), float(x + w), float(y + h))


class OpenCVCSRTTracker(TargetTracker):
    def __init__(self) -> None:
        self._tracker = None

    def initialize(self, frame: np.ndarray, bbox_xyxy: BoxXYXY) -> None:
        self._tracker = cv2.TrackerCSRT_create()
        self._tracker.init(frame, _xyxy_to_xywh(bbox_xyxy))

    def update(self, frame: np.ndarray) -> tuple[bool, BoxXYXY | None]:
        if self._tracker is None:
            return False, None
        ok, bbox = self._tracker.update(frame)
        if not ok:
            return False, None
        return True, _xywh_to_xyxy(bbox)

    def reset(self) -> None:
        self._tracker = None

    @property
    def active(self) -> bool:
        return self._tracker is not None
