"""Bounding-box stability metrics: jitter and identity-switch detection."""
from __future__ import annotations

import math

from evaluation.grounding_metrics import iou_xyxy

BoxXYXY = tuple[float, float, float, float]


def box_center(box: BoxXYXY) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def normalized_center_jitter(
    prev_box: BoxXYXY | None,
    curr_box: BoxXYXY | None,
    *,
    image_width: float,
    image_height: float,
) -> float | None:
    """Frame-to-frame center displacement, normalized by image size.

    None if either box is missing (no prior frame, or target not visible
    that frame) -- jitter isn't meaningful across a gap in visibility.
    """
    if prev_box is None or curr_box is None:
        return None
    px, py = box_center(prev_box)
    cx, cy = box_center(curr_box)
    dx = (cx - px) / image_width if image_width else 0.0
    dy = (cy - py) / image_height if image_height else 0.0
    return math.sqrt(dx * dx + dy * dy)


def is_identity_switch(
    prev_box: BoxXYXY | None,
    curr_box: BoxXYXY | None,
    *,
    image_width: float,
    image_height: float,
    iou_threshold: float = 0.3,
    center_jitter_threshold: float = 0.25,
) -> bool:
    """Heuristic: a discontinuous jump (low IoU *and* a large normalized
    center displacement) between consecutive observations of the *same*
    target_id, with the prompt unchanged, most likely means tracking or
    reacquisition latched onto a different physical object rather than the
    same one moving quickly.
    """
    if prev_box is None or curr_box is None:
        return False
    jitter = normalized_center_jitter(prev_box, curr_box, image_width=image_width, image_height=image_height)
    overlap = iou_xyxy(prev_box, curr_box)
    return overlap < iou_threshold and (jitter or 0.0) > center_jitter_threshold
