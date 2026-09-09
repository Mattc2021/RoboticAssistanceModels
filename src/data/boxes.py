"""Bounding-box conversion and validation utilities."""
from __future__ import annotations

import math

BoxXYXY = tuple[float, float, float, float]
BoxXYWH = tuple[float, float, float, float]


def xywh_to_xyxy(box: BoxXYWH) -> BoxXYXY:
    """Convert (x, y, w, h) to (x1, y1, x2, y2)."""
    x, y, w, h = box
    return (x, y, x + w, y + h)


def xyxy_to_xywh(box: BoxXYXY) -> BoxXYWH:
    """Convert (x1, y1, x2, y2) to (x, y, w, h)."""
    x1, y1, x2, y2 = box
    return (x1, y1, x2 - x1, y2 - y1)


def box_area(box_xyxy: BoxXYXY) -> float:
    """Area of an (x1, y1, x2, y2) box. Degenerate boxes have zero area."""
    x1, y1, x2, y2 = box_xyxy
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    return width * height


def box_is_valid(
    box_xyxy,
    *,
    image_width: float | None = None,
    image_height: float | None = None,
) -> bool:
    """Check that an (x1, y1, x2, y2) box is well-formed.

    A box is valid when it has exactly 4 finite values, non-negative
    coordinates, positive width/height, and (if image bounds are given)
    fits within the image.
    """
    if len(box_xyxy) != 4:
        return False

    x1, y1, x2, y2 = box_xyxy
    values = (x1, y1, x2, y2)
    if any(not isinstance(v, (int, float)) or math.isnan(v) or math.isinf(v) for v in values):
        return False
    if x1 < 0 or y1 < 0:
        return False
    if x2 <= x1 or y2 <= y1:
        return False
    if image_width is not None and x2 > image_width:
        return False
    if image_height is not None and y2 > image_height:
        return False
    return True
