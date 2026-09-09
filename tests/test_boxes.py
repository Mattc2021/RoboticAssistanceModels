import math

import pytest

from data.boxes import box_area, box_is_valid, xywh_to_xyxy, xyxy_to_xywh


def test_xywh_to_xyxy():
    assert xywh_to_xyxy((10, 20, 30, 40)) == (10, 20, 40, 60)


def test_xyxy_to_xywh():
    assert xyxy_to_xywh((10, 20, 40, 60)) == (10, 20, 30, 40)


def test_xywh_xyxy_roundtrip():
    box = (5.5, 6.5, 12.0, 8.0)
    assert xyxy_to_xywh(xywh_to_xyxy(box)) == box


def test_box_area():
    assert box_area((0, 0, 10, 4)) == 40
    assert box_area((10, 10, 10, 10)) == 0


def test_box_is_valid_true():
    assert box_is_valid((0, 0, 10, 10)) is True


@pytest.mark.parametrize(
    "box",
    [
        (10, 0, 10, 10),
        (0, 10, 10, 10),
        (10, 0, 5, 10),
        (0, 10, 10, 5),
        (-1, 0, 10, 10),
        (0, 0, math.nan, 10),
        (0, 0, 10),
    ],
)
def test_box_is_valid_false(box):
    assert box_is_valid(box) is False


def test_box_is_valid_respects_image_bounds():
    assert box_is_valid((0, 0, 20, 20), image_width=10, image_height=10) is False
    assert box_is_valid((0, 0, 10, 10), image_width=10, image_height=10) is True
