import pytest

from grounding.expression_parser import ExpressionStatus, classify_expression, parse_expression


def test_leftmost():
    c = parse_expression("leftmost person")
    assert c.horizontal == "left"
    assert c.supported is True


def test_rightmost():
    c = parse_expression("rightmost person")
    assert c.horizontal == "right"
    assert c.supported is True


def test_bare_right():
    c = parse_expression("right woman")
    assert c.horizontal == "right"


def test_bare_top():
    c = parse_expression("top cat")
    assert c.vertical == "top"
    assert c.horizontal is None


def test_combined_bottom_right():
    c = parse_expression("bottom right woman")
    assert c.horizontal == "right"
    assert c.vertical == "bottom"
    assert c.ordinal is None
    assert c.center is False


def test_top_left():
    c = parse_expression("top left corner cat")
    assert c.horizontal == "left"
    assert c.vertical == "top"


def test_middle_sets_center():
    c = parse_expression("middle cat")
    assert c.center is True
    assert c.horizontal is None
    assert c.vertical is None
    assert c.supported is True


def test_center_and_central_synonyms():
    assert parse_expression("center dog").center is True
    assert parse_expression("the central figure").center is True


def test_ordinal_2nd_from_right():
    c = parse_expression("2nd duck from right")
    assert c.ordinal == 2
    assert c.ordinal_direction == "right"
    assert c.horizontal is None  # "right" here belongs to the ordinal anchor, not a bare direction


def test_ordinal_second_duck_from_the_right():
    c = parse_expression("second duck from the right")
    assert c.ordinal == 2
    assert c.ordinal_direction == "right"


def test_ordinal_third_person_from_left():
    c = parse_expression("third person from left")
    assert c.ordinal == 3
    assert c.ordinal_direction == "left"
    assert c.horizontal is None


def test_bare_ordinal_word_without_direction_is_not_resolved():
    c = parse_expression("the second woman")
    assert c.ordinal is None


def test_unsupported_expression():
    c = parse_expression("woman wearing a red shirt")
    assert c.supported is False
    assert c.horizontal is None
    assert c.vertical is None
    assert c.ordinal is None
    assert c.center is False


@pytest.mark.parametrize("text", ["yep", "right", "yes", "here"])
def test_ambiguous_expressions(text):
    c = parse_expression(text)
    assert classify_expression(text, c) == ExpressionStatus.AMBIGUOUS


def test_standard_expression_status():
    c = parse_expression("woman wearing a red shirt")
    assert classify_expression("woman wearing a red shirt", c) == ExpressionStatus.STANDARD


def test_spatial_expression_status():
    c = parse_expression("left dog")
    assert classify_expression("left dog", c) == ExpressionStatus.SPATIAL


def test_ordinal_expression_status():
    c = parse_expression("2nd duck from right")
    assert classify_expression("2nd duck from right", c) == ExpressionStatus.ORDINAL


def test_unsupported_hint_status():
    c = parse_expression("the closest chair")
    assert c.supported is False
    assert classify_expression("the closest chair", c) == ExpressionStatus.UNSUPPORTED
