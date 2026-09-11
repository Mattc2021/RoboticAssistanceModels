import pytest

from grounding.expression_parser import (
    ConstraintParseConfidence,
    ExpressionStatus,
    classify_expression,
    classify_parse_confidence,
    extract_clothing_terms,
    extract_color_terms,
    extract_target_noun,
    parse_expression,
    parse_expression_v2,
)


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


# --- Day 3.75: parse_expression_v2 expanded vocabulary ---------------------


def test_v2_upper_rt_parses_both_axes():
    c = parse_expression_v2("upper rt cake")
    assert c.vertical == "top"
    assert c.horizontal == "right"


def test_v2_topmost():
    c = parse_expression_v2("topmost orange")
    assert c.vertical == "top"


def test_v2_lt_abbreviation():
    c = parse_expression_v2("lt person")
    assert c.horizontal == "left"


def test_v2_bottommost():
    c = parse_expression_v2("bottommost chair")
    assert c.vertical == "bottom"


def test_v2_rhs_lhs_and_centre():
    assert parse_expression_v2("the rhs table").horizontal == "right"
    assert parse_expression_v2("the lhs table").horizontal == "left"
    assert parse_expression_v2("the centre light").center is True


def test_v1_parser_unaffected_by_v2_vocabulary():
    """rt/lt/lhs/rhs/topmost/lowermost/centre must NOT be recognized by the
    frozen Day 3/3.5 parser -- only parse_expression_v2 knows them."""
    c = parse_expression("tan cake at upper rt")
    assert c.horizontal is None  # "rt" unrecognized by v1
    assert c.vertical == "top"  # "upper" is v1 vocabulary


# --- Day 3.75: target noun / attribute extraction ---------------------------


def test_extract_target_noun_post_modifier_phrasing():
    assert extract_target_noun("the goat on the right") == "goat"
    assert extract_target_noun("guy on left with beard and guitar") == "guy"


def test_extract_target_noun_pre_modifier_phrasing():
    assert extract_target_noun("middle fruit") == "fruit"
    assert extract_target_noun("right toilet") == "toilet"


def test_extract_target_noun_ambiguous_color_word_used_as_noun():
    # "orange" is a color AND a fruit; stripping colors must not zero out
    # the noun when nothing else remains.
    assert extract_target_noun("topmost orange") == "orange"


def test_extract_target_noun_strips_real_color_modifier():
    assert extract_target_noun("woman in white second from right") == "woman"


def test_extract_target_noun_none_when_nothing_remains():
    assert extract_target_noun("right") is None


def test_extract_color_and_clothing_terms():
    assert extract_color_terms("woman in white shirt") == ["white"]
    assert extract_clothing_terms("woman in white shirt") == ["shirt"]


# --- Day 3.75: parse confidence ---------------------------------------------


def test_parse_confidence_full_when_fully_resolved():
    c = parse_expression_v2("upper rt cake")
    assert classify_parse_confidence("upper rt cake", c) == ConstraintParseConfidence.FULL


def test_parse_confidence_none_when_no_spatial_language():
    c = parse_expression_v2("a red car")
    assert classify_parse_confidence("a red car", c) == ConstraintParseConfidence.NONE


def test_parse_confidence_partial_for_unhandled_corner_hint():
    c = parse_expression_v2("object in the ul corner")
    assert classify_parse_confidence("object in the ul corner", c) == ConstraintParseConfidence.PARTIAL
