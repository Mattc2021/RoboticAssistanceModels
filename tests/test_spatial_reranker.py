import pytest

from grounding.base import GroundingPrediction
from grounding.spatial_reranker import SpatialReranker, compute_geometry, rerank, spatial_score
from grounding.expression_parser import parse_expression

IMAGE_W, IMAGE_H = 200.0, 100.0


def pred(bbox, score, label="obj"):
    return GroundingPrediction(bbox_xyxy=bbox, score=score, label=label)


def test_compute_geometry_normalizes_by_image_size():
    geom = compute_geometry((0.0, 0.0, 20.0, 10.0), image_width=200.0, image_height=100.0)
    assert geom.center_x == 10.0
    assert geom.center_y == 5.0
    assert geom.normalized_center_x == pytest.approx(0.05)
    assert geom.normalized_center_y == pytest.approx(0.05)
    assert geom.width == 20.0
    assert geom.height == 10.0
    assert geom.area == 200.0


def test_spatial_score_prefers_smaller_x_for_left():
    constraints = parse_expression("left dog")
    left_geom = compute_geometry((0.0, 0.0, 10.0, 10.0), image_width=100.0, image_height=100.0)
    right_geom = compute_geometry((80.0, 0.0, 90.0, 10.0), image_width=100.0, image_height=100.0)
    assert spatial_score(left_geom, constraints) > spatial_score(right_geom, constraints)


def test_spatial_score_prefers_larger_x_for_right():
    constraints = parse_expression("right dog")
    left_geom = compute_geometry((0.0, 0.0, 10.0, 10.0), image_width=100.0, image_height=100.0)
    right_geom = compute_geometry((80.0, 0.0, 90.0, 10.0), image_width=100.0, image_height=100.0)
    assert spatial_score(right_geom, constraints) > spatial_score(left_geom, constraints)


def test_spatial_score_none_when_no_constraint():
    constraints = parse_expression("a dog")
    geom = compute_geometry((0.0, 0.0, 10.0, 10.0), image_width=100.0, image_height=100.0)
    assert spatial_score(geom, constraints) is None


def test_combined_horizontal_and_vertical_scoring():
    # bottom-right target should score highest for "bottom right woman"
    bottom_right = compute_geometry((80.0, 80.0, 90.0, 90.0), image_width=100.0, image_height=100.0)
    top_left = compute_geometry((0.0, 0.0, 10.0, 10.0), image_width=100.0, image_height=100.0)
    constraints = parse_expression("bottom right woman")
    assert spatial_score(bottom_right, constraints) > spatial_score(top_left, constraints)


def test_rerank_no_candidates():
    reranked, result = rerank([], "left dog", image_width=IMAGE_W, image_height=IMAGE_H)
    assert reranked == []
    assert result.reranking_applied is False
    assert result.reason == "no candidates"


def test_rerank_single_candidate_is_a_no_op():
    predictions = [pred((0.0, 0.0, 10.0, 10.0), 0.9)]
    reranked, result = rerank(predictions, "left dog", image_width=IMAGE_W, image_height=IMAGE_H)
    assert reranked == predictions
    assert result.reranking_applied is False
    assert result.reason == "single candidate"


def test_rerank_disabled_preserves_detector_ranking():
    predictions = [pred((0.0, 0.0, 10.0, 10.0), 0.5), pred((80.0, 0.0, 90.0, 10.0), 0.9)]
    reranked, result = rerank(predictions, "left dog", image_width=IMAGE_W, image_height=IMAGE_H, enabled=False)
    assert [p.score for p in reranked] == [0.9, 0.5]
    assert result.reranking_applied is False
    assert result.reason == "reranker disabled"


def test_unsupported_expression_falls_back_to_detector_ranking():
    """Regression protection: no supported constraint -> reranked == baseline."""
    predictions = [pred((80.0, 0.0, 90.0, 10.0), 0.9), pred((0.0, 0.0, 10.0, 10.0), 0.5)]
    reranked, result = rerank(
        predictions, "woman wearing a red shirt", image_width=IMAGE_W, image_height=IMAGE_H
    )
    assert reranked == predictions  # already sorted by confidence, unchanged
    assert result.reranking_applied is False
    assert result.reason == "unsupported expression"


def test_spatial_rerank_promotes_correct_side_over_higher_confidence():
    # Two candidates; the right-hand one is correct for "right woman" but
    # has lower detector confidence -- the baseline's motorcycle failure case.
    left_high_conf = pred((0.0, 0.0, 10.0, 10.0), 0.9)
    right_low_conf = pred((180.0, 0.0, 190.0, 10.0), 0.41)
    reranked, result = rerank(
        [left_high_conf, right_low_conf], "right woman", image_width=IMAGE_W, image_height=IMAGE_H
    )
    assert reranked[0] == right_low_conf
    assert result.reranking_applied is True
    assert result.original_rank == 1


def test_ordinal_second_duck_from_right():
    # Three candidates left-to-right at x=10,50,90; "2nd from right" -> x=50
    ducks = [pred((5.0, 0.0, 15.0, 10.0), 0.5, "duck"), pred((45.0, 0.0, 55.0, 10.0), 0.4, "duck"), pred((85.0, 0.0, 95.0, 10.0), 0.6, "duck")]
    reranked, result = rerank(ducks, "2nd duck from right", image_width=IMAGE_W, image_height=IMAGE_H)
    assert reranked[0].bbox_xyxy == (45.0, 0.0, 55.0, 10.0)
    assert result.reranking_applied is True


def test_ordinal_third_person_from_left():
    people = [pred((5.0, 0.0, 15.0, 10.0), 0.5), pred((45.0, 0.0, 55.0, 10.0), 0.4), pred((85.0, 0.0, 95.0, 10.0), 0.6)]
    reranked, result = rerank(people, "third person from left", image_width=IMAGE_W, image_height=IMAGE_H)
    assert reranked[0].bbox_xyxy == (85.0, 0.0, 95.0, 10.0)


def test_ordinal_insufficient_candidates_falls_back_and_does_not_crash():
    ducks = [pred((5.0, 0.0, 15.0, 10.0), 0.5), pred((45.0, 0.0, 55.0, 10.0), 0.4)]
    reranked, result = rerank(ducks, "5th duck from right", image_width=IMAGE_W, image_height=IMAGE_H)
    assert reranked == ducks  # falls back to original detector ranking
    assert result.reranking_applied is False
    assert "ordinal_unresolvable" in result.reason


def test_confidence_still_matters_via_weights():
    # With spatial_weight=0, ranking must be pure confidence regardless of position.
    left_high = pred((0.0, 0.0, 10.0, 10.0), 0.9)
    right_low = pred((80.0, 0.0, 90.0, 10.0), 0.1)
    reranked, _ = rerank(
        [left_high, right_low],
        "right woman",
        image_width=IMAGE_W,
        image_height=IMAGE_H,
        confidence_weight=1.0,
        spatial_weight=0.0,
    )
    assert reranked[0] == left_high


def test_spatial_reranker_callable_matches_rerank_function():
    reranker = SpatialReranker()
    predictions = [pred((0.0, 0.0, 10.0, 10.0), 0.9), pred((180.0, 0.0, 190.0, 10.0), 0.41)]
    reranked, result = reranker(predictions, "right woman", image_width=IMAGE_W, image_height=IMAGE_H)
    assert reranked[0].bbox_xyxy == (180.0, 0.0, 190.0, 10.0)
    assert result.constraints.horizontal == "right"
