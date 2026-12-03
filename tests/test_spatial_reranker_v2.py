import pytest

from evaluation.grounding_metrics import rank_predictions
from grounding.base import GroundingPrediction
from grounding.spatial_reranker_v2 import SpatialRerankerV2, compute_cluster_center, rerank_v2
from grounding.spatial_reranker import compute_geometry

IMAGE_W, IMAGE_H = 100.0, 100.0


def pred(bbox, score=1.0, label="obj"):
    return GroundingPrediction(bbox_xyxy=bbox, score=score, label=label)


def box_at_normalized_x(nx: float, label="obj", score=0.5):
    x = nx * IMAGE_W
    return pred((x - 1.0, 45.0, x + 1.0, 55.0), score, label)


# --- Cluster-relative center -------------------------------------------------


def test_cluster_center_is_mean_of_candidates_not_image_center():
    geoms = [
        compute_geometry(box_at_normalized_x(0.10).bbox_xyxy, image_width=IMAGE_W, image_height=IMAGE_H),
        compute_geometry(box_at_normalized_x(0.20).bbox_xyxy, image_width=IMAGE_W, image_height=IMAGE_H),
        compute_geometry(box_at_normalized_x(0.30).bbox_xyxy, image_width=IMAGE_W, image_height=IMAGE_H),
    ]
    cx, cy = compute_cluster_center(geoms)
    assert cx == pytest.approx(0.20)


def test_middle_object_selects_cluster_middle_not_image_center_low_cluster():
    candidates = [box_at_normalized_x(0.10, score=0.5), box_at_normalized_x(0.20, score=0.5), box_at_normalized_x(0.30, score=0.5)]
    reranked, result = rerank_v2(candidates, "middle object", image_width=IMAGE_W, image_height=IMAGE_H)
    assert reranked[0].bbox_xyxy == candidates[1].bbox_xyxy  # x=0.20


def test_middle_object_selects_cluster_middle_not_image_center_high_cluster():
    # Cluster sits at x=0.60-0.80, nowhere near the image center (0.5) --
    # this is exactly the "middle fruit" reranker v1 regression pattern.
    candidates = [box_at_normalized_x(0.60, score=0.5), box_at_normalized_x(0.70, score=0.5), box_at_normalized_x(0.80, score=0.5)]
    reranked, result = rerank_v2(candidates, "middle object", image_width=IMAGE_W, image_height=IMAGE_H)
    assert reranked[0].bbox_xyxy == candidates[1].bbox_xyxy  # x=0.70, not the one nearest 0.5


# --- Override margin ---------------------------------------------------------


def test_override_margin_blocks_small_advantage():
    # final_A = 0.4*0.50 + 0.6*0.40 = 0.44 ; final_B = 0.4*0.49 + 0.6*0.45 = 0.466
    # delta = 0.026, below the default 0.05 margin -> baseline (A) must stay.
    a = box_at_normalized_x(0.40, score=0.50, label="widget")
    b = box_at_normalized_x(0.45, score=0.49, label="widget")
    reranked, result = rerank_v2([a, b], "right widget", image_width=IMAGE_W, image_height=IMAGE_H)
    assert reranked[0].bbox_xyxy == a.bbox_xyxy
    assert result.reranking_applied is False
    assert result.margin_met is False


def test_override_margin_allows_large_advantage():
    # final_A = 0.44 (as above) ; final_B = 0.4*0.49 + 0.6*0.90 = 0.736
    # delta = 0.296, comfortably above the 0.05 margin -> B should win.
    a = box_at_normalized_x(0.40, score=0.50, label="widget")
    b = box_at_normalized_x(0.90, score=0.49, label="widget")
    reranked, result = rerank_v2([a, b], "right widget", image_width=IMAGE_W, image_height=IMAGE_H)
    assert reranked[0].bbox_xyxy == b.bbox_xyxy
    assert result.reranking_applied is True
    assert result.margin_met is True


# --- Ordinal disabled by default --------------------------------------------


def test_ordinal_reranking_disabled_by_default():
    ducks = [box_at_normalized_x(0.10, label="duck"), box_at_normalized_x(0.50, label="duck"), box_at_normalized_x(0.90, label="duck")]
    reranked, result = rerank_v2(ducks, "2nd duck from right", image_width=IMAGE_W, image_height=IMAGE_H)
    assert reranked == rank_predictions(ducks)
    assert result.reranking_applied is False
    assert result.reason == "ordinal reranking disabled"
    assert result.constraints.ordinal == 2  # still parsed for analysis


def test_ordinal_reranking_can_be_enabled():
    ducks = [box_at_normalized_x(0.10, label="duck"), box_at_normalized_x(0.50, label="duck"), box_at_normalized_x(0.90, label="duck")]
    reranked, result = rerank_v2(
        ducks, "2nd duck from right", image_width=IMAGE_W, image_height=IMAGE_H, ordinal_reranking_enabled=True
    )
    assert reranked[0].bbox_xyxy == ducks[1].bbox_xyxy  # x=0.50, 2nd from right


# --- Full pipeline integration: semantic filtering ---------------------------


def test_full_pipeline_rejects_off_category_candidate():
    goat = box_at_normalized_x(0.20, score=0.9, label="the goat")
    dog = box_at_normalized_x(0.90, score=0.4, label="a dog")  # far right, wrong category
    reranked, result = rerank_v2([goat, dog], "the goat on the right", image_width=IMAGE_W, image_height=IMAGE_H)
    assert reranked[0].bbox_xyxy == goat.bbox_xyxy
    assert result.filter_result.filter_applied is True
    assert result.target_noun == "goat"


def test_full_pipeline_falls_back_when_filtering_would_remove_everything():
    car = box_at_normalized_x(0.20, score=0.9, label="car")
    truck = box_at_normalized_x(0.90, score=0.4, label="truck")
    # target noun "goat" matches neither -- must fall back, not crash or empty out.
    reranked, result = rerank_v2([car, truck], "the goat on the right", image_width=IMAGE_W, image_height=IMAGE_H)
    assert len(reranked) == 2
    assert result.filter_result.filter_fallback is True


# --- SpatialRerankerV2 callable ---------------------------------------------


def test_spatial_reranker_v2_callable_respects_config():
    reranker = SpatialRerankerV2(ordinal_reranking_enabled=True)
    ducks = [box_at_normalized_x(0.10, label="duck"), box_at_normalized_x(0.50, label="duck"), box_at_normalized_x(0.90, label="duck")]
    reranked, result = reranker(ducks, "2nd duck from right", image_width=IMAGE_W, image_height=IMAGE_H)
    assert reranked[0].bbox_xyxy == ducks[1].bbox_xyxy
