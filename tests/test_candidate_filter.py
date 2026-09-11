from grounding.base import GroundingPrediction
from grounding.candidate_filter import filter_candidates, label_matches_noun, suppress_subregion_candidates


def pred(bbox, score=1.0, label="obj"):
    return GroundingPrediction(bbox_xyxy=bbox, score=score, label=label)


def test_goat_on_the_right_rejects_dog():
    candidates = [pred((0.0, 0.0, 10.0, 10.0), 0.9, "the goat"), pred((50.0, 50.0, 60.0, 60.0), 0.4, "a dog")]
    result = filter_candidates(candidates, target_noun="goat")
    assert [c.label for c in result.kept_candidates] == ["the goat"]
    assert [c.label for c in result.rejected_candidates] == ["a dog"]
    assert result.filter_applied is True
    assert result.filter_fallback is False


def test_woman_on_left_accepts_person_synonym():
    candidates = [pred((0.0, 0.0, 10.0, 10.0), 0.9, "a woman"), pred((50.0, 50.0, 60.0, 60.0), 0.4, "person")]
    result = filter_candidates(candidates, target_noun="woman")
    labels = {c.label for c in result.kept_candidates}
    assert labels == {"a woman", "person"}
    assert result.filter_applied is False  # nothing rejected


def test_unknown_noun_skips_filtering():
    candidates = [pred((0.0, 0.0, 10.0, 10.0), 0.9, "cat"), pred((50.0, 50.0, 60.0, 60.0), 0.4, "dog")]
    result = filter_candidates(candidates, target_noun=None)
    assert result.kept_candidates == candidates
    assert result.filter_applied is False
    assert result.filter_fallback is False


def test_all_candidates_rejected_falls_back_to_original_list():
    candidates = [pred((0.0, 0.0, 10.0, 10.0), 0.9, "car"), pred((50.0, 50.0, 60.0, 60.0), 0.4, "truck")]
    result = filter_candidates(candidates, target_noun="goat")
    assert result.kept_candidates == candidates
    assert result.filter_fallback is True
    assert result.filter_applied is False


def test_label_matches_noun_substring_either_direction():
    assert label_matches_noun("the goat", "goat") is True
    assert label_matches_noun("goat", "the goat") is True
    assert label_matches_noun("dog", "goat") is False


def test_subregion_suppression_removes_contained_small_box():
    large_person = pred((0.0, 0.0, 100.0, 200.0), 0.5, "guy")
    small_beard = pred((10.0, 0.0, 30.0, 20.0), 0.9, "guy")  # tiny, fully inside, same label
    kept, suppressed = suppress_subregion_candidates([large_person, small_beard])
    assert small_beard not in kept
    assert large_person in kept
    assert suppressed == [1]


def test_subregion_suppression_ignores_dissimilar_labels():
    large_person = pred((0.0, 0.0, 100.0, 200.0), 0.5, "guy")
    unrelated_small_box = pred((10.0, 0.0, 30.0, 20.0), 0.9, "car")
    kept, suppressed = suppress_subregion_candidates([large_person, unrelated_small_box])
    assert len(kept) == 2
    assert suppressed == []


def test_subregion_suppression_never_returns_empty():
    # Two boxes that are identical in area -- neither counts as "smaller",
    # so nothing should be suppressed and the original list must survive.
    a = pred((0.0, 0.0, 10.0, 10.0), 0.5, "guy")
    b = pred((0.0, 0.0, 10.0, 10.0), 0.5, "guy")
    kept, suppressed = suppress_subregion_candidates([a, b])
    assert len(kept) == 2
