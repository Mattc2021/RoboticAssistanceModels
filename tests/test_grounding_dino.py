from grounding.grounding_dino import _format_predictions, _normalize_prompt


def test_normalize_prompt_lowercases_and_adds_period():
    assert _normalize_prompt("The Red Car") == "the red car."


def test_normalize_prompt_keeps_existing_period():
    assert _normalize_prompt("a person.") == "a person."


def test_normalize_prompt_strips_whitespace():
    assert _normalize_prompt("  a dog  ") == "a dog."


def test_format_predictions_converts_and_sorts_by_score():
    boxes = [[10.0, 10.0, 20.0, 20.0], [0.0, 0.0, 5.0, 5.0]]
    scores = [0.3, 0.9]
    labels = ["a dog", "a cat"]

    predictions = _format_predictions(boxes, scores, labels)

    assert [p.label for p in predictions] == ["a cat", "a dog"]
    assert predictions[0].score == 0.9
    assert predictions[0].bbox_xyxy == (0.0, 0.0, 5.0, 5.0)


def test_format_predictions_empty():
    assert _format_predictions([], [], []) == []
