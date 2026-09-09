from pathlib import Path

import pytest

from data.schemas import GroundingSample


def make_sample(**overrides):
    defaults = dict(
        image_path=Path("COCO_train2014_000000000001.jpg"),
        image_id=1,
        expression="a red apple",
        bbox_xyxy=(10.0, 10.0, 50.0, 60.0),
        split="train",
        dataset_name="refcoco",
    )
    defaults.update(overrides)
    return GroundingSample(**defaults)


def test_construction_succeeds():
    sample = make_sample()
    assert sample.image_id == 1
    assert sample.dataset_name == "refcoco"


def test_image_path_accepts_none():
    sample = make_sample(image_path=None)
    assert sample.image_path is None


def test_image_path_coerced_to_path():
    sample = make_sample(image_path="foo.jpg")
    assert isinstance(sample.image_path, Path)


def test_rejects_empty_expression():
    with pytest.raises(ValueError):
        make_sample(expression="   ")


def test_rejects_invalid_bbox():
    with pytest.raises(ValueError):
        make_sample(bbox_xyxy=(50.0, 10.0, 10.0, 60.0))


def test_rejects_wrong_length_bbox():
    with pytest.raises(ValueError):
        make_sample(bbox_xyxy=(1.0, 2.0, 3.0))


def test_rejects_empty_split():
    with pytest.raises(ValueError):
        make_sample(split="")


def test_rejects_empty_dataset_name():
    with pytest.raises(ValueError):
        make_sample(dataset_name="")
