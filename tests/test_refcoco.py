from pathlib import Path

import numpy as np
import pytest

from data.refcoco import _samples_from_example


def _fake_example():
    return {
        "image/id": np.int64(42),
        "image": np.zeros((100, 200, 3), dtype=np.uint8),  # height=100, width=200
        "objects": {
            # normalized (ymin, xmin, ymax, xmax)
            "bbox": np.array([[0.1, 0.2, 0.5, 0.6]], dtype=np.float32),
            "refexp": {
                "raw": np.array([[b"the red car", b"car on the left"]], dtype=object),
            },
        },
    }


def test_samples_from_example_one_sample_per_expression():
    samples = _samples_from_example(_fake_example(), dataset_name="refcoco", split="train")

    assert len(samples) == 2
    assert {s.expression for s in samples} == {"the red car", "car on the left"}


def test_samples_from_example_denormalizes_bbox():
    samples = _samples_from_example(_fake_example(), dataset_name="refcoco", split="train")

    for sample in samples:
        assert sample.bbox_xyxy == pytest.approx((40.0, 10.0, 120.0, 50.0))


def test_samples_from_example_metadata():
    samples = _samples_from_example(_fake_example(), dataset_name="refcoco", split="train")

    for sample in samples:
        assert sample.image_id == 42
        assert sample.dataset_name == "refcoco"
        assert sample.split == "train"
        assert sample.image_path is None


def test_samples_from_example_builds_image_path_when_dir_given():
    samples = _samples_from_example(
        _fake_example(),
        dataset_name="refcoco",
        split="train",
        coco_images_dir=Path("/data/coco_train2014"),
    )

    expected = Path("/data/coco_train2014") / "COCO_train2014_000000000042.jpg"
    assert all(s.image_path == expected for s in samples)
