from pathlib import Path

from data.refcoco import _samples_from_ref


def _fake_ref():
    # Shape matches the real refs(<partition>).p records from
    # https://github.com/lichengunc/refer (verified against actual data).
    return {
        "ref_id": 0,
        "ann_id": 1719310,
        "image_id": 581857,
        "split": "train",
        "category_id": 1,
        "sentences": [
            {"sent_id": 0, "raw": "THE LADY WITH THE BLUE SHIRT"},
            {"sent_id": 1, "raw": "lady w back to us"},
        ],
    }


def _fake_ann():
    # bbox is COCO-style (x, y, w, h) in absolute pixel coordinates.
    return {"id": 1719310, "image_id": 581857, "bbox": [40.0, 10.0, 80.0, 40.0], "area": 3200.0}


def _fake_image():
    return {"id": 581857, "file_name": "COCO_train2014_000000581857.jpg", "height": 100, "width": 200}


def test_samples_from_ref_one_sample_per_sentence():
    samples = _samples_from_ref(_fake_ref(), ann=_fake_ann(), image=_fake_image(), dataset_name="refcoco")

    assert len(samples) == 2
    assert {s.expression for s in samples} == {"THE LADY WITH THE BLUE SHIRT", "lady w back to us"}


def test_samples_from_ref_converts_xywh_to_xyxy():
    samples = _samples_from_ref(_fake_ref(), ann=_fake_ann(), image=_fake_image(), dataset_name="refcoco")

    for sample in samples:
        assert sample.bbox_xyxy == (40.0, 10.0, 120.0, 50.0)


def test_samples_from_ref_metadata():
    samples = _samples_from_ref(_fake_ref(), ann=_fake_ann(), image=_fake_image(), dataset_name="refcoco")

    for sample in samples:
        assert sample.image_id == 581857
        assert sample.dataset_name == "refcoco"
        assert sample.split == "train"
        assert sample.image_path is None


def test_samples_from_ref_builds_image_path_when_dir_given():
    samples = _samples_from_ref(
        _fake_ref(),
        ann=_fake_ann(),
        image=_fake_image(),
        dataset_name="refcoco",
        coco_images_dir=Path("/data/coco_train2014"),
    )

    expected = Path("/data/coco_train2014") / "COCO_train2014_000000581857.jpg"
    assert all(s.image_path == expected for s in samples)
