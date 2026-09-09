"""RefCOCO / RefCOCO+ / RefCOCOg loader.

Parses the raw annotation format from https://github.com/lichengunc/refer
(`instances.json` + `refs(<partition>).p`) directly, together with COCO 2014
images. TensorFlow Datasets ships an official `ref_coco` builder, but it
unconditionally decodes instance-segmentation masks via pycocotools for
every referring expression -- a mandatory native dependency (and a
build-tooling headache on Windows) for a field `GroundingSample` doesn't
use. Parsing the refer-toolkit files ourselves avoids that dependency while
producing the same boxes and expressions. No TF/TFDS objects are involved:
every public function here returns plain `GroundingSample` instances.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Iterator

from common.errors import DatasetSourceMissingError
from data.boxes import xywh_to_xyxy
from data.schemas import GroundingSample

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_RAW_DIR = _REPO_ROOT / "datasets" / "raw"
_DEFAULT_REFCOCO_DIR = _DEFAULT_RAW_DIR / "refcoco"
_DEFAULT_COCO_IMAGES_DIR = _DEFAULT_RAW_DIR / "coco" / "train2014"

# Public dataset name -> (refer-toolkit subfolder, partition suffix in refs(<partition>).p)
_DATASET_CONFIGS = {
    "refcoco": ("refcoco", "unc"),
    "refcoco+": ("refcoco+", "unc"),
    "refcocog": ("refcocog", "umd"),
}

# Public/alias split name -> raw split value stored inside refs(<partition>).p
_SPLIT_ALIASES = {
    "refcoco": {"train": "train", "val": "val", "validation": "val", "testa": "testA", "testb": "testB"},
    "refcoco+": {"train": "train", "val": "val", "validation": "val", "testa": "testA", "testb": "testB"},
    "refcocog": {"train": "train", "val": "val", "validation": "val", "test": "test"},
}

MANUAL_DATA_NOTES = [
    "RefCOCO / RefCOCO+ / RefCOCOg all reuse COCO 2014 training images (train2014/).",
    "Annotations come from https://github.com/lichengunc/refer and must be manually",
    "downloaded; they are not fetched automatically.",
]


def available_datasets() -> list[str]:
    return sorted(_DATASET_CONFIGS)


def available_splits(dataset_name: str) -> list[str]:
    return sorted(set(_SPLIT_ALIASES[dataset_name].values()))


def _resolve_split(dataset_name: str, split: str) -> str:
    aliases = _SPLIT_ALIASES[dataset_name]
    key = split.lower()
    if key not in aliases:
        raise ValueError(
            f"Unknown split '{split}' for dataset '{dataset_name}'. "
            f"Valid splits: {available_splits(dataset_name)}"
        )
    return aliases[key]


def _dataset_dir(refcoco_dir: Path, dataset_name: str) -> Path:
    folder, _partition = _DATASET_CONFIGS[dataset_name]
    return refcoco_dir / folder


def _refs_path(refcoco_dir: Path, dataset_name: str) -> Path:
    _folder, partition = _DATASET_CONFIGS[dataset_name]
    return _dataset_dir(refcoco_dir, dataset_name) / f"refs({partition}).p"


def _instances_path(refcoco_dir: Path, dataset_name: str) -> Path:
    return _dataset_dir(refcoco_dir, dataset_name) / "instances.json"


def _check_sources(refcoco_dir: Path, coco_images_dir: Path, dataset_name: str) -> list[str]:
    missing: list[str] = []

    has_images = coco_images_dir.is_dir() and any(coco_images_dir.iterdir())
    if not has_images:
        missing.append(f"{coco_images_dir} (COCO 2014 training images)")

    instances_path = _instances_path(refcoco_dir, dataset_name)
    if not instances_path.is_file():
        missing.append(f"{instances_path} (COCO-format image/annotation index for this dataset)")

    refs_path = _refs_path(refcoco_dir, dataset_name)
    if not refs_path.is_file():
        missing.append(f"{refs_path} (referring-expression annotations)")

    return missing


def _samples_from_ref(
    ref: dict,
    *,
    ann: dict,
    image: dict,
    dataset_name: str,
    coco_images_dir: Path | None = None,
) -> list[GroundingSample]:
    """Convert one refer-toolkit ref (+ its matched COCO ann/image) into samples.

    One GroundingSample is produced per referring expression, since a single
    box is typically described by several human-written sentences.
    """
    bbox_xyxy = xywh_to_xyxy(tuple(ann["bbox"]))
    image_path = Path(coco_images_dir) / image["file_name"] if coco_images_dir is not None else None

    return [
        GroundingSample(
            image_path=image_path,
            image_id=ref["image_id"],
            expression=sentence["raw"],
            bbox_xyxy=bbox_xyxy,
            split=ref["split"],
            dataset_name=dataset_name,
        )
        for sentence in ref["sentences"]
    ]


def load_refcoco(
    dataset_name: str,
    split: str,
    *,
    refcoco_dir: str | Path | None = None,
    coco_images_dir: str | Path | None = None,
    max_samples: int | None = None,
) -> Iterator[GroundingSample]:
    """Yield `GroundingSample`s for `dataset_name`/`split`.

    Raises `DatasetSourceMissingError` (with a readable, actionable message)
    if the manually-downloaded COCO images / RefCOCO annotations are absent.
    """
    if dataset_name not in _DATASET_CONFIGS:
        raise ValueError(f"Unknown RefCOCO dataset '{dataset_name}'. Choose from {available_datasets()}.")

    resolved_split = _resolve_split(dataset_name, split)

    refcoco_dir = Path(refcoco_dir) if refcoco_dir else _DEFAULT_REFCOCO_DIR
    coco_images_dir = Path(coco_images_dir) if coco_images_dir else _DEFAULT_COCO_IMAGES_DIR

    missing = _check_sources(refcoco_dir, coco_images_dir, dataset_name)
    if missing:
        raise DatasetSourceMissingError(
            dataset_name=dataset_name,
            missing=missing,
            expected_dir=str(refcoco_dir),
            notes=MANUAL_DATA_NOTES,
        )

    try:
        with _instances_path(refcoco_dir, dataset_name).open("r", encoding="utf-8") as f:
            instances = json.load(f)
        with _refs_path(refcoco_dir, dataset_name).open("rb") as f:
            refs = pickle.load(f)
    except Exception as exc:
        raise RuntimeError(f"Failed to read RefCOCO annotations for '{dataset_name}': {exc}") from exc

    images_by_id = {image["id"]: image for image in instances["images"]}
    anns_by_id = {ann["id"]: ann for ann in instances["annotations"]}

    yielded = 0
    for ref in refs:
        if ref["split"] != resolved_split:
            continue

        ann = anns_by_id.get(ref["ann_id"])
        image = images_by_id.get(ref["image_id"])
        if ann is None or image is None:
            continue  # incomplete cross-reference in the source data; skip defensively

        for sample in _samples_from_ref(
            ref,
            ann=ann,
            image=image,
            dataset_name=dataset_name,
            coco_images_dir=coco_images_dir,
        ):
            yield sample
            yielded += 1
            if max_samples is not None and yielded >= max_samples:
                return
