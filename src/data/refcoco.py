"""RefCOCO / RefCOCO+ / RefCOCOg loader, backed by TensorFlow Datasets.

TensorFlow Dataset objects never leave this module: every public function
returns plain `GroundingSample` instances (see data.schemas).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from common.errors import DatasetSourceMissingError
from data.schemas import GroundingSample

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_MANUAL_DIR = _REPO_ROOT / "datasets" / "raw" / "refcoco"
_DEFAULT_DATA_DIR = _REPO_ROOT / "datasets" / "processed" / "tfds"

# Public dataset name -> TFDS `ref_coco` builder config.
_DATASET_CONFIGS = {
    "refcoco": "refcoco_unc",
    "refcoco+": "refcocoplus_unc",
    "refcocog": "refcocog_umd",
}

# Public/alias split name -> actual TFDS split name, per dataset.
_SPLIT_ALIASES = {
    "refcoco": {"train": "train", "val": "validation", "validation": "validation", "testa": "testA", "testb": "testB"},
    "refcoco+": {"train": "train", "val": "validation", "validation": "validation", "testa": "testA", "testb": "testB"},
    "refcocog": {"train": "train", "val": "validation", "validation": "validation", "test": "test"},
}

MANUAL_DIR_NOTES = [
    "RefCOCO / RefCOCO+ / RefCOCOg all reuse COCO 2014 training images (train2014/).",
    "Annotations come from https://github.com/lichengunc/refer and must be prepared",
    "into the TFDS manual-download layout described in the TFDS 'ref_coco' docs.",
    "These source files require manual download; they are not fetched automatically.",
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


def _check_manual_sources(manual_dir: Path) -> list[str]:
    """Return a list of human-readable descriptions of missing source files."""
    missing: list[str] = []

    images_dir = manual_dir / "coco_train2014"
    has_images = images_dir.is_dir() and any(images_dir.iterdir())
    if not has_images:
        missing.append(f"{images_dir} (COCO 2014 training images)")

    has_annotations = manual_dir.is_dir() and any(manual_dir.glob("*.json"))
    if not has_annotations:
        missing.append(f"{manual_dir}/*.json (prepared RefCOCO annotation file)")

    return missing


def _bbox_to_xyxy(bbox_normalized, *, height: int, width: int) -> tuple[float, float, float, float]:
    """TFDS BBoxFeature values are normalized (ymin, xmin, ymax, xmax) in [0, 1]."""
    ymin, xmin, ymax, xmax = (float(v) for v in bbox_normalized)
    return (xmin * width, ymin * height, xmax * width, ymax * height)


def _samples_from_example(
    example: dict,
    *,
    dataset_name: str,
    split: str,
    coco_images_dir: Path | None = None,
) -> list[GroundingSample]:
    """Convert one decoded `ref_coco` example (as returned by tfds.as_numpy) into samples.

    One GroundingSample is produced per (object, referring expression) pair,
    since a single box is typically described by several expressions.
    """
    image_id = int(example["image/id"])
    height, width = (int(dim) for dim in example["image"].shape[:2])

    image_path = None
    if coco_images_dir is not None:
        image_path = Path(coco_images_dir) / f"COCO_train2014_{image_id:012d}.jpg"

    objects = example["objects"]
    bboxes = objects["bbox"]
    refexps = objects["refexp"]["raw"]

    samples: list[GroundingSample] = []
    for obj_bbox, obj_refexps in zip(bboxes, refexps):
        bbox_xyxy = _bbox_to_xyxy(obj_bbox, height=height, width=width)
        for raw in obj_refexps:
            expression = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            samples.append(
                GroundingSample(
                    image_path=image_path,
                    image_id=image_id,
                    expression=expression,
                    bbox_xyxy=bbox_xyxy,
                    split=split,
                    dataset_name=dataset_name,
                )
            )
    return samples


def load_refcoco(
    dataset_name: str,
    split: str,
    *,
    data_dir: str | Path | None = None,
    manual_dir: str | Path | None = None,
    coco_images_dir: str | Path | None = None,
    max_samples: int | None = None,
) -> Iterator[GroundingSample]:
    """Yield `GroundingSample`s for `dataset_name`/`split` via TensorFlow Datasets.

    Raises `DatasetSourceMissingError` (with a readable, actionable message)
    if the manually-downloaded COCO images / RefCOCO annotations are absent,
    instead of letting TFDS fail with a low-level stack trace.
    """
    if dataset_name not in _DATASET_CONFIGS:
        raise ValueError(f"Unknown RefCOCO dataset '{dataset_name}'. Choose from {available_datasets()}.")

    tfds_split = _resolve_split(dataset_name, split)
    builder_config = _DATASET_CONFIGS[dataset_name]

    manual_dir = Path(manual_dir) if manual_dir else _DEFAULT_MANUAL_DIR
    data_dir = Path(data_dir) if data_dir else _DEFAULT_DATA_DIR
    coco_images_dir = Path(coco_images_dir) if coco_images_dir else manual_dir / "coco_train2014"

    missing = _check_manual_sources(manual_dir)
    if missing:
        raise DatasetSourceMissingError(
            dataset_name=dataset_name,
            missing=missing,
            expected_dir=str(manual_dir),
            notes=MANUAL_DIR_NOTES,
        )

    try:
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise RuntimeError(
            "tensorflow-datasets is not installed. Run `pip install -r requirements.txt`."
        ) from exc

    try:
        builder = tfds.builder(f"ref_coco/{builder_config}", data_dir=str(data_dir))
        builder.download_and_prepare(
            download_config=tfds.download.DownloadConfig(manual_dir=str(manual_dir))
        )
        ds = tfds.as_numpy(builder.as_dataset(split=tfds_split))
    except Exception as exc:
        raise RuntimeError(f"Failed to prepare RefCOCO ('{dataset_name}', split '{split}'): {exc}") from exc

    yielded = 0
    for example in ds:
        for sample in _samples_from_example(
            example,
            dataset_name=dataset_name,
            split=split,
            coco_images_dir=coco_images_dir,
        ):
            yield sample
            yielded += 1
            if max_samples is not None and yielded >= max_samples:
                return
