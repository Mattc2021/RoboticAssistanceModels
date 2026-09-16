"""Dataset validation: bounding boxes, media references, ID uniqueness,
tracking-sequence continuity.

Never silently repairs invalid data -- a malformed box is reported, never
coordinate-swapped or clamped; a missing field fails validation rather
than being fabricated. See Day 5 spec section 11.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from data.boxes import box_is_valid
from data.schemas import DATASET_SCHEMA_VERSION


@dataclass(frozen=True)
class ValidationIssue:
    severity: str  # "ERROR" | "WARNING"
    code: str
    detail: str


def validate_bbox(
    bbox: tuple[float, float, float, float] | None,
    *,
    image_width: float | None = None,
    image_height: float | None = None,
) -> ValidationIssue | None:
    """None means either "no box" (valid -- e.g. a failed-detection frame)
    or "a well-formed box"; anything malformed comes back as an ERROR,
    never silently corrected (no coordinate swapping, no clamping)."""
    if bbox is None:
        return None
    if len(bbox) != 4:
        return ValidationIssue("ERROR", "INVALID_BBOX", f"expected 4 coordinates, got {bbox!r}")
    try:
        coords = tuple(float(v) for v in bbox)
    except (TypeError, ValueError):
        return ValidationIssue("ERROR", "INVALID_BBOX", f"non-numeric coordinate in {bbox!r}")
    if not box_is_valid(coords, image_width=image_width, image_height=image_height):
        return ValidationIssue("ERROR", "INVALID_BBOX", f"malformed or out-of-bounds box: {bbox!r}")
    return None


def validate_media_reference(path_str: str | None, *, base_dir: Path | None = None) -> ValidationIssue | None:
    """Supports the "file#frame_index=N" convention used for video-referenced
    tracking frames -- only the file part is checked to exist."""
    if path_str is None:
        return None
    real_path = path_str.split("#", 1)[0]
    p = Path(real_path)
    if base_dir is not None and not p.is_absolute():
        p = base_dir / p
    if not p.exists():
        return ValidationIssue("ERROR", "MISSING_MEDIA", f"referenced media not found: {path_str}")
    return None


def validate_unique_ids(records: list[dict], id_field: str) -> list[ValidationIssue]:
    """Duplicate ID + identical content -> WARNING (harmless re-write).
    Duplicate ID + different content -> ERROR (a real collision/bookkeeping bug)."""
    seen: dict[str, dict] = {}
    issues: list[ValidationIssue] = []
    for record in records:
        rid = record[id_field]
        if rid in seen:
            if seen[rid] == record:
                issues.append(ValidationIssue("WARNING", "DUPLICATE_ID", f"{id_field}={rid} repeated with identical content"))
            else:
                issues.append(ValidationIssue("ERROR", "DUPLICATE_ID_CONFLICT", f"{id_field}={rid} repeated with different content"))
        else:
            seen[rid] = record
    return issues


def validate_tracking_sequence_continuity(frames: list[dict]) -> list[ValidationIssue]:
    """Checks ONE sequence's frames (already filtered to one sequence_id).

    Temporary target loss (target_visible == False mid-sequence) is
    explicitly allowed and not flagged. Frame-order, timestamp-monotonicity,
    and target_id/prompt consistency violations are not.
    """
    issues: list[ValidationIssue] = []
    if not frames:
        return issues

    frame_ids = [int(f["frame_id"]) for f in frames]
    if frame_ids != sorted(frame_ids):
        issues.append(ValidationIssue("ERROR", "FRAME_ORDER", "frame_ids are not monotonically increasing"))

    timestamps = [float(f["timestamp"]) for f in frames]
    if any(t2 < t1 for t1, t2 in zip(timestamps, timestamps[1:])):
        issues.append(ValidationIssue("ERROR", "NONMONOTONIC_TIMESTAMPS", "timestamps are not monotonically non-decreasing"))

    target_ids = {f["target_id"] for f in frames}
    if len(target_ids) > 1:
        issues.append(ValidationIssue("ERROR", "TARGET_ID_CHANGED", f"target_id changed within one sequence: {sorted(target_ids)}"))

    prompts = {f["prompt"] for f in frames}
    if len(prompts) > 1:
        issues.append(ValidationIssue("ERROR", "PROMPT_CHANGED", f"prompt changed within one sequence: {sorted(prompts)}"))

    return issues


def validate_sequence_summary(sequence: dict, frames: list[dict]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if int(sequence["start_frame"]) > int(sequence["end_frame"]):
        issues.append(ValidationIssue("ERROR", "INVALID_SEQUENCE_RANGE", "start_frame > end_frame"))
    if int(sequence["frame_count"]) != len(frames):
        issues.append(
            ValidationIssue(
                "ERROR", "FRAME_COUNT_MISMATCH",
                f"declared frame_count={sequence['frame_count']} but found {len(frames)} frame records",
            )
        )
    return issues


def _load_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _bbox_from_row(row: dict, prefix: str = "bbox_") -> tuple[float, float, float, float] | None:
    keys = [f"{prefix}x1", f"{prefix}y1", f"{prefix}x2", f"{prefix}y2"]
    values = [row.get(k) for k in keys]
    if any(v in (None, "") for v in values):
        return None
    return tuple(float(v) for v in values)


def validate_tracking_dataset(dataset_dir: Path) -> dict:
    """Validate a promoted tracking dataset directory (sequences.csv + frames.csv)."""
    issues: list[ValidationIssue] = []
    sequences = _load_csv(dataset_dir / "sequences.csv")
    frames = _load_csv(dataset_dir / "frames.csv")

    issues += validate_unique_ids(sequences, "sequence_id")

    frames_by_sequence: dict[str, list[dict]] = {}
    for row in frames:
        frames_by_sequence.setdefault(row["sequence_id"], []).append(row)

    media_dir = dataset_dir / "media"
    for row in frames:
        bbox_issue = validate_bbox(_bbox_from_row(row))
        if bbox_issue:
            issues.append(bbox_issue)
        media_issue = validate_media_reference(row.get("image_path") or None, base_dir=dataset_dir)
        if media_issue:
            issues.append(media_issue)

    for seq in sequences:
        seq_frames = frames_by_sequence.get(seq["sequence_id"], [])
        if not seq_frames:
            issues.append(ValidationIssue("ERROR", "MISSING_FRAMES", f"sequence {seq['sequence_id']} has no frame records"))
            continue
        issues += validate_sequence_summary(seq, seq_frames)
        issues += validate_tracking_sequence_continuity(seq_frames)

    referenced_sequence_ids = {row["sequence_id"] for row in frames}
    known_sequence_ids = {seq["sequence_id"] for seq in sequences}
    for sid in referenced_sequence_ids - known_sequence_ids:
        issues.append(ValidationIssue("ERROR", "UNKNOWN_SEQUENCE_ID", f"frames reference unknown sequence_id={sid}"))

    return _build_report("tracking", issues, sequences=len(sequences), frames=len(frames))


def validate_grounding_dataset(dataset_dir: Path) -> dict:
    """Validate a promoted grounding dataset directory (samples.csv)."""
    issues: list[ValidationIssue] = []
    samples = _load_csv(dataset_dir / "samples.csv")

    issues += validate_unique_ids(samples, "sample_id")
    for row in samples:
        bbox_issue = validate_bbox(_bbox_from_row(row))
        if bbox_issue:
            issues.append(bbox_issue)
        media_issue = validate_media_reference(row.get("image_path") or None, base_dir=dataset_dir)
        if media_issue:
            issues.append(media_issue)

    return _build_report("grounding", issues, samples=len(samples))


def validate_hard_negatives_dataset(dataset_dir: Path) -> dict:
    """Validate a hard-negatives dataset directory (negatives.csv)."""
    issues: list[ValidationIssue] = []
    negatives = _load_csv(dataset_dir / "negatives.csv")

    issues += validate_unique_ids(negatives, "negative_id")
    for row in negatives:
        for field in ("baseline_bbox", "selected_bbox", "ground_truth_bbox"):
            raw = row.get(field)
            if raw:
                try:
                    bbox = tuple(float(v) for v in raw.strip("[]").split(","))
                except ValueError:
                    issues.append(ValidationIssue("ERROR", "INVALID_BBOX", f"unparseable {field}: {raw!r}"))
                    continue
                bbox_issue = validate_bbox(bbox)
                if bbox_issue:
                    issues.append(bbox_issue)

    return _build_report("hard_negatives", issues, negatives=len(negatives))


def _build_report(dataset_type: str, issues: list[ValidationIssue], **counts: int) -> dict:
    errors = [i for i in issues if i.severity == "ERROR"]
    warnings = [i for i in issues if i.severity == "WARNING"]
    report = {
        "dataset_type": dataset_type,
        "schema_version": DATASET_SCHEMA_VERSION,
        "valid": len(errors) == 0,
        "errors": len(errors),
        "warnings": len(warnings),
        "issues": [{"severity": i.severity, "code": i.code, "detail": i.detail} for i in issues],
    }
    report.update(counts)
    return report


def write_validation_report(report: dict, path: Path) -> None:
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
