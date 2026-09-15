"""Promote raw experiment sessions (Day 4/4.75 live_grounding.py output)
into curated, versioned datasets under datasets/custom/.

Raw experiment directories under outputs/ are never modified by anything
in this module -- promotion only ever reads from a session directory and
writes to a separate output directory. See Day 5 spec's "Critical Design
Rule": outputs/ is immutable evidence, datasets/custom/ is curated data.
"""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from data.schemas import GroundingSampleRecord, TrackingFrameRecord, TrackingSequenceRecord
from data.validation import validate_bbox
from grounding.expression_parser import extract_target_noun

SEQUENCE_FIELDS = [f.name for f in fields(TrackingSequenceRecord)]
FRAME_FIELDS = [
    "sequence_id", "frame_id", "timestamp", "image_path", "target_id", "prompt",
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "bbox_source",
    "target_visible", "tracker_success", "detector_confidence", "reranker_score",
    "dino_called", "semantic_verification", "reacquisition_attempt", "reacquisition_success",
    "identity_switch", "bbox_jitter", "schema_version",
]
SAMPLE_FIELDS = [
    "sample_id", "image_path", "prompt", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
    "image_width", "image_height", "target_category", "attributes", "num_competing_objects",
    "source_type", "source_run", "source_frame_id", "outcome", "failure_type", "split", "schema_version",
]


def make_stable_id(prefix: str, *parts: object) -> str:
    """Deterministic ID from provenance parts -- running promotion twice on
    the same source must produce the same ID, never a random UUID."""
    joined = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


@dataclass
class PromotionResult:
    session_dir: str
    dataset_type: str
    dry_run: bool = False
    output_dir: str | None = None

    frames_found: int = 0
    valid_frames: int = 0
    invalid_frames: int = 0
    sequences_found: int = 0
    samples_found: int = 0

    new_records: int = 0
    existing_records: int = 0
    rejected_records: int = 0

    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _load_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _as_bool(value: str) -> bool:
    return value == "True"


def _as_float_or_none(value: str | None) -> float | None:
    return float(value) if value not in (None, "") else None


def _bbox_from_frame_row(row: dict) -> tuple[float, float, float, float] | None:
    keys = ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]
    values = [row.get(k) for k in keys]
    if any(v in (None, "") for v in values):
        return None
    return tuple(float(v) for v in values)


def _sequence_row(record: TrackingSequenceRecord) -> dict:
    return {name: getattr(record, name) for name in SEQUENCE_FIELDS}


def _frame_record_row(record: TrackingFrameRecord) -> dict:
    row = {name: getattr(record, name) for name in FRAME_FIELDS if name not in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")}
    if record.bbox_xyxy is not None:
        row["bbox_x1"], row["bbox_y1"], row["bbox_x2"], row["bbox_y2"] = record.bbox_xyxy
    else:
        row["bbox_x1"] = row["bbox_y1"] = row["bbox_x2"] = row["bbox_y2"] = None
    return row


def _sample_row(record: GroundingSampleRecord) -> dict:
    row = {name: getattr(record, name) for name in SAMPLE_FIELDS if name not in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")}
    if record.bbox_xyxy is not None:
        row["bbox_x1"], row["bbox_y1"], row["bbox_x2"], row["bbox_y2"] = record.bbox_xyxy
    else:
        row["bbox_x1"] = row["bbox_y1"] = row["bbox_x2"] = row["bbox_y2"] = None
    return row


def _merge_and_write_csv(path: Path, new_rows: list[dict], id_field: str, fieldnames: list[str]) -> tuple[int, int]:
    """Idempotent write: rows whose ID already exists in `path` are skipped.
    Returns (num_new_written, num_already_existing)."""
    existing = _load_csv(path)
    existing_ids = {r[id_field] for r in existing}
    to_add = [r for r in new_rows if str(r[id_field]) not in existing_ids]

    path.parent.mkdir(parents=True, exist_ok=True)
    all_rows = existing + [{k: r.get(k) for k in fieldnames} for r in to_add]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    return len(to_add), len(existing)


def _resolve_frame_media(
    session_dir: Path,
    ordinal: int,
    *,
    media_mode: str,
    sequence_id: str,
    output_dir: Path | None,
    warnings: list[str],
) -> str | None:
    video_path = session_dir / "videos" / "session.mp4"
    if not video_path.is_file():
        return None

    if media_mode == "reference":
        return f"{video_path}#frame_index={ordinal}"

    if media_mode == "copy" and output_dir is not None:
        try:
            import cv2

            cap = cv2.VideoCapture(str(video_path))
            cap.set(cv2.CAP_PROP_POS_FRAMES, ordinal)
            ok, frame = cap.read()
            cap.release()
            if not ok:
                warnings.append(f"could not extract frame {ordinal} from {video_path}")
                return None
            rel_path = Path("media") / "frames" / sequence_id / f"{ordinal}.jpg"
            out_path = output_dir / rel_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), frame)
            return str(rel_path)
        except Exception as exc:  # pragma: no cover -- defensive, media extraction is best-effort
            warnings.append(f"frame extraction failed for ordinal {ordinal}: {exc}")
            return None

    return None


def promote_tracking_session(
    session_dir: Path,
    output_dir: Path,
    *,
    media_mode: str = "reference",
    dry_run: bool = False,
) -> PromotionResult:
    session_dir = Path(session_dir)
    output_dir = Path(output_dir)
    frames_path = session_dir / "frames.csv"

    result = PromotionResult(session_dir=str(session_dir), dataset_type="tracking", dry_run=dry_run, output_dir=str(output_dir))

    if not frames_path.is_file():
        result.errors.append(f"missing required file: {frames_path}")
        return result

    config = {}
    config_path = session_dir / "config.yaml"
    if config_path.is_file():
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    session_id = config.get("session_id") or session_dir.name

    frames_rows = _load_csv(frames_path)
    result.frames_found = len(frames_rows)
    if not frames_rows:
        result.warnings.append("frames.csv is empty")
        return result

    all_sorted = sorted(frames_rows, key=lambda r: int(r["frame_id"]))
    ordinal_by_frame_id = {int(r["frame_id"]): i for i, r in enumerate(all_sorted)}

    by_target: dict[str, list[dict]] = {}
    for row in frames_rows:
        by_target.setdefault(row["target_id"], []).append(row)

    sequences: list[TrackingSequenceRecord] = []
    frame_records: list[TrackingFrameRecord] = []

    for target_id, rows in by_target.items():
        rows = sorted(rows, key=lambda r: int(r["frame_id"]))
        prompt = rows[0]["prompt"]
        sequence_id = make_stable_id("trk", session_id, target_id, prompt)

        for row in rows:
            bbox = _bbox_from_frame_row(row)
            issue = validate_bbox(bbox)
            if issue is not None:
                result.invalid_frames += 1
                result.warnings.append(f"frame {row['frame_id']}: {issue.detail}")
                bbox = None
            else:
                result.valid_frames += 1

            image_path = _resolve_frame_media(
                session_dir, ordinal_by_frame_id[int(row["frame_id"])],
                media_mode=media_mode, sequence_id=sequence_id,
                output_dir=output_dir if not dry_run else None, warnings=result.warnings,
            )

            frame_records.append(
                TrackingFrameRecord(
                    sequence_id=sequence_id,
                    frame_id=int(row["frame_id"]),
                    timestamp=float(row["timestamp"]),
                    image_path=image_path,
                    target_id=int(target_id),
                    prompt=row["prompt"],
                    bbox_xyxy=bbox,
                    bbox_source=row["bbox_source"],
                    target_visible=_as_bool(row["target_visible"]),
                    tracker_success=_as_bool(row["tracker_success"]),
                    detector_confidence=_as_float_or_none(row.get("detector_confidence")),
                    reranker_score=_as_float_or_none(row.get("reranker_score")),
                    dino_called=_as_bool(row["dino_called"]),
                    semantic_verification=_as_bool(row["semantic_verification"]),
                    reacquisition_attempt=_as_bool(row["reacquisition_attempt"]),
                    reacquisition_success=_as_bool(row["reacquisition_success"]),
                    identity_switch=_as_bool(row["identity_switch"]),
                    bbox_jitter=_as_float_or_none(row.get("bbox_jitter")),
                )
            )

        acquisition_success = any(
            r["bbox_source"] == "grounding" and _as_bool(r["target_visible"]) and not _as_bool(r["reacquisition_attempt"])
            for r in rows
        )
        reacq_attempted = any(_as_bool(r["reacquisition_attempt"]) for r in rows)
        reacq_success = any(_as_bool(r["reacquisition_success"]) for r in rows) if reacq_attempted else None
        identity_switch_count = sum(1 for r in rows if _as_bool(r["identity_switch"]))

        sequences.append(
            TrackingSequenceRecord(
                sequence_id=sequence_id,
                session_id=session_id,
                target_id=int(target_id),
                prompt=prompt,
                start_frame=int(rows[0]["frame_id"]),
                end_frame=int(rows[-1]["frame_id"]),
                frame_count=len(rows),
                duration_seconds=float(rows[-1]["timestamp"]) - float(rows[0]["timestamp"]),
                target_category=extract_target_noun(prompt),
                acquisition_success=acquisition_success,
                reacquisition_attempted=reacq_attempted,
                reacquisition_success=reacq_success,
                identity_switch_count=identity_switch_count,
                source_session=session_id,
            )
        )

    result.sequences_found = len(sequences)

    if dry_run:
        return result

    new_seq, existing_seq = _merge_and_write_csv(
        output_dir / "sequences.csv", [_sequence_row(s) for s in sequences], "sequence_id", SEQUENCE_FIELDS
    )
    _merge_frame_records(output_dir / "frames.csv", frame_records)

    result.new_records = new_seq
    result.existing_records = existing_seq
    return result


def _merge_frame_records(path: Path, records: list[TrackingFrameRecord]) -> tuple[int, int]:
    """Frame records are keyed by (sequence_id, frame_id) together, not a
    single field -- dedup manually rather than forcing them through
    _merge_and_write_csv's single-id-field assumption."""
    existing = _load_csv(path)
    existing_keys = {(r["sequence_id"], r["frame_id"]) for r in existing}
    rows = [_frame_record_row(r) for r in records]
    to_add = [r for r in rows if (str(r["sequence_id"]), str(r["frame_id"])) not in existing_keys]

    path.parent.mkdir(parents=True, exist_ok=True)
    all_rows = existing + [{k: r.get(k) for k in FRAME_FIELDS} for r in to_add]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FRAME_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)
    return len(to_add), len(existing)


def promote_grounding_session(
    session_dir: Path,
    output_dir: Path,
    *,
    media_mode: str = "reference",
    dry_run: bool = False,
) -> PromotionResult:
    """Promotes a Day 4-style live_grounding.py session (session_log.csv of
    ok/fail judgments) into GroundingSampleRecords.

    Note: Day 4 sessions don't reliably save an image per judged command
    (only on an explicit screenshot keypress), so `image_path` is left None
    here rather than fuzzy-matched to a screenshot by timestamp -- an
    uncertain match would be worse than an honest gap.
    """
    session_dir = Path(session_dir)
    output_dir = Path(output_dir)
    log_path = session_dir / "session_log.csv"

    result = PromotionResult(session_dir=str(session_dir), dataset_type="grounding", dry_run=dry_run, output_dir=str(output_dir))

    if not log_path.is_file():
        result.errors.append(f"missing required file: {log_path}")
        return result

    rows = _load_csv(log_path)
    result.frames_found = len(rows)
    if not rows:
        result.warnings.append("session_log.csv is empty")
        return result

    samples: list[GroundingSampleRecord] = []
    for i, row in enumerate(rows):
        bbox = _parse_bbox_literal(row.get("selected_bbox"))
        issue = validate_bbox(bbox)
        if issue is not None:
            result.invalid_frames += 1
            result.warnings.append(f"row {i}: {issue.detail}")
            bbox = None
        else:
            result.valid_frames += 1

        sample_id = make_stable_id("grd", session_dir.name, i, row["prompt"])
        num_competing = row.get("num_competing_objects")
        samples.append(
            GroundingSampleRecord(
                sample_id=sample_id,
                image_path=None,
                prompt=row["prompt"],
                bbox_xyxy=bbox,
                image_width=None,
                image_height=None,
                target_category=extract_target_noun(row["prompt"]),
                num_competing_objects=int(num_competing) if num_competing not in (None, "") else None,
                source_type="live_grounding",
                source_run=session_dir.name,
                source_frame_id=i,
                outcome=row.get("outcome") or None,
                failure_type=row.get("failure_type") or None,
            )
        )

    result.samples_found = len(samples)

    if dry_run:
        return result

    new_count, existing_count = _merge_and_write_csv(
        output_dir / "samples.csv", [_sample_row(s) for s in samples], "sample_id", SAMPLE_FIELDS
    )
    result.new_records = new_count
    result.existing_records = existing_count
    return result


def _parse_bbox_literal(value: str | None) -> tuple[float, float, float, float] | None:
    """Parses the "[x1, y1, x2, y2]"-style string live_grounding.py writes."""
    if not value:
        return None
    try:
        cleaned = value.strip().strip("[]")
        if not cleaned:
            return None
        parts = [float(v.strip()) for v in cleaned.split(",")]
        if len(parts) != 4:
            return None
        return tuple(parts)
    except ValueError:
        return None
