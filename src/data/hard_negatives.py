"""Hard-negative schema, canonical failure taxonomy, and deduplication.

Different project stages invented their own failure-label strings. This
module normalizes all of them into one taxonomy without discarding the
original label, and deduplicates the same underlying failure when it was
independently observed by more than one experiment (e.g. a RefCOCO
regression seen by both reranker versions).

Stage keys (stored in every record's source_stage/observed_in, so they are
kept as-is) name the grounding experiments in docs/devlog.md:
    day_2     zero-shot Grounding DINO baseline   failure_analysis.csv
    day_3_5   spatial reranker v1, full split     regressions.csv
    day_3_75  spatial reranker v2, full split     regressions_v2.csv / comparison_v2.csv
    day_4     live grounding sessions             session_log.csv
    day_4_75  live tracking sessions              failures.csv
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field, replace
from pathlib import Path

from data.schemas import DATASET_SCHEMA_VERSION

# The canonical set every source failure label maps into. Sources may also
# preserve their own original string alongside the canonical one.
CANONICAL_FAILURE_TYPES = [
    "NO_DETECTION",
    "WRONG_CATEGORY",
    "WRONG_INSTANCE",
    "BAD_BOX",
    "SPATIAL_FAILURE",
    "ATTRIBUTE_FAILURE",
    "ORDINAL_FAILURE",
    "TRACKING_LOSS",
    "IDENTITY_SWITCH",
    "REACQUISITION_FAILURE",
    "PARTIAL_PARSE",
    "UNKNOWN",
]

# Fast path: source-specific labels that are already an exact (or
# near-exact) canonical spelling -- live_grounding.py's failures.csv writes these
# directly (see FAILURE_CATEGORIES in scripts/live_grounding.py).
_EXACT_FAILURE_LABEL_MAP = {
    "NO_DETECTION": "NO_DETECTION",
    "WRONG_CATEGORY": "WRONG_CATEGORY",
    "WRONG_INSTANCE": "WRONG_INSTANCE",
    "BAD_BOX": "BAD_BOX",
    "SPATIAL_FAILURE": "SPATIAL_FAILURE",
    "ATTRIBUTE_FAILURE": "ATTRIBUTE_FAILURE",
    "ORDINAL_FAILURE": "ORDINAL_FAILURE",
    "TRACKING_LOSS": "TRACKING_LOSS",
    "IDENTITY_SWITCH": "IDENTITY_SWITCH",
    "REACQUISITION_FAILURE": "REACQUISITION_FAILURE",
    "PARTIAL_PARSE": "PARTIAL_PARSE",
    "FLICKER": "TRACKING_LOSS",
    "OTHER": "UNKNOWN",
}

# Slow path: the baseline's failure_analysis.csv uses short free-text phrases
# ("spatial-relation confusion", "no detection"), and the rerankers'
# regressions.csv `failure_reason` is a full analysis sentence ("incorrect
# category filtering: a spurious off-category detection..."). Matched by
# substring against the lowercased original, in order (first match wins),
# so more specific phrases should be listed first.
_KEYWORD_TO_CANONICAL: list[tuple[str, str]] = [
    ("no detection", "NO_DETECTION"),
    ("wrong object instance", "WRONG_INSTANCE"),
    ("wrong instance", "WRONG_INSTANCE"),
    ("incorrect category", "WRONG_CATEGORY"),
    ("category filtering", "WRONG_CATEGORY"),
    ("wrong category", "WRONG_CATEGORY"),
    ("ordinal candidate-set impurity", "ORDINAL_FAILURE"),
    ("ordinal", "ORDINAL_FAILURE"),
    ("geometry assumption", "SPATIAL_FAILURE"),
    ("spatial-relation confusion", "SPATIAL_FAILURE"),
    ("spatial relation", "SPATIAL_FAILURE"),
    ("spatial failure", "SPATIAL_FAILURE"),
    ("color confusion", "ATTRIBUTE_FAILURE"),
    ("attribute failure", "ATTRIBUTE_FAILURE"),
    ("bounding-box geometry", "BAD_BOX"),
    ("bounding box", "BAD_BOX"),
    ("box quality", "BAD_BOX"),
    ("bad box", "BAD_BOX"),
    ("vocabulary gap", "PARTIAL_PARSE"),
    ("partial parse", "PARTIAL_PARSE"),
    ("tracking loss", "TRACKING_LOSS"),
    ("flicker", "TRACKING_LOSS"),
    ("identity switch", "IDENTITY_SWITCH"),
    ("reacquisition failure", "REACQUISITION_FAILURE"),
]


def canonicalize_failure_type(original: str | None) -> str:
    """Map a source-specific failure label to the canonical taxonomy.

    Never raises and never invents a category that wasn't observed --
    anything unrecognized (including empty/None) becomes UNKNOWN, which is
    itself a meaningful, honest signal ("we don't know how to classify
    this yet") rather than a silently wrong guess.
    """
    if not original:
        return "UNKNOWN"
    normalized = original.strip()
    exact = _EXACT_FAILURE_LABEL_MAP.get(normalized.upper())
    if exact is not None:
        return exact
    lowered = normalized.lower()
    for keyword, canonical in _KEYWORD_TO_CANONICAL:
        if keyword in lowered:
            return canonical
    return "UNKNOWN"


@dataclass(frozen=True)
class HardNegativeRecord:
    negative_id: str

    source_stage: str
    source_run: str
    source_sample_id: str | None

    prompt: str

    image_path: str | None

    failure_type: str  # canonical
    original_failure_type: str | None = None

    baseline_bbox: tuple[float, float, float, float] | None = None
    selected_bbox: tuple[float, float, float, float] | None = None
    ground_truth_bbox: tuple[float, float, float, float] | None = None

    baseline_iou: float | None = None
    selected_iou: float | None = None

    num_candidates: int | None = None

    notes: str | None = None

    observed_in: tuple[str, ...] = field(default_factory=tuple)

    schema_version: str = DATASET_SCHEMA_VERSION


def dedup_key(*, dataset: str, image_id: str, prompt: str, target: str) -> str:
    """Deterministic key identifying "the same underlying failure."

    Two records with the same key are the same real-world failure observed
    by (possibly) different experiments -- they should be merged into one
    HardNegativeRecord with multiple `observed_in` entries, not stored as
    unrelated duplicates.
    """
    return "|".join([dataset.strip().lower(), str(image_id).strip(), prompt.strip().lower(), str(target).strip().lower()])


def merge_observations(existing: HardNegativeRecord, new_stage: str) -> HardNegativeRecord:
    """Add `new_stage` to an existing record's provenance if not already present."""
    if new_stage in existing.observed_in:
        return existing
    return replace(existing, observed_in=(*existing.observed_in, new_stage))


# ---------------------------------------------------------------------------
# Discovery and normalization: understands the *different* failure-log
# formats each project stage happens to use (see the stage-key table in the
# module docstring) and maps all of them into HardNegativeRecord.
# ---------------------------------------------------------------------------


def _load_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _safe_float(value: str | None) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def _parse_bbox_str(value: str | None) -> tuple[float, float, float, float] | None:
    """Parses either "[x1, y1, x2, y2]" or "x1, y1, x2, y2" style strings."""
    if not value:
        return None
    try:
        cleaned = value.strip().strip("[]")
        parts = [float(v.strip()) for v in cleaned.split(",")]
        return tuple(parts) if len(parts) == 4 else None
    except ValueError:
        return None


def discover_experiment_dirs(outputs_root: Path) -> dict[str, list[Path]]:
    """Finds every known failure-log source under `outputs_root`, without
    assuming every run directory has the same files."""
    found: dict[str, list[Path]] = {
        "day2_failure_analysis": [],
        "day3_regressions": [],
        "day4_session_log": [],
        "day4_75_failures": [],
    }

    grounding_root = outputs_root / "grounding"
    if grounding_root.is_dir():
        for run_dir in sorted(p for p in grounding_root.iterdir() if p.is_dir()):
            if (run_dir / "failure_analysis.csv").is_file():
                found["day2_failure_analysis"].append(run_dir)
            if (run_dir / "regressions.csv").is_file() or (run_dir / "regressions_v2.csv").is_file():
                found["day3_regressions"].append(run_dir)

    live_grounding_root = outputs_root / "live_grounding"
    if live_grounding_root.is_dir():
        for session_dir in sorted(p for p in live_grounding_root.iterdir() if p.is_dir()):
            if (session_dir / "session_log.csv").is_file():
                found["day4_session_log"].append(session_dir)

    live_tracking_root = outputs_root / "live_tracking"
    if live_tracking_root.is_dir():
        for session_dir in sorted(p for p in live_tracking_root.iterdir() if p.is_dir()):
            if (session_dir / "failures.csv").is_file():
                found["day4_75_failures"].append(session_dir)

    return found


def from_day2_failure_analysis(run_dir: Path) -> list[HardNegativeRecord]:
    from data.promotion import make_stable_id

    records = []
    for row in _load_csv(run_dir / "failure_analysis.csv"):
        original = row.get("failure_category")
        records.append(
            HardNegativeRecord(
                negative_id=make_stable_id("neg", "day_2", run_dir.name, row["image_id"], row["expression"]),
                source_stage="day_2",
                source_run=run_dir.name,
                source_sample_id=row.get("image_id"),
                prompt=row["expression"],
                image_path=None,
                failure_type=canonicalize_failure_type(original),
                original_failure_type=original or None,
                selected_iou=_safe_float(row.get("iou")),
                notes=row.get("notes"),
                observed_in=("day_2",),
            )
        )
    return records


def from_day3_regressions(run_dir: Path) -> list[HardNegativeRecord]:
    from data.promotion import make_stable_id

    filename = "regressions_v2.csv" if (run_dir / "regressions_v2.csv").is_file() else "regressions.csv"
    stage = "day_3_75" if filename == "regressions_v2.csv" else "day_3_5"
    records = []
    for row in _load_csv(run_dir / filename):
        original = row.get("failure_reason") or None
        records.append(
            HardNegativeRecord(
                negative_id=make_stable_id("neg", stage, run_dir.name, row["image_id"], row["expression"]),
                source_stage=stage,
                source_run=run_dir.name,
                source_sample_id=row.get("image_id"),
                prompt=row["expression"],
                image_path=None,
                failure_type=canonicalize_failure_type(original),
                original_failure_type=original,
                baseline_bbox=_parse_bbox_str(row.get("baseline_candidate")),
                selected_bbox=_parse_bbox_str(row.get("reranked_candidate")),
                baseline_iou=_safe_float(row.get("baseline_iou")),
                selected_iou=_safe_float(row.get("reranked_iou")),
                notes=row.get("parsed_constraints"),
                observed_in=(stage,),
            )
        )
    return records


def from_day4_session_log(session_dir: Path) -> list[HardNegativeRecord]:
    from data.promotion import make_stable_id

    records = []
    for i, row in enumerate(_load_csv(session_dir / "session_log.csv")):
        if row.get("outcome") != "FAILURE":
            continue
        original = row.get("failure_type") or None
        num_candidates = row.get("num_candidates")
        records.append(
            HardNegativeRecord(
                negative_id=make_stable_id("neg", "day_4", session_dir.name, i, row["prompt"]),
                source_stage="day_4",
                source_run=session_dir.name,
                source_sample_id=str(i),
                prompt=row["prompt"],
                image_path=None,
                failure_type=canonicalize_failure_type(original),
                original_failure_type=original,
                selected_bbox=_parse_bbox_str(row.get("selected_bbox")),
                num_candidates=int(num_candidates) if num_candidates not in (None, "") else None,
                observed_in=("day_4",),
            )
        )
    return records


def from_day4_75_failures(session_dir: Path) -> list[HardNegativeRecord]:
    from data.promotion import make_stable_id

    records = []
    for i, row in enumerate(_load_csv(session_dir / "failures.csv")):
        if row.get("outcome") != "FAILURE":
            continue
        original = row.get("failure_type") or None
        records.append(
            HardNegativeRecord(
                negative_id=make_stable_id("neg", "day_4_75", session_dir.name, i, row["prompt"]),
                source_stage="day_4_75",
                source_run=session_dir.name,
                source_sample_id=row.get("target_id"),
                prompt=row["prompt"],
                image_path=None,
                failure_type=canonicalize_failure_type(original),
                original_failure_type=original,
                selected_bbox=_parse_bbox_str(row.get("bbox")),
                observed_in=("day_4_75",),
            )
        )
    return records


_LOADERS = {
    "day2_failure_analysis": from_day2_failure_analysis,
    "day3_regressions": from_day3_regressions,
    "day4_session_log": from_day4_session_log,
    "day4_75_failures": from_day4_75_failures,
}


def _source_dedup_dataset(record: HardNegativeRecord) -> str:
    """RefCOCO-sourced negatives share a dataset key so the same
    (image, expression) failure observed by different stages merges into
    one record; live-session negatives never collide across independent runs."""
    if record.source_stage in ("day_2", "day_3_5", "day_3_75"):
        return "refcoco"
    return f"{record.source_stage}:{record.source_run}"


def aggregate_failures(outputs_root: Path) -> list[HardNegativeRecord]:
    """Discover every known failure-log source under `outputs_root`,
    normalize into HardNegativeRecord, and deduplicate/merge provenance
    for the same underlying failure observed by more than one stage."""
    discovered = discover_experiment_dirs(outputs_root)

    all_records: list[HardNegativeRecord] = []
    for source_type in ("day2_failure_analysis", "day3_regressions", "day4_session_log", "day4_75_failures"):
        for run_dir in discovered[source_type]:
            all_records.extend(_LOADERS[source_type](run_dir))

    merged: dict[str, HardNegativeRecord] = {}
    for record in all_records:
        key = dedup_key(
            dataset=_source_dedup_dataset(record),
            image_id=record.source_sample_id or "",
            prompt=record.prompt,
            target=record.prompt,
        )
        if key in merged:
            merged[key] = merge_observations(merged[key], record.source_stage)
        else:
            merged[key] = record

    return list(merged.values())


NEGATIVE_FIELDS = [
    "negative_id", "source_stage", "source_run", "source_sample_id", "prompt", "image_path",
    "failure_type", "original_failure_type", "baseline_bbox", "selected_bbox", "ground_truth_bbox",
    "baseline_iou", "selected_iou", "num_candidates", "notes", "observed_in", "schema_version",
]


def _fmt_bbox(bbox: tuple[float, ...] | None) -> str:
    return "[" + ", ".join(str(v) for v in bbox) + "]" if bbox else ""


def negative_to_row(record: HardNegativeRecord) -> dict:
    return {
        "negative_id": record.negative_id,
        "source_stage": record.source_stage,
        "source_run": record.source_run,
        "source_sample_id": record.source_sample_id,
        "prompt": record.prompt,
        "image_path": record.image_path,
        "failure_type": record.failure_type,
        "original_failure_type": record.original_failure_type,
        "baseline_bbox": _fmt_bbox(record.baseline_bbox),
        "selected_bbox": _fmt_bbox(record.selected_bbox),
        "ground_truth_bbox": _fmt_bbox(record.ground_truth_bbox),
        "baseline_iou": record.baseline_iou,
        "selected_iou": record.selected_iou,
        "num_candidates": record.num_candidates,
        "notes": record.notes,
        "observed_in": ",".join(record.observed_in),
        "schema_version": record.schema_version,
    }


def write_negatives_csv(path: Path, records: list[HardNegativeRecord]) -> int:
    """Aggregation re-scans all of outputs/ each run and recomputes the full
    merged set from scratch (unlike promote_session.py's incremental,
    per-session appends) -- so this overwrites the file wholesale. Re-running
    with unchanged source logs produces an identical file, which is the
    idempotency guarantee that matters here."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=NEGATIVE_FIELDS)
        writer.writeheader()
        writer.writerows(negative_to_row(r) for r in records)
    return len(records)
