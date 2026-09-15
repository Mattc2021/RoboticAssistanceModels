import csv
from pathlib import Path

from data.hard_negatives import (
    aggregate_failures,
    canonicalize_failure_type,
    dedup_key,
    discover_experiment_dirs,
)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# --- canonicalization -------------------------------------------------------


def test_canonicalize_exact_labels():
    assert canonicalize_failure_type("NO_DETECTION") == "NO_DETECTION"
    assert canonicalize_failure_type("WRONG_INSTANCE") == "WRONG_INSTANCE"
    assert canonicalize_failure_type("FLICKER") == "TRACKING_LOSS"


def test_canonicalize_free_text_day2_categories():
    assert canonicalize_failure_type("no detection") == "NO_DETECTION"
    assert canonicalize_failure_type("wrong object instance") == "WRONG_INSTANCE"
    assert canonicalize_failure_type("spatial-relation confusion") == "SPATIAL_FAILURE"
    assert canonicalize_failure_type("color confusion") == "ATTRIBUTE_FAILURE"


def test_canonicalize_free_text_day375_sentences():
    assert canonicalize_failure_type("incorrect category filtering: a dog won") == "WRONG_CATEGORY"
    assert canonicalize_failure_type('incorrect geometry assumption: "middle" is wrong') == "SPATIAL_FAILURE"
    assert canonicalize_failure_type('vocabulary gap: "rt" not recognized') == "PARTIAL_PARSE"


def test_canonicalize_unknown_stays_unknown():
    assert canonicalize_failure_type(None) == "UNKNOWN"
    assert canonicalize_failure_type("") == "UNKNOWN"
    assert canonicalize_failure_type("some never-seen-before string") == "UNKNOWN"


def test_dedup_key_deterministic_and_case_insensitive():
    a = dedup_key(dataset="refcoco", image_id="123", prompt="the Goat", target="the Goat")
    b = dedup_key(dataset="RefCOCO", image_id="123", prompt="the goat", target="the goat")
    assert a == b


# --- discovery + aggregation --------------------------------------------------

REGRESSION_FIELDS = [
    "image_id", "expression", "baseline_iou", "reranked_iou", "iou_delta",
    "baseline_candidate", "reranked_candidate", "parsed_constraints",
    "baseline_confidence", "reranked_confidence", "spatial_score", "failure_reason",
]


def test_discover_experiment_dirs_finds_regressions(tmp_path):
    run_dir = tmp_path / "grounding" / "run_a"
    _write_csv(run_dir / "regressions.csv", REGRESSION_FIELDS, [])
    discovered = discover_experiment_dirs(tmp_path)
    assert run_dir in discovered["day3_regressions"]


def test_discover_experiment_dirs_empty_when_nothing_present(tmp_path):
    discovered = discover_experiment_dirs(tmp_path)
    assert all(len(v) == 0 for v in discovered.values())


def test_same_refcoco_failure_in_day35_and_day375_merges_to_one_record(tmp_path):
    """The exact scenario Day 5 section 18 describes: the same (image,
    expression) failure observed by two stages must merge into one
    canonical record with both stages recorded as provenance."""
    day35_dir = tmp_path / "grounding" / "refcoco_val_full_spatial_reranker_20260911_021347"
    day375_dir = tmp_path / "grounding" / "refcoco_val_full_spatial_reranker_v2_20260911_032810"

    row = {
        "image_id": "391229", "expression": "the goat on the right",
        "baseline_iou": "0.96", "reranked_iou": "0.0", "iou_delta": "-0.96",
        "baseline_candidate": "[1,2,3,4]", "reranked_candidate": "[5,6,7,8]",
        "parsed_constraints": "h=right", "baseline_confidence": "0.34", "reranked_confidence": "0.36",
        "spatial_score": "", "failure_reason": "incorrect category filtering: a dog won",
    }
    _write_csv(day35_dir / "regressions.csv", REGRESSION_FIELDS, [row])
    _write_csv(day375_dir / "regressions_v2.csv", REGRESSION_FIELDS, [row])

    records = aggregate_failures(tmp_path)

    assert len(records) == 1
    record = records[0]
    assert set(record.observed_in) == {"day_3_5", "day_3_75"}
    assert record.failure_type == "WRONG_CATEGORY"
    assert record.prompt == "the goat on the right"


def test_different_refcoco_images_do_not_merge(tmp_path):
    day35_dir = tmp_path / "grounding" / "run_35"
    row_a = {f: "" for f in REGRESSION_FIELDS}
    row_a.update({"image_id": "1", "expression": "left dog", "failure_reason": ""})
    row_b = {f: "" for f in REGRESSION_FIELDS}
    row_b.update({"image_id": "2", "expression": "right cat", "failure_reason": ""})
    _write_csv(day35_dir / "regressions.csv", REGRESSION_FIELDS, [row_a, row_b])

    records = aggregate_failures(tmp_path)
    assert len(records) == 2


def test_day4_only_promotes_failure_outcomes(tmp_path):
    session_dir = tmp_path / "live_grounding" / "session_x"
    fields = ["timestamp", "prompt", "num_candidates", "selected_bbox", "outcome", "failure_type", "num_competing_objects"]
    _write_csv(
        session_dir / "session_log.csv", fields,
        [
            {"timestamp": "t1", "prompt": "a", "num_candidates": "1", "selected_bbox": "", "outcome": "SUCCESS", "failure_type": "", "num_competing_objects": ""},
            {"timestamp": "t2", "prompt": "b", "num_candidates": "0", "selected_bbox": "", "outcome": "FAILURE", "failure_type": "NO_DETECTION", "num_competing_objects": ""},
        ],
    )
    records = aggregate_failures(tmp_path)
    assert len(records) == 1
    assert records[0].prompt == "b"
    assert records[0].failure_type == "NO_DETECTION"
