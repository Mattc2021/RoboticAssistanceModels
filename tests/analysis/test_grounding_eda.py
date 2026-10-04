import json
import pickle
from pathlib import Path

from analysis.grounding_eda import (
    bbox_size_stats,
    category_distribution,
    discover_evaluation_runs,
    expression_length_stats,
    load_refcoco_language_corpus,
    load_run_ious,
    load_run_metrics,
    plot_category_bar,
    plot_expression_length_histogram,
    plot_iou_distribution,
    split_sizes,
)


def _build_tiny_refcoco(root: Path) -> Path:
    """A minimal refer-toolkit-shaped fixture: one category, two refs each
    with a couple of sentences, mirroring instances.json + refs(unc).p."""
    dataset_dir = root / "refcoco"
    dataset_dir.mkdir(parents=True)
    instances = {
        "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "dog"}],
        "annotations": [
            {"id": 100, "bbox": [10.0, 10.0, 20.0, 30.0], "category_id": 1, "image_id": 1},
            {"id": 101, "bbox": [0.0, 0.0, 5.0, 5.0], "category_id": 2, "image_id": 2},
        ],
        "images": [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "b.jpg"}],
    }
    (dataset_dir / "instances.json").write_text(json.dumps(instances), encoding="utf-8")

    refs = [
        {"ann_id": 100, "image_id": 1, "category_id": 1, "split": "val",
         "sentences": [{"raw": "the man on the left"}, {"raw": "person"}]},
        {"ann_id": 101, "image_id": 2, "category_id": 2, "split": "train",
         "sentences": [{"raw": "a small dog"}]},
    ]
    with (dataset_dir / "refs(unc).p").open("wb") as f:
        pickle.dump(refs, f)
    return root


# --- missing files / empty dataset ----------------------------------------------


def test_load_refcoco_language_corpus_missing_dir_reports_unavailable(tmp_path):
    result = load_refcoco_language_corpus("refcoco", refcoco_dir=tmp_path / "does_not_exist")
    assert result["available"] is False
    assert "reason" in result


def test_load_refcoco_language_corpus_unknown_dataset_name(tmp_path):
    result = load_refcoco_language_corpus("not_a_real_dataset", refcoco_dir=tmp_path)
    assert result["available"] is False


def test_discover_evaluation_runs_empty_dir_returns_empty(tmp_path):
    assert discover_evaluation_runs(tmp_path) == {}


def test_discover_evaluation_runs_missing_dir_returns_empty(tmp_path):
    assert discover_evaluation_runs(tmp_path / "does_not_exist") == {}


def test_discover_evaluation_runs_skips_dir_without_metrics_json(tmp_path):
    (tmp_path / "refcoco_val_n100_incomplete").mkdir(parents=True)
    assert discover_evaluation_runs(tmp_path) == {}


def test_load_run_metrics_missing_file_returns_none(tmp_path):
    assert load_run_metrics(tmp_path / "does_not_exist") is None


def test_load_run_ious_missing_file_returns_empty_list(tmp_path):
    assert load_run_ious(tmp_path / "does_not_exist") == []


# --- real small corpus: length/category/bbox/split stats ------------------------


def test_expression_length_and_split_and_category_stats(tmp_path):
    root = _build_tiny_refcoco(tmp_path)
    corpus = load_refcoco_language_corpus("refcoco", refcoco_dir=root)
    assert corpus["available"] is True
    records = corpus["records"]
    assert len(records) == 3  # 2 sentences for ref1 + 1 for ref2

    length_stats = expression_length_stats(records)
    assert length_stats["count"] == 3

    sizes = split_sizes(records)
    assert sizes == {"val": 2, "train": 1}

    bbox_stats = bbox_size_stats(records)
    assert bbox_stats["count"] == 3  # every record inherits its ref's bbox area

    categories = category_distribution(records)
    assert ("person", 2) in categories
    assert ("dog", 1) in categories


# --- plot generation from a tiny fixture ----------------------------------------


def test_plot_expression_length_histogram_from_tiny_fixture(tmp_path):
    root = _build_tiny_refcoco(tmp_path)
    corpus = load_refcoco_language_corpus("refcoco", refcoco_dir=root)
    out = tmp_path / "plot.png"
    plot_expression_length_histogram(corpus["records"], "refcoco", out)
    assert out.is_file()


def test_plot_category_bar_from_tiny_fixture(tmp_path):
    root = _build_tiny_refcoco(tmp_path)
    corpus = load_refcoco_language_corpus("refcoco", refcoco_dir=root)
    dist = category_distribution(corpus["records"])
    out = tmp_path / "plot.png"
    plot_category_bar(dist, "refcoco", out)
    assert out.is_file()


def test_plot_iou_distribution_from_tiny_fixture(tmp_path):
    out = tmp_path / "plot.png"
    plot_iou_distribution([0.1, 0.5, 0.9, 0.3], "fixture-run", out)
    assert out.is_file()


# --- EDA must never mutate its inputs --------------------------------------------


def test_load_refcoco_language_corpus_does_not_modify_source_files(tmp_path):
    root = _build_tiny_refcoco(tmp_path)
    instances_path = root / "refcoco" / "instances.json"
    refs_path = root / "refcoco" / "refs(unc).p"
    before_instances = instances_path.read_bytes()
    before_refs = refs_path.read_bytes()

    load_refcoco_language_corpus("refcoco", refcoco_dir=root)

    assert instances_path.read_bytes() == before_instances
    assert refs_path.read_bytes() == before_refs
