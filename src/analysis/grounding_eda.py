"""EDA for the RefCOCO/RefCOCO+/RefCOCOg grounding data and existing
Grounding DINO evaluation outputs (the baseline and reranker runs under
`outputs/grounding/`).

Language-corpus statistics are read directly from the raw refer-toolkit
files (`refs(<partition>).p` + `instances.json`) -- the same files
`src/data/refcoco.py` reads -- rather than through `GroundingSample`
(which doesn't expose category_id), and never through any code path that
could write back into `datasets/raw/`. Evaluation-run statistics are read
from each run directory's own `metrics.json`/`predictions.csv`; failure
categories reuse `data.hard_negatives.aggregate_failures` (the shared
cross-stage canonicalization, read-only) rather than re-deriving a second
taxonomy.
"""
from __future__ import annotations

import json
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt

from analysis.common import apply_readable_axes, descriptive_stats, save_fig

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFCOCO_DIR = REPO_ROOT / "datasets" / "raw" / "refcoco"
DEFAULT_OUTPUTS_GROUNDING_DIR = REPO_ROOT / "outputs" / "grounding"

_DATASET_CONFIGS = {
    "refcoco": ("refcoco", "unc"),
    "refcoco+": ("refcoco+", "unc"),
    "refcocog": ("refcocog", "umd"),
}

_WORD_RE = re.compile(r"[a-z0-9']+")


def load_refcoco_language_corpus(dataset_name: str, *, refcoco_dir: Optional[Path] = None) -> dict:
    """Reads refs(<partition>).p + instances.json directly (read-only, same
    files src/data/refcoco.py reads) and returns one record per referring
    expression: expression text, word_count, category_name, bbox width/
    height/area, split. Returns {"available": False, "reason": ...} rather
    than raising if the source files aren't present -- a missing manually-
    downloaded dataset is expected, not a bug."""
    refcoco_dir = Path(refcoco_dir) if refcoco_dir else DEFAULT_REFCOCO_DIR
    if dataset_name not in _DATASET_CONFIGS:
        return {"available": False, "reason": f"unknown dataset {dataset_name!r}"}
    subfolder, partition = _DATASET_CONFIGS[dataset_name]
    dataset_dir = refcoco_dir / subfolder
    instances_path = dataset_dir / "instances.json"
    refs_path = dataset_dir / f"refs({partition}).p"
    if not instances_path.is_file() or not refs_path.is_file():
        return {"available": False, "reason": f"missing {instances_path} or {refs_path}"}

    with instances_path.open("r", encoding="utf-8") as f:
        instances = json.load(f)
    with refs_path.open("rb") as f:
        refs = pickle.load(f)

    categories_by_id = {c["id"]: c["name"] for c in instances["categories"]}
    anns_by_id = {a["id"]: a for a in instances["annotations"]}

    records = []
    for ref in refs:
        ann = anns_by_id.get(ref["ann_id"])
        bbox_w, bbox_h, bbox_area = (None, None, None)
        if ann is not None:
            _, _, bbox_w, bbox_h = ann["bbox"]
            bbox_area = bbox_w * bbox_h
        category_name = categories_by_id.get(ref.get("category_id"))
        for sentence in ref["sentences"]:
            expression = sentence["raw"]
            records.append({
                "expression": expression,
                "word_count": len(_WORD_RE.findall(expression.lower())),
                "category_name": category_name,
                "bbox_width": bbox_w,
                "bbox_height": bbox_h,
                "bbox_area": bbox_area,
                "split": ref["split"],
            })
    return {"available": True, "dataset_name": dataset_name, "records": records}


def expression_length_stats(records: list[dict]) -> dict:
    return descriptive_stats([r["word_count"] for r in records])


def split_sizes(records: list[dict]) -> dict:
    return dict(Counter(r["split"] for r in records))


def bbox_size_stats(records: list[dict]) -> dict:
    areas = [r["bbox_area"] for r in records if r["bbox_area"] is not None]
    return descriptive_stats(areas)


def category_distribution(records: list[dict], top_n: int = 15) -> list[tuple[str, int]]:
    counts = Counter(r["category_name"] for r in records if r["category_name"] is not None)
    return counts.most_common(top_n)


def plot_expression_length_histogram(records: list[dict], dataset_name: str, output_path: Path) -> None:
    word_counts = [r["word_count"] for r in records]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(word_counts, bins=range(0, max(word_counts, default=1) + 2), edgecolor="black", align="left")
    apply_readable_axes(ax, title=f"{dataset_name}: referring-expression length", xlabel="Words per expression", ylabel="Number of expressions")
    save_fig(fig, output_path)


def plot_category_bar(distribution: list[tuple[str, int]], dataset_name: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    names = [d[0] for d in distribution][::-1]
    counts = [d[1] for d in distribution][::-1]
    ax.barh(names, counts, color="#4C72B0")
    apply_readable_axes(ax, title=f"{dataset_name}: top target categories", xlabel="Number of referring expressions", ylabel="COCO category")
    save_fig(fig, output_path)


def spatial_language_frequency(records: list[dict]) -> dict:
    """Classifies each expression with the already-stable, read-only
    src/grounding/expression_parser.py (parse_expression/classify_expression)
    -- never re-derives spatial-vocabulary logic here."""
    from grounding.expression_parser import classify_expression, parse_expression

    counts = Counter()
    for r in records:
        constraints = parse_expression(r["expression"])
        status = classify_expression(r["expression"], constraints)
        counts[status.value] += 1
    total = sum(counts.values())
    return {"counts": dict(counts), "total": total,
            "spatial_or_ordinal_fraction": (counts.get("SPATIAL", 0) + counts.get("ORDINAL", 0)) / total if total else None}


# --- existing evaluation outputs ---------------------------------------------


def discover_evaluation_runs(outputs_grounding_dir: Optional[Path] = None) -> dict[str, Path]:
    """Classifies run directories under outputs/grounding/ by naming
    convention into the handful of runs this project's days actually
    produced. A run dir with no metrics.json (e.g. an empty/incomplete
    run) is skipped, not fabricated."""
    outputs_grounding_dir = Path(outputs_grounding_dir) if outputs_grounding_dir else DEFAULT_OUTPUTS_GROUNDING_DIR
    if not outputs_grounding_dir.is_dir():
        return {}
    runs: dict[str, Path] = {}
    for d in sorted(outputs_grounding_dir.iterdir()):
        if not d.is_dir() or not (d / "metrics.json").is_file():
            continue
        name = d.name
        if "full" in name and "v2" in name:
            runs["day3_75_full_v2"] = d
        elif "full" in name and "spatial_reranker" in name:
            runs["day3_5_full_reranker"] = d
        elif "spatial_reranker" in name and "n100" in name:
            runs["day3_n100_reranker"] = d
        elif "n100" in name and "refcocog" in name:
            runs["day2_n100_refcocog"] = d
        elif "n100" in name and "refcoco+" in name:
            runs["day2_n100_refcoco_plus"] = d
        elif "n100" in name:
            runs["day2_n100_refcoco"] = d
    return runs


def load_run_metrics(run_dir: Path) -> Optional[dict]:
    path = Path(run_dir) / "metrics.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_run_ious(run_dir: Path) -> list[float]:
    import csv

    path = Path(run_dir) / "predictions.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return [float(row["top1_iou"]) for row in csv.DictReader(f) if row.get("top1_iou")]


def plot_iou_distribution(ious: list[float], run_label: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(ious, bins=20, range=(0, 1), edgecolor="black", color="#55A868")
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1, label="IoU = 0.50")
    ax.axvline(0.75, color="red", linestyle="--", linewidth=1, label="IoU = 0.75")
    apply_readable_axes(ax, title=f"{run_label}: top-1 IoU distribution", xlabel="IoU", ylabel="Number of samples")
    ax.legend()
    save_fig(fig, output_path)


def plot_failure_categories(failure_type_counts: dict[str, int], output_path: Path) -> None:
    items = sorted(failure_type_counts.items(), key=lambda kv: -kv[1])
    fig, ax = plt.subplots(figsize=(9, 6))
    names = [k for k, _ in items][::-1]
    counts = [v for _, v in items][::-1]
    ax.barh(names, counts, color="#C44E52")
    apply_readable_axes(ax, title="Canonical failure categories (deduplicated across stages)", xlabel="Number of hard negatives", ylabel="Failure category")
    save_fig(fig, output_path)


def plot_model_comparison(metrics: dict, run_label: str, output_path: Path) -> None:
    """Uses the baseline_*/reranked_* fields a full-split run's own
    metrics.json already carries (full-split runs compute both in one pass) --
    never recomputes model inference."""
    labels = ["Recall@0.50", "Recall@0.75", "Mean IoU", "Wrong-instance count"]
    baseline = [metrics.get("baseline_recall_at_50"), metrics.get("baseline_recall_at_75"),
                metrics.get("baseline_mean_top1_iou"), metrics.get("baseline_wrong_instance_failure_count")]
    reranked = [metrics.get("reranked_recall_at_50"), metrics.get("reranked_recall_at_75"),
                metrics.get("reranked_mean_top1_iou"), metrics.get("reranked_wrong_instance_failure_count")]
    if any(v is None for v in baseline + reranked):
        raise ValueError(f"{run_label}: metrics.json is missing baseline_*/reranked_* fields needed for this comparison")

    # Wrong-instance count is on a different scale (counts, not [0,1]
    # rates) -- plot it on a secondary axis rather than implying it's
    # comparable to the rate metrics.
    fig, ax1 = plt.subplots(figsize=(9, 5))
    x = range(3)
    width = 0.35
    ax1.bar([i - width / 2 for i in x], baseline[:3], width, label="baseline", color="#8C8C8C")
    ax1.bar([i + width / 2 for i in x], reranked[:3], width, label="reranked", color="#4C72B0")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels[:3])
    apply_readable_axes(ax1, title=f"{run_label}: baseline vs. reranked", xlabel="Metric", ylabel="Rate / IoU")
    ax1.set_ylim(0, 1)

    ax2 = ax1.twinx()
    ax2.bar([3 - width / 2], [baseline[3]], width, color="#8C8C8C")
    ax2.bar([3 + width / 2], [reranked[3]], width, color="#4C72B0")
    ax2.set_ylabel("Wrong-instance count")
    ax1.set_xlim(-0.6, 3.6)
    ax1.set_xticks(list(x) + [3])
    ax1.set_xticklabels(labels)
    ax1.legend(loc="upper left")
    save_fig(fig, output_path)
