"""Action-balance analysis for a physical SmolVLA LeRobot dataset: are poor
turning/stopping results explained by dataset imbalance, or something
deeper in the model/action pipeline?

    python scripts/analyze_vla_action_distribution.py \\
        --dataset-root datasets/custom/vla/lerobot/full_episode_v1_success \\
        --splits datasets/custom/vla/splits/full_episode_v1_success.yaml \\
        --repo-id rover/full_episode_v1_success

Analysis/observability only: never touches training, evaluation, dataset
contents, split manifests, or checkpoints. Reads the action one frame at a
time from the already-written LeRobot dataset -- it never rebalances,
oversamples, or rewrites anything.

Action semantics come from rover_dataset_metadata.yaml, never inferred from
vector width. Only schema 1.0/3.0's body-space action
([linear_velocity_mps, angular_velocity_radps]) is supported -- schema
2.0's per-wheel action is a different physical quantity and is rejected
with a clear error rather than mislabeled as linear/angular.

Angular sign convention (confirmed, not guessed -- see ANGULAR_CONVENTION_SOURCES
below): positive angular_velocity_radps = counterclockwise = left turn;
negative = clockwise = right turn.
"""
from __future__ import annotations

import argparse
import statistics
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis.common import descriptive_stats, ensure_dir, write_csv_table, write_json
from analysis.vla_action_distribution import (
    ANGULAR_CONVENTION_SOURCES,
    LEFT_TURN_LABEL,
    RIGHT_TURN_LABEL,
    SUPPORTED_ACTION_FIELDS,
    Thresholds,
    UnsupportedActionSchemaError,
    classify_angular,
    classify_linear,
    directional_ratio,
    episode_id_for_index,
    load_action_frames_raw,
    validate_action_schema,
)
from vla.lerobot_writer import read_dataset_metadata, read_provenance
from vla.training import episode_indices_for_split

SPLIT_NAMES = ("train", "validation", "test")

DEFAULT_OUTPUT_ROOT = ROOT / "outputs" / "vla" / "analysis" / "action_distribution"


# --- split discovery (empty/absent split handling) ------------------------------


def discover_split_episode_indices(dataset_root: Path, splits_path: Path) -> dict[str, list[int]]:
    """{split_name: [episode_index, ...]}. A split name absent from the
    manifest is reported as empty, not an error -- but an episode_id that
    IS listed and genuinely missing from the dataset's provenance still
    raises (a real data-integrity problem, never silently swallowed)."""
    manifest = yaml.safe_load(Path(splits_path).read_text(encoding="utf-8")) or {}
    result: dict[str, list[int]] = {}
    for split in SPLIT_NAMES:
        if split not in manifest:
            result[split] = []
            continue
        result[split] = episode_indices_for_split(dataset_root, splits_path, split)
    return result


# --- frame-level extraction -----------------------------------------------------


def load_action_frames(dataset_root: Path, repo_id: str, splits_path: Path, provenance: dict,
                       thresholds: Thresholds = Thresholds()) -> list[dict]:
    """One dict per frame: split, episode_index, episode_id, the two raw
    action values, and their classification. A frame whose episode isn't
    referenced by any split is excluded, never assigned a split by
    guessing; frames are never split individually -- only whichever split
    their own episode belongs to in the manifest."""
    split_by_index: dict[int, str] = {}
    for split, indices in discover_split_episode_indices(dataset_root, splits_path).items():
        for idx in indices:
            split_by_index[idx] = split

    frames: list[dict] = []
    for raw_frame in load_action_frames_raw(dataset_root, repo_id, thresholds):
        ep_idx = raw_frame["episode_index"]
        split = split_by_index.get(ep_idx)
        if split is None:
            continue
        frames.append({
            **raw_frame, "split": split, "episode_id": episode_id_for_index(provenance, ep_idx),
        })
    return frames


# --- aggregation ----------------------------------------------------------------


def per_episode_stats(frames: list[dict]) -> list[dict]:
    from collections import defaultdict

    by_episode: dict[tuple, list[dict]] = defaultdict(list)
    for f in frames:
        by_episode[(f["split"], f["episode_index"], f["episode_id"])].append(f)

    rows = []
    for (split, episode_index, episode_id), fs in sorted(by_episode.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        linear_vals = [f["linear_velocity_mps"] for f in fs]
        angular_vals = [f["angular_velocity_radps"] for f in fs]
        rows.append({
            "split": split, "episode_index": episode_index, "episode_id": episode_id,
            "frame_count": len(fs),
            "reverse_count": sum(1 for f in fs if f["linear_class"] == "reverse"),
            "stop_count": sum(1 for f in fs if f["linear_class"] == "stop"),
            "forward_count": sum(1 for f in fs if f["linear_class"] == "forward"),
            "negative_turn_count": sum(1 for f in fs if f["angular_class"] == "negative"),
            "straight_turn_count": sum(1 for f in fs if f["angular_class"] == "straight"),
            "positive_turn_count": sum(1 for f in fs if f["angular_class"] == "positive"),
            "mean_linear_velocity": statistics.mean(linear_vals),
            "mean_angular_velocity": statistics.mean(angular_vals),
            "std_linear_velocity": statistics.pstdev(linear_vals) if len(linear_vals) > 1 else 0.0,
            "std_angular_velocity": statistics.pstdev(angular_vals) if len(angular_vals) > 1 else 0.0,
        })
    return rows


def _pct(count: int, total: int) -> Optional[float]:
    return (100.0 * count / total) if total else None


def split_stats(frames: list[dict]) -> dict:
    """Aggregate linear/angular statistics over exactly the given frames --
    callers pass a per-split subset, or the whole list for the overall
    dataset. Returns Nones (never fabricated zeros) when there are no
    frames to summarize."""
    n = len(frames)
    linear_vals = [f["linear_velocity_mps"] for f in frames]
    angular_vals = [f["angular_velocity_radps"] for f in frames]

    reverse_n = sum(1 for f in frames if f["linear_class"] == "reverse")
    stop_n = sum(1 for f in frames if f["linear_class"] == "stop")
    forward_n = sum(1 for f in frames if f["linear_class"] == "forward")
    negative_n = sum(1 for f in frames if f["angular_class"] == "negative")
    straight_n = sum(1 for f in frames if f["angular_class"] == "straight")
    positive_n = sum(1 for f in frames if f["angular_class"] == "positive")

    return {
        "frame_count": n,
        "linear": {
            "reverse_count": reverse_n, "stop_count": stop_n, "forward_count": forward_n,
            "reverse_pct": _pct(reverse_n, n), "stop_pct": _pct(stop_n, n), "forward_pct": _pct(forward_n, n),
            **descriptive_stats(linear_vals),
        },
        "angular": {
            "negative_turn_count": negative_n, "straight_count": straight_n, "positive_turn_count": positive_n,
            f"{RIGHT_TURN_LABEL}_count": negative_n, f"{LEFT_TURN_LABEL}_count": positive_n,
            "negative_turn_pct": _pct(negative_n, n), "straight_pct": _pct(straight_n, n),
            "positive_turn_pct": _pct(positive_n, n),
            **descriptive_stats(angular_vals),
        },
    }


# --- imbalance diagnostics (Requirement 11) -------------------------------------


def imbalance_warnings(stats: dict, thresholds: Thresholds = Thresholds()) -> list[str]:
    """Diagnostic only -- never triggers any rebalancing/oversampling."""
    warnings: list[str] = []
    if stats["frame_count"] == 0:
        return ["no frames in this split -- cannot assess imbalance"]
    angular = stats["angular"]
    ratio = directional_ratio(angular["negative_turn_count"], angular["positive_turn_count"])
    if ratio > thresholds.strong_imbalance_ratio:
        warnings.append(
            f"STRONG angular imbalance: {LEFT_TURN_LABEL}={angular['positive_turn_count']} vs. "
            f"{RIGHT_TURN_LABEL}={angular['negative_turn_count']} (ratio={ratio:.2f}x > "
            f"{thresholds.strong_imbalance_ratio}x)"
        )
    elif ratio > thresholds.moderate_imbalance_ratio:
        warnings.append(
            f"MODERATE angular imbalance: {LEFT_TURN_LABEL}={angular['positive_turn_count']} vs. "
            f"{RIGHT_TURN_LABEL}={angular['negative_turn_count']} (ratio={ratio:.2f}x > "
            f"{thresholds.moderate_imbalance_ratio}x)"
        )
    stop_pct = stats["linear"]["stop_pct"]
    if stop_pct is not None:
        warnings.append(f"stop percentage: {stop_pct:.1f}%")
    return warnings


# --- train-vs-test comparison (Requirement 12) ----------------------------------


_COMPARISON_FIELDS = (
    ("linear", "reverse_pct", "reverse"), ("linear", "stop_pct", "stop"), ("linear", "forward_pct", "forward"),
    ("angular", "negative_turn_pct", "negative_turn"), ("angular", "straight_pct", "straight"),
    ("angular", "positive_turn_pct", "positive_turn"),
)


def compare_train_test(train_stats: dict, test_stats: dict) -> dict:
    """Absolute percentage-point differences. None (not 0.0) when either
    side has no frames to compute a percentage from -- a missing
    comparison must never look like "no difference"."""
    diffs = {}
    for group, pct_field, label in _COMPARISON_FIELDS:
        train_pct = train_stats[group][pct_field]
        test_pct = test_stats[group][pct_field]
        diffs[f"{label}_pct_point_diff"] = (
            abs(train_pct - test_pct) if train_pct is not None and test_pct is not None else None
        )
    return diffs


# --- report assembly -------------------------------------------------------------


def build_summary(frames: list[dict], dataset_metadata: dict, schema_version: str,
                  thresholds: Thresholds) -> dict:
    by_split = {split: split_stats([f for f in frames if f["split"] == split]) for split in SPLIT_NAMES}
    overall = split_stats(frames)
    warnings_by_split = {split: imbalance_warnings(stats, thresholds) for split, stats in by_split.items()}

    comparison = None
    if by_split["train"]["frame_count"] and by_split["test"]["frame_count"]:
        comparison = compare_train_test(by_split["train"], by_split["test"])

    return {
        "schema_version": schema_version,
        "action_fields": list(SUPPORTED_ACTION_FIELDS),
        "angular_convention": {
            "positive_is": LEFT_TURN_LABEL, "negative_is": RIGHT_TURN_LABEL,
            "sources": list(ANGULAR_CONVENTION_SOURCES),
        },
        "thresholds": asdict(thresholds),
        "overall": overall,
        "by_split": by_split,
        "imbalance_warnings_by_split": warnings_by_split,
        "train_vs_test_pct_point_diff": comparison,
        "dataset_metadata": dataset_metadata,
    }


def print_terminal_summary(summary: dict) -> None:
    for split in SPLIT_NAMES:
        stats = summary["by_split"][split]
        print(f"\n{split.upper()}")
        print(f"  frames: {stats['frame_count']}")
        if stats["frame_count"] == 0:
            print("  (no frames)")
            continue
        lin, ang = stats["linear"], stats["angular"]
        print("\n  linear:")
        print(f"    reverse: {lin['reverse_count']} ({lin['reverse_pct']:.1f}%)")
        print(f"    stop:    {lin['stop_count']} ({lin['stop_pct']:.1f}%)")
        print(f"    forward: {lin['forward_count']} ({lin['forward_pct']:.1f}%)")
        print("\n  angular:")
        print(f"    {RIGHT_TURN_LABEL} (negative): {ang['negative_turn_count']} ({ang['negative_turn_pct']:.1f}%)")
        print(f"    straight:               {ang['straight_count']} ({ang['straight_pct']:.1f}%)")
        print(f"    {LEFT_TURN_LABEL} (positive):  {ang['positive_turn_count']} ({ang['positive_turn_pct']:.1f}%)")
        for warning in summary["imbalance_warnings_by_split"][split]:
            print(f"    ! {warning}")

    if summary["train_vs_test_pct_point_diff"] is not None:
        print("\nTRAIN vs TEST (absolute percentage-point difference):")
        for key, value in summary["train_vs_test_pct_point_diff"].items():
            print(f"  {key}: {value:.1f}" if value is not None else f"  {key}: n/a")


# --- plots (Plotly) --------------------------------------------------------------


def _split_order_present(summary: dict) -> list[str]:
    return [s for s in SPLIT_NAMES if summary["by_split"][s]["frame_count"] > 0]


def plot_linear_distribution(summary: dict):
    import plotly.graph_objects as go

    splits = _split_order_present(summary)
    fig = go.Figure()
    for label, key in (("reverse", "reverse_count"), ("stop", "stop_count"), ("forward", "forward_count")):
        fig.add_trace(go.Bar(name=label, x=splits, y=[summary["by_split"][s]["linear"][key] for s in splits]))
    fig.update_layout(title="Linear action distribution by split", barmode="group",
                      xaxis_title="split", yaxis_title="frame count", template="plotly_white")
    return fig


def plot_angular_distribution(summary: dict):
    import plotly.graph_objects as go

    splits = _split_order_present(summary)
    fig = go.Figure()
    for label, key in ((RIGHT_TURN_LABEL, "negative_turn_count"), ("straight", "straight_count"),
                      (LEFT_TURN_LABEL, "positive_turn_count")):
        fig.add_trace(go.Bar(name=label, x=splits, y=[summary["by_split"][s]["angular"][key] for s in splits]))
    fig.update_layout(title="Angular action distribution by split", barmode="group",
                      xaxis_title="split", yaxis_title="frame count", template="plotly_white")
    return fig


def plot_linear_histogram(frames: list[dict]):
    import plotly.graph_objects as go

    fig = go.Figure()
    for split in SPLIT_NAMES:
        values = [f["linear_velocity_mps"] for f in frames if f["split"] == split]
        if values:
            fig.add_trace(go.Histogram(name=split, x=values, opacity=0.6))
    fig.update_layout(title="linear_velocity_mps histogram by split", barmode="overlay",
                      xaxis_title="linear_velocity_mps", template="plotly_white")
    return fig


def plot_angular_histogram(frames: list[dict]):
    import plotly.graph_objects as go

    fig = go.Figure()
    for split in SPLIT_NAMES:
        values = [f["angular_velocity_radps"] for f in frames if f["split"] == split]
        if values:
            fig.add_trace(go.Histogram(name=split, x=values, opacity=0.6))
    fig.update_layout(title="angular_velocity_radps histogram by split", barmode="overlay",
                      xaxis_title="angular_velocity_radps", template="plotly_white")
    return fig


def plot_per_episode_angular_balance(episode_rows: list[dict]):
    import plotly.graph_objects as go

    labels = [f"{r['split']}:{r['episode_id']}" for r in episode_rows]
    fig = go.Figure()
    for label, key in ((RIGHT_TURN_LABEL, "negative_turn_count"), ("straight", "straight_turn_count"),
                      (LEFT_TURN_LABEL, "positive_turn_count")):
        fig.add_trace(go.Bar(name=label, x=labels, y=[r[key] for r in episode_rows]))
    fig.update_layout(title="Per-episode angular balance", barmode="stack",
                      xaxis_title="episode", yaxis_title="frame count", template="plotly_white")
    return fig


def plot_per_episode_linear_balance(episode_rows: list[dict]):
    import plotly.graph_objects as go

    labels = [f"{r['split']}:{r['episode_id']}" for r in episode_rows]
    fig = go.Figure()
    for label, key in (("reverse", "reverse_count"), ("stop", "stop_count"), ("forward", "forward_count")):
        fig.add_trace(go.Bar(name=label, x=labels, y=[r[key] for r in episode_rows]))
    fig.update_layout(title="Per-episode linear balance", barmode="stack",
                      xaxis_title="episode", yaxis_title="frame count", template="plotly_white")
    return fig


PLOT_BUILDERS_FRAMES = (("linear_distribution", plot_linear_distribution), ("angular_distribution", plot_angular_distribution))
PLOT_BUILDERS_HIST = (("linear_histogram", plot_linear_histogram), ("angular_histogram", plot_angular_histogram))
PLOT_BUILDERS_EPISODE = (("per_episode_angular_balance", plot_per_episode_angular_balance),
                         ("per_episode_linear_balance", plot_per_episode_linear_balance))


def build_report_html(summary: dict, frames: list[dict], episode_rows: list[dict], output_dir: Path) -> Path:
    import plotly.io as pio

    ensure_dir(output_dir)
    sections = []
    for name, builder in PLOT_BUILDERS_FRAMES:
        fig = builder(summary)
        pio.write_html(fig, str(output_dir / f"action_distribution_{name}.html"), include_plotlyjs="cdn")
        sections.append(pio.to_html(fig, include_plotlyjs=False, full_html=False))
    for name, builder in PLOT_BUILDERS_HIST:
        fig = builder(frames)
        pio.write_html(fig, str(output_dir / f"action_distribution_{name}.html"), include_plotlyjs="cdn")
        sections.append(pio.to_html(fig, include_plotlyjs=False, full_html=False))
    for name, builder in PLOT_BUILDERS_EPISODE:
        fig = builder(episode_rows)
        pio.write_html(fig, str(output_dir / f"action_distribution_{name}.html"), include_plotlyjs="cdn")
        sections.append(pio.to_html(fig, include_plotlyjs=False, full_html=False))

    body = "\n<hr>\n".join(sections)
    html = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script>"
        "<title>Action distribution report</title></head><body>"
        f"<h1>Action distribution report</h1>{body}</body></html>"
    )
    report_path = output_dir / "action_distribution_report.html"
    report_path.write_text(html, encoding="utf-8")
    return report_path


# --- CLI --------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    try:
        dataset_metadata = read_dataset_metadata(args.dataset_root)
    except (OSError, yaml.YAMLError) as exc:
        print(f"CONFIGURATION ERROR: could not read rover_dataset_metadata.yaml under {args.dataset_root}: {exc}")
        return 2

    try:
        schema_version = validate_action_schema(dataset_metadata)
    except UnsupportedActionSchemaError as exc:
        print(f"CONFIGURATION ERROR: {exc}")
        return 2

    try:
        provenance = read_provenance(args.dataset_root)
    except (OSError, ValueError) as exc:
        print(f"CONFIGURATION ERROR: could not read rover_provenance.json under {args.dataset_root}: {exc}")
        return 2

    thresholds = Thresholds()
    try:
        frames = load_action_frames(args.dataset_root, args.repo_id, args.splits, provenance, thresholds)
    except ValueError as exc:
        print(f"CONFIGURATION ERROR: {exc}")
        return 2

    output_dir = args.output or (DEFAULT_OUTPUT_ROOT / Path(args.dataset_root).name)
    ensure_dir(output_dir)

    summary = build_summary(frames, dataset_metadata, schema_version, thresholds)
    write_json(summary, output_dir / "action_distribution_summary.json")

    episode_rows = per_episode_stats(frames)
    write_csv_table(
        episode_rows, output_dir / "action_distribution_by_episode.csv",
        fieldnames=["split", "episode_index", "episode_id", "frame_count",
                   "reverse_count", "stop_count", "forward_count",
                   "negative_turn_count", "straight_turn_count", "positive_turn_count",
                   "mean_linear_velocity", "mean_angular_velocity",
                   "std_linear_velocity", "std_angular_velocity"],
    )

    report_path = build_report_html(summary, frames, episode_rows, output_dir)

    print_terminal_summary(summary)
    print(f"\nWrote: {output_dir / 'action_distribution_summary.json'}")
    print(f"Wrote: {output_dir / 'action_distribution_by_episode.csv'}")
    print(f"Wrote: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
