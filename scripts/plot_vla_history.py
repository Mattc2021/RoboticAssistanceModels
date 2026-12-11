"""Historical training/evaluation visualization for the physical SmolVLA
experiments -- "is the policy actually improving across runs?"

    python scripts/plot_vla_history.py
    python scripts/plot_vla_history.py --current-run shoes_pilot_v1_run1

Discovers every outputs/vla/training/**/summary.json and
outputs/vla/evaluation/**/summary.json, writes a machine-readable table
(vla_run_history.csv) and an interactive Plotly HTML report
(vla_history.html) comparing them. Never modifies any historical file;
never alters training or evaluation calculations.

Association between a training run and an evaluation run is NEVER guessed
from directory ordering or timestamps. Today's scripts/evaluate_rover_vla.py
records --checkpoint/--dataset-root into its own summary.json going
forward (OfflineEvalSummary.checkpoint_dir/dataset_root); runs written
before that change have neither field. This script therefore associates a
training run and an evaluation run as the SAME experiment only when:
    1. OfflineEvalSummary.checkpoint_dir exactly matches a training run's
       recorded checkpoint_dir (the explicit, provable link), or
    2. (fallback, for older runs with no such field) their output
       directory names are EXACTLY equal.
Anything else is kept as two separate records rather than inventing a
relationship -- e.g. outputs/vla/training/approach_v1_run1 and
outputs/vla/evaluation/approach_v1_run1_test do NOT exactly match either
way and are reported separately, not merged.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_TRAINING_ROOT = ROOT / "outputs" / "vla" / "training"
DEFAULT_EVALUATION_ROOT = ROOT / "outputs" / "vla" / "evaluation"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "vla" / "analysis"

HISTORY_CSV_FIELDS = (
    "run_name", "has_training", "has_evaluation", "association",
    # training
    "training_steps", "train_episode_count", "train_frame_count",
    "initial_loss", "final_loss", "median_loss_last_10pct", "duration_s",
    "median_batch_latency_ms", "median_step_latency_ms", "median_total_step_latency_ms",
    "peak_gpu_memory_mb", "checkpoint_dir", "dataset_repo_id", "training_schema_version",
    # evaluation
    "eval_num_frames", "mae_linear_velocity", "mae_angular_velocity",
    "turn_direction_agreement", "motion_category_agreement", "stop_accuracy",
    "reverse_accuracy", "mean_action_magnitude_error", "mean_action_smoothness",
    "median_inference_latency_ms", "finite_action_rate",
    "failure_wrong_turn_direction", "failure_overshoot", "failure_fail_to_stop",
    "eval_schema_version", "eval_dataset_root",
    # ordering
    "sort_time",
)


@dataclass
class RunRecord:
    """One row of the history table. `run_name` is the training run's own
    directory name when a training run exists, else the evaluation run's
    directory name -- never a fabricated combined name."""

    run_name: str
    training: Optional[dict] = None
    training_dir: Optional[Path] = None
    evaluation: Optional[dict] = None
    evaluation_dir: Optional[Path] = None
    association: str = "none"  # "checkpoint_dir_match" | "exact_name_match" | "none"
    sort_time: float = 0.0

    @property
    def has_training(self) -> bool:
        return self.training is not None

    @property
    def has_evaluation(self) -> bool:
        return self.evaluation is not None


# --- discovery ---------------------------------------------------------------


def _load_json_or_warn(path: Path) -> Optional[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"WARNING: skipping malformed run file {path}: {exc}")
        return None
    if not isinstance(data, dict):
        print(f"WARNING: skipping {path}: expected a JSON object, got {type(data).__name__}")
        return None
    return data


def discover_training_runs(root: Path) -> dict[str, tuple[dict, Path]]:
    """run_name (the run directory's own name) -> (parsed summary.json, run_dir).
    Never raises on a bad file -- logs a warning and skips it."""
    runs: dict[str, tuple[dict, Path]] = {}
    if not root.is_dir():
        return runs
    for summary_path in sorted(root.rglob("summary.json")):
        data = _load_json_or_warn(summary_path)
        if data is None:
            continue
        run_dir = summary_path.parent
        runs[run_dir.name] = (data, run_dir)
    return runs


def discover_evaluation_runs(root: Path) -> dict[str, tuple[dict, Path]]:
    """Same shape as discover_training_runs, for outputs/vla/evaluation/."""
    runs: dict[str, tuple[dict, Path]] = {}
    if not root.is_dir():
        return runs
    for summary_path in sorted(root.rglob("summary.json")):
        data = _load_json_or_warn(summary_path)
        if data is None:
            continue
        run_dir = summary_path.parent
        runs[run_dir.name] = (data, run_dir)
    return runs


def _mtime_or_zero(path: Optional[Path]) -> float:
    if path is None:
        return 0.0
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def build_history(training_root: Path, evaluation_root: Path) -> list[RunRecord]:
    """Associates training and evaluation runs -- see the module docstring
    for exactly what counts as a provable association. Never invents one."""
    training_runs = discover_training_runs(training_root)
    evaluation_runs = discover_evaluation_runs(evaluation_root)

    # checkpoint_dir -> training run_name, for the explicit-metadata association path.
    checkpoint_to_training_name = {}
    for name, (data, run_dir) in training_runs.items():
        ckpt = data.get("checkpoint_dir")
        if ckpt:
            checkpoint_to_training_name[str(Path(ckpt))] = name

    records: dict[str, RunRecord] = {}
    used_eval_names: set[str] = set()

    # Every training run becomes (at least) its own record.
    for name, (data, run_dir) in training_runs.items():
        summary_path = run_dir / "summary.json"
        records[name] = RunRecord(
            run_name=name, training=data, training_dir=run_dir,
            sort_time=_mtime_or_zero(summary_path),
        )

    # Associate evaluation runs: explicit checkpoint_dir match first, then exact name match.
    for eval_name, (eval_data, eval_dir) in evaluation_runs.items():
        eval_ckpt = eval_data.get("checkpoint_dir")
        target_name = None
        association = "none"
        if eval_ckpt and str(Path(eval_ckpt)) in checkpoint_to_training_name:
            target_name = checkpoint_to_training_name[str(Path(eval_ckpt))]
            association = "checkpoint_dir_match"
        elif eval_name in records:
            target_name = eval_name
            association = "exact_name_match"

        eval_summary_path = eval_dir / "summary.json"
        if target_name is not None:
            record = records[target_name]
            record.evaluation = eval_data
            record.evaluation_dir = eval_dir
            record.association = association
            record.sort_time = max(record.sort_time, _mtime_or_zero(eval_summary_path))
            used_eval_names.add(eval_name)
        else:
            # No provable association -- a separate, eval-only record.
            records[eval_name] = RunRecord(
                run_name=eval_name, evaluation=eval_data, evaluation_dir=eval_dir,
                association="none", sort_time=_mtime_or_zero(eval_summary_path),
            )
            used_eval_names.add(eval_name)

    return sorted(records.values(), key=lambda r: r.sort_time)


# --- CSV ----------------------------------------------------------------------


def _failure_count(evaluation: Optional[dict], category: str) -> Optional[int]:
    if evaluation is None:
        return None
    counts = evaluation.get("failure_counts") or {}
    return counts.get(category)


def record_to_row(record: RunRecord) -> dict:
    training = record.training or {}
    evaluation = record.evaluation or {}
    training_meta = training.get("dataset_metadata") or {}
    return {
        "run_name": record.run_name,
        "has_training": record.has_training,
        "has_evaluation": record.has_evaluation,
        "association": record.association,
        "training_steps": training.get("steps"),
        "train_episode_count": training.get("train_episode_count"),
        "train_frame_count": training.get("train_frame_count"),
        "initial_loss": training.get("initial_loss"),
        "final_loss": training.get("final_loss"),
        "median_loss_last_10pct": training.get("median_loss_last_10pct"),
        "duration_s": training.get("duration_s"),
        "median_batch_latency_ms": training.get("median_batch_latency_ms"),
        "median_step_latency_ms": training.get("median_step_latency_ms"),
        "median_total_step_latency_ms": training.get("median_total_step_latency_ms"),
        "peak_gpu_memory_mb": training.get("peak_gpu_memory_mb"),
        "checkpoint_dir": training.get("checkpoint_dir") or evaluation.get("checkpoint_dir"),
        "dataset_repo_id": training.get("dataset_repo_id"),
        "training_schema_version": training_meta.get("schema_version"),
        "eval_num_frames": evaluation.get("num_frames"),
        "mae_linear_velocity": evaluation.get("mae_linear_velocity"),
        "mae_angular_velocity": evaluation.get("mae_angular_velocity"),
        "turn_direction_agreement": evaluation.get("turn_direction_agreement"),
        "motion_category_agreement": evaluation.get("motion_category_agreement"),
        "stop_accuracy": evaluation.get("stop_accuracy"),
        "reverse_accuracy": evaluation.get("reverse_accuracy"),
        "mean_action_magnitude_error": evaluation.get("mean_action_magnitude_error"),
        "mean_action_smoothness": evaluation.get("mean_action_smoothness"),
        "median_inference_latency_ms": evaluation.get("median_inference_latency_ms"),
        "finite_action_rate": evaluation.get("finite_action_rate"),
        "failure_wrong_turn_direction": _failure_count(record.evaluation, "WRONG_TURN_DIRECTION"),
        "failure_overshoot": _failure_count(record.evaluation, "OVERSHOOT"),
        "failure_fail_to_stop": _failure_count(record.evaluation, "FAIL_TO_STOP"),
        "eval_schema_version": evaluation.get("schema_version"),
        "eval_dataset_root": evaluation.get("dataset_root"),
        "sort_time": record.sort_time,
    }


def write_history_csv(records: list[RunRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_CSV_FIELDS)
        writer.writeheader()
        for record in records:
            writer.writerow(record_to_row(record))


# --- current-run selection -----------------------------------------------------


def select_current_run(records: list[RunRecord], current_run: Optional[str]) -> tuple[Optional[str], bool]:
    """Returns (run_name, was_inferred). was_inferred=True means no
    --current-run was given and the newest-by-mtime run was guessed --
    callers must label that clearly, never present it as explicitly chosen."""
    if current_run is not None:
        return current_run, False
    if not records:
        return None, False
    newest = max(records, key=lambda r: r.sort_time)
    return newest.run_name, True


# --- plotting (Plotly) ---------------------------------------------------------

_CURRENT_COLOR = "#d62728"   # distinct red -- the current/newest run
_HISTORY_COLOR = "#1f77b4"   # muted blue -- every other run


def _bar_colors(run_names: list[str], current_run: Optional[str]) -> list[str]:
    return [_CURRENT_COLOR if name == current_run else _HISTORY_COLOR for name in run_names]


def _metric_bar_figure(records: list[RunRecord], current_run: Optional[str], *, title: str,
                        series: list[tuple[str, str]]) -> "go.Figure":
    """series: [(field_name_in_record_to_row, display_label), ...] -- one
    bar trace per series entry, grouped by run. Runs missing a given field
    are skipped for that trace (never fabricated as zero)."""
    import plotly.graph_objects as go

    rows = [record_to_row(r) for r in records]
    run_names = [r.run_name for r in records]
    fig = go.Figure()
    for field_name, label in series:
        values = [row[field_name] for row in rows]
        fig.add_trace(go.Bar(
            name=label,
            x=run_names,
            y=values,
            marker_color=_bar_colors(run_names, current_run) if len(series) == 1 else None,
            hovertemplate="%{x}<br>" + label + "=%{y}<extra></extra>",
        ))
    fig.update_layout(title=title, xaxis_title="run", barmode="group", template="plotly_white")
    if current_run in run_names:
        fig.add_annotation(x=current_run, y=1.0, yref="paper", yshift=20, showarrow=False,
                           text="current run", font=dict(color=_CURRENT_COLOR))
    return fig


def plot_evaluation_quality(records, current_run):
    return _metric_bar_figure(
        records, current_run, title="Evaluation quality over runs (lower is better)",
        series=[("mae_linear_velocity", "MAE linear velocity"), ("mae_angular_velocity", "MAE angular velocity")],
    )


def plot_agreement(records, current_run):
    return _metric_bar_figure(
        records, current_run, title="Agreement over runs (higher is better)",
        series=[("turn_direction_agreement", "Turn-direction agreement"),
                ("motion_category_agreement", "Motion-category agreement"),
                ("stop_accuracy", "Stop accuracy"), ("reverse_accuracy", "Reverse accuracy")],
    )


def plot_failure_counts(records, current_run):
    return _metric_bar_figure(
        records, current_run, title="Failure counts over runs (lower is better)",
        series=[("failure_wrong_turn_direction", "WRONG_TURN_DIRECTION"),
                ("failure_overshoot", "OVERSHOOT"), ("failure_fail_to_stop", "FAIL_TO_STOP")],
    )


def plot_action_quality(records, current_run):
    return _metric_bar_figure(
        records, current_run, title="Action quality over runs (lower is better)",
        series=[("mean_action_magnitude_error", "Mean action magnitude error"),
                ("mean_action_smoothness", "Mean action smoothness")],
    )


def plot_performance(records, current_run):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    rows = [record_to_row(r) for r in records]
    run_names = [r.run_name for r in records]
    colors = _bar_colors(run_names, current_run)
    fig = make_subplots(rows=1, cols=3, subplot_titles=(
        "Median inference latency (ms)", "Training duration (s)", "Peak GPU memory (MB)",
    ))
    fig.add_trace(go.Bar(x=run_names, y=[row["median_inference_latency_ms"] for row in rows],
                         marker_color=colors, showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(x=run_names, y=[row["duration_s"] for row in rows],
                         marker_color=colors, showlegend=False), row=1, col=2)
    fig.add_trace(go.Bar(x=run_names, y=[row["peak_gpu_memory_mb"] for row in rows],
                         marker_color=colors, showlegend=False), row=1, col=3)
    fig.update_layout(title="Performance over runs", template="plotly_white")
    return fig


def plot_training_loss(records: list[RunRecord], current_run: Optional[str]) -> "go.Figure":
    """Reads each training run's own training_log.csv (step, loss, ...) --
    tolerates both the current 5-column format and the older 3-column
    (step,loss,latency_ms) format, since only step/loss are read here."""
    import plotly.graph_objects as go

    fig = go.Figure()
    for record in records:
        if record.training_dir is None:
            continue
        log_path = record.training_dir / "training_log.csv"
        if not log_path.is_file():
            continue
        steps: list[float] = []
        losses: list[float] = []
        try:
            with log_path.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if "step" not in row or "loss" not in row:
                        continue
                    steps.append(float(row["step"]))
                    losses.append(float(row["loss"]))
        except (OSError, ValueError) as exc:
            print(f"WARNING: skipping unreadable training_log.csv for {record.run_name}: {exc}")
            continue
        if not steps:
            continue
        is_current = record.run_name == current_run
        fig.add_trace(go.Scatter(
            x=steps, y=losses, mode="lines", name=record.run_name,
            line=dict(color=_CURRENT_COLOR if is_current else _HISTORY_COLOR,
                      width=3 if is_current else 1),
            opacity=1.0 if is_current else 0.5,
        ))
    fig.update_layout(title="Training loss by step (current run highlighted)",
                      xaxis_title="step", yaxis_title="loss", template="plotly_white")
    return fig


PLOT_BUILDERS = (
    ("evaluation_quality", plot_evaluation_quality),
    ("agreement", plot_agreement),
    ("failure_counts", plot_failure_counts),
    ("action_quality", plot_action_quality),
    ("performance", plot_performance),
    ("training_loss", plot_training_loss),
)


def build_report_html(records: list[RunRecord], current_run: Optional[str], output_dir: Path) -> Path:
    """Writes each plot as its own HTML file, and one combined report that
    stacks all of them on one page."""
    import plotly.io as pio

    output_dir.mkdir(parents=True, exist_ok=True)
    sections = []
    for name, builder in PLOT_BUILDERS:
        fig = builder(records, current_run)
        pio.write_html(fig, str(output_dir / f"vla_history_{name}.html"), include_plotlyjs="cdn")
        sections.append(pio.to_html(fig, include_plotlyjs=False, full_html=False))

    current_label = f"{current_run} (inferred newest)" if current_run else "none"
    body = "\n<hr>\n".join(sections)
    html = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script>"
        "<title>VLA run history</title></head><body>"
        f"<h1>VLA run history</h1><p>Current run: <b>{current_label}</b></p>"
        f"{body}</body></html>"
    )
    report_path = output_dir / "vla_history.html"
    report_path.write_text(html, encoding="utf-8")
    return report_path


# --- CLI ------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--evaluation-root", type=Path, default=DEFAULT_EVALUATION_ROOT)
    parser.add_argument("--current-run", default=None, help="run name to highlight (default: infer newest by file mtime)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    records = build_history(args.training_root, args.evaluation_root)
    if not records:
        print(f"No training or evaluation runs found under {args.training_root} or {args.evaluation_root}.")
        return 1

    current_run, inferred = select_current_run(records, args.current_run)
    if inferred:
        print(f"No --current-run given -- inferring newest run by file mtime: {current_run} (INFERRED, not explicit)")
    elif current_run not in {r.run_name for r in records}:
        print(f"WARNING: --current-run {current_run!r} was not discovered among known runs; "
              "it will not be highlighted in the plots.")

    csv_path = args.output / "vla_run_history.csv"
    write_history_csv(records, csv_path)
    print(f"Wrote: {csv_path}  ({len(records)} run(s))")

    report_path = build_report_html(records, current_run, args.output)
    print(f"Wrote: {report_path}")

    for record in records:
        print(f"  {record.run_name}: training={record.has_training} evaluation={record.has_evaluation} "
              f"association={record.association}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
