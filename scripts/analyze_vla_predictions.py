"""Predicted-vs-expert action diagnostic for a SmolVLA offline evaluation
run: is the checkpoint collapsing toward one angular direction, collapsing
toward motion instead of stop, poorly calibrated in magnitude, or just
noisy but otherwise balanced?

    python scripts/analyze_vla_predictions.py \\
        --evaluation-dir outputs/vla/evaluation/full_episode_v1_stratified_2500

Diagnostics only: never touches the checkpoint, evaluation calculations,
dataset, training code, split manifests, or ROS code. Reads
failure_analysis.csv (and summary.json where useful) that
scripts/evaluate_rover_vla.py already wrote.

Schema 3.0/1.0 only (body-space [linear_velocity_mps, angular_velocity_radps]
action, i.e. failure_analysis.csv's pred_v/pred_omega/expert_v/expert_omega
columns) -- a wheel-velocity (schema 2.0) failure_analysis.csv has
different columns and is rejected with a clear error, never silently
reinterpreted.

Classification reuses the repository's own thresholds and sign convention
(src/vla/evaluation.py's STOP_THRESHOLD_MPS/STOP_THRESHOLD_RADPS/
TURN_DEADBAND_RADPS, and src/analysis/vla_action_distribution.py's
classify_linear/classify_angular, which is itself built on those same
constants) -- never a second, possibly-incompatible set of thresholds.

Every automatic conclusion below is phrased as an INDICATOR, not a proven
root cause -- see DIAGNOSTIC THRESHOLDS for the exact, documented values
each one fires on.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis.common import descriptive_stats, ensure_dir, write_csv_table, write_json
from analysis.vla_action_distribution import LEFT_TURN_LABEL, RIGHT_TURN_LABEL, Thresholds, classify_angular, classify_linear
from vla.evaluation import STOP_THRESHOLD_MPS, STOP_THRESHOLD_RADPS, TURN_DEADBAND_RADPS, _is_stop

REQUIRED_COLUMNS = ("pred_v", "pred_omega", "expert_v", "expert_omega")
ANGULAR_LABELS = (RIGHT_TURN_LABEL, "straight", LEFT_TURN_LABEL)  # display order matching the spec's table
LINEAR_LABELS = ("reverse", "stop", "forward")
_ANGULAR_CLASS_TO_LABEL = {"negative": RIGHT_TURN_LABEL, "straight": "straight", "positive": LEFT_TURN_LABEL}

# --- diagnostic thresholds (Requirement 16) -- documented, not hidden in a formula --------
#
# These are reasonable defaults, not derived from a formal study. Every conclusion built on
# them is printed as an INDICATOR ("may suggest"), never a certain root cause.
ANGULAR_COLLAPSE_PCT_POINTS = 20.0     # |predicted - expert| turn-direction rate, percentage points
STOP_COLLAPSE_PCT_POINTS = 20.0        # |predicted - expert| stop rate, percentage points
MAGNITUDE_OVERSHOOT_RATIO = 1.5        # predicted_abs_mean / expert_abs_mean above this
MAGNITUDE_UNDERCOMMAND_RATIO = 1.0 / 1.5  # ... or below this


class MissingPredictionColumnsError(ValueError):
    pass


# --- loading ------------------------------------------------------------------------


def load_predictions(failure_analysis_path: Path) -> list[dict]:
    """One dict per frame: frame, episode_index (or None), pred_v,
    pred_omega, expert_v, expert_omega, failure_category. Raises
    MissingPredictionColumnsError with a clear message if this is a
    wheel-velocity (schema 2.0) failure_analysis.csv instead -- its
    columns are a different physical quantity, never reinterpreted."""
    with Path(failure_analysis_path).open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        missing = [c for c in REQUIRED_COLUMNS if c not in fieldnames]
        if missing:
            raise MissingPredictionColumnsError(
                f"{failure_analysis_path} is missing required column(s) {missing}. This tool only analyzes "
                f"schema 1.0/3.0's body-space columns {list(REQUIRED_COLUMNS)} -- a wheel-velocity (schema 2.0) "
                "failure_analysis.csv has pred_left_wheel_velocity_mps/etc. instead and is not supported here."
            )
        rows = []
        for row in reader:
            episode_index = row.get("episode_index")
            rows.append({
                "frame": int(row["frame"]) if row.get("frame") not in (None, "") else None,
                "episode_index": int(episode_index) if episode_index not in (None, "") else None,
                "pred_v": float(row["pred_v"]), "pred_omega": float(row["pred_omega"]),
                "expert_v": float(row["expert_v"]), "expert_omega": float(row["expert_omega"]),
                "failure_category": row.get("failure_category") or "",
            })
        return rows


# --- confusion matrices and classification metrics ------------------------------------


def build_confusion_matrix(expert_labels: list[str], predicted_labels: list[str], labels: tuple[str, ...]) -> dict[str, dict[str, int]]:
    matrix = {e: {p: 0 for p in labels} for e in labels}
    for e, p in zip(expert_labels, predicted_labels):
        matrix[e][p] += 1
    return matrix


def classification_metrics(matrix: dict[str, dict[str, int]], labels: tuple[str, ...]) -> dict:
    """Overall accuracy, per-class precision/recall/F1, macro F1, and
    balanced accuracy. None (never a fabricated 0.0) for any ratio with an
    empty denominator -- a label with zero support is reported as such."""
    total = sum(matrix[e][p] for e in labels for p in labels)
    correct = sum(matrix[e][e] for e in labels)
    accuracy = (correct / total) if total else None

    per_class = {}
    recalls = []
    f1s = []
    for label in labels:
        tp = matrix[label][label]
        fn = sum(matrix[label][p] for p in labels if p != label)
        fp = sum(matrix[e][label] for e in labels if e != label)
        support = tp + fn
        precision = (tp / (tp + fp)) if (tp + fp) else None
        recall = (tp / support) if support else None
        f1 = None
        if precision is not None and recall is not None:
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
        if recall is not None:
            recalls.append(recall)
        if f1 is not None:
            f1s.append(f1)

    return {
        "total": total, "accuracy": accuracy, "per_class": per_class,
        "macro_f1": statistics.mean(f1s) if f1s else None,
        "balanced_accuracy": statistics.mean(recalls) if recalls else None,
    }


def write_confusion_matrix_csv(matrix: dict[str, dict[str, int]], labels: tuple[str, ...], path: Path) -> None:
    rows = [{"expert": e, **{f"predicted_{p}": matrix[e][p] for p in labels}} for e in labels]
    write_csv_table(rows, path, fieldnames=["expert"] + [f"predicted_{p}" for p in labels])


# --- correlation / error metrics (Requirement 7) ---------------------------------------


def correlation_or_none(x: list[float], y: list[float]) -> Optional[float]:
    if len(x) < 2 or len(set(x)) < 2 or len(set(y)) < 2:
        return None  # statistics.correlation requires variance on both sides
    return statistics.correlation(x, y)


def mae(expert: list[float], pred: list[float]) -> Optional[float]:
    if not expert:
        return None
    return statistics.mean(abs(e - p) for e, p in zip(expert, pred))


def rmse(expert: list[float], pred: list[float]) -> Optional[float]:
    if not expert:
        return None
    return math.sqrt(statistics.mean((e - p) ** 2 for e, p in zip(expert, pred)))


# --- magnitude / bias (Requirements 10/11) ----------------------------------------------


def magnitude_calibration(expert: list[float], pred: list[float]) -> dict:
    if not expert:
        return {"expert_abs_mean": None, "pred_abs_mean": None, "mae": None, "pred_over_expert_ratio": None}
    expert_abs_mean = statistics.mean(abs(v) for v in expert)
    pred_abs_mean = statistics.mean(abs(v) for v in pred)
    ratio = (pred_abs_mean / expert_abs_mean) if expert_abs_mean > 0 else None
    return {
        "expert_abs_mean": expert_abs_mean, "pred_abs_mean": pred_abs_mean,
        "mae": mae(expert, pred), "pred_over_expert_ratio": ratio,
    }


def bias(expert: list[float], pred: list[float]) -> Optional[float]:
    if not expert:
        return None
    return statistics.mean(p - e for e, p in zip(expert, pred))


def angular_sign_pcts(omegas: list[float], thresholds: Thresholds) -> dict[str, Optional[float]]:
    n = len(omegas)
    if n == 0:
        return {label: None for label in ANGULAR_LABELS}
    labels = [_ANGULAR_CLASS_TO_LABEL[classify_angular(o, thresholds)] for o in omegas]
    return {label: 100.0 * labels.count(label) / n for label in ANGULAR_LABELS}


# --- summary assembly --------------------------------------------------------------------


def build_summary(rows: list[dict], thresholds: Thresholds = Thresholds()) -> dict:
    expert_v = [r["expert_v"] for r in rows]
    pred_v = [r["pred_v"] for r in rows]
    expert_omega = [r["expert_omega"] for r in rows]
    pred_omega = [r["pred_omega"] for r in rows]

    expert_angular_labels = [_ANGULAR_CLASS_TO_LABEL[classify_angular(o, thresholds)] for o in expert_omega]
    pred_angular_labels = [_ANGULAR_CLASS_TO_LABEL[classify_angular(o, thresholds)] for o in pred_omega]
    angular_matrix = build_confusion_matrix(expert_angular_labels, pred_angular_labels, ANGULAR_LABELS)
    angular_metrics = classification_metrics(angular_matrix, ANGULAR_LABELS)

    expert_linear_labels = [classify_linear(v, thresholds) for v in expert_v]
    pred_linear_labels = [classify_linear(v, thresholds) for v in pred_v]
    linear_matrix = build_confusion_matrix(expert_linear_labels, pred_linear_labels, LINEAR_LABELS)
    linear_metrics = classification_metrics(linear_matrix, LINEAR_LABELS)

    expert_stop_flags = [_is_stop(v, o) for v, o in zip(expert_v, expert_omega)]
    pred_stop_flags = [_is_stop(v, o) for v, o in zip(pred_v, pred_omega)]
    stop_tp = sum(1 for e, p in zip(expert_stop_flags, pred_stop_flags) if e and p)
    stop_fn = sum(1 for e, p in zip(expert_stop_flags, pred_stop_flags) if e and not p)
    stop_fp = sum(1 for e, p in zip(expert_stop_flags, pred_stop_flags) if not e and p)
    stop_tn = sum(1 for e, p in zip(expert_stop_flags, pred_stop_flags) if not e and not p)
    stop_precision = (stop_tp / (stop_tp + stop_fp)) if (stop_tp + stop_fp) else None
    stop_recall = (stop_tp / (stop_tp + stop_fn)) if (stop_tp + stop_fn) else None
    stop_f1 = (2 * stop_precision * stop_recall / (stop_precision + stop_recall)
              if stop_precision is not None and stop_recall is not None and (stop_precision + stop_recall) > 0
              else (0.0 if stop_precision is not None and stop_recall is not None else None))

    failure_category_counts: dict[str, int] = defaultdict(int)
    for r in rows:
        if r["failure_category"]:
            failure_category_counts[r["failure_category"]] += 1

    def _subset(category: str) -> list[dict]:
        return [r for r in rows if r["failure_category"] == category]

    wrong_turn_rows = _subset("WRONG_TURN_DIRECTION")
    fail_to_stop_rows = _subset("FAIL_TO_STOP")
    overshoot_rows = _subset("OVERSHOOT")

    summary = {
        "num_frames": len(rows),
        "thresholds": {
            "stop_threshold_mps": thresholds.stop_threshold_mps, "stop_threshold_radps": STOP_THRESHOLD_RADPS,
            "turn_deadband_radps": thresholds.turn_deadband_radps,
        },
        "angular_convention": {"positive_is": LEFT_TURN_LABEL, "negative_is": RIGHT_TURN_LABEL},
        "expert_angular_distribution": {
            "counts": {label: expert_angular_labels.count(label) for label in ANGULAR_LABELS},
            "pct": angular_sign_pcts(expert_omega, thresholds),
            "stats": descriptive_stats(expert_omega),
        },
        "predicted_angular_distribution": {
            "counts": {label: pred_angular_labels.count(label) for label in ANGULAR_LABELS},
            "pct": angular_sign_pcts(pred_omega, thresholds),
            "stats": descriptive_stats(pred_omega),
        },
        "angular_confusion_matrix": angular_matrix,
        "angular_classification_metrics": angular_metrics,
        "linear_confusion_matrix": linear_matrix,
        "linear_classification_metrics": linear_metrics,
        "expert_linear_distribution": {"counts": {label: expert_linear_labels.count(label) for label in LINEAR_LABELS}},
        "predicted_linear_distribution": {"counts": {label: pred_linear_labels.count(label) for label in LINEAR_LABELS}},
        "correlation": {
            "linear": correlation_or_none(expert_v, pred_v),
            "angular": correlation_or_none(expert_omega, pred_omega),
        },
        "error_metrics": {
            "mae_linear": mae(expert_v, pred_v), "mae_angular": mae(expert_omega, pred_omega),
            "rmse_linear": rmse(expert_v, pred_v), "rmse_angular": rmse(expert_omega, pred_omega),
        },
        "magnitude_calibration": {
            "linear": magnitude_calibration(expert_v, pred_v), "angular": magnitude_calibration(expert_omega, pred_omega),
        },
        "bias": {"linear": bias(expert_v, pred_v), "angular": bias(expert_omega, pred_omega)},
        "stop_motion_confusion": {
            "expert_stop_predicted_stop": stop_tp, "expert_stop_predicted_moving": stop_fn,
            "expert_moving_predicted_stop": stop_fp, "expert_moving_predicted_moving": stop_tn,
            "precision": stop_precision, "recall": stop_recall, "f1": stop_f1,
        },
        "failure_category_counts": dict(failure_category_counts),
        "failure_category_analysis": {
            "WRONG_TURN_DIRECTION": {
                "count": len(wrong_turn_rows),
                "expert_angular_distribution": {label: [classify_angular(r["expert_omega"], thresholds) for r in wrong_turn_rows].count(
                    {RIGHT_TURN_LABEL: "negative", "straight": "straight", LEFT_TURN_LABEL: "positive"}[label]) for label in ANGULAR_LABELS},
                "predicted_angular_distribution": {label: [classify_angular(r["pred_omega"], thresholds) for r in wrong_turn_rows].count(
                    {RIGHT_TURN_LABEL: "negative", "straight": "straight", LEFT_TURN_LABEL: "positive"}[label]) for label in ANGULAR_LABELS},
                "average_expert_omega": statistics.mean([r["expert_omega"] for r in wrong_turn_rows]) if wrong_turn_rows else None,
                "average_predicted_omega": statistics.mean([r["pred_omega"] for r in wrong_turn_rows]) if wrong_turn_rows else None,
            },
            "FAIL_TO_STOP": {
                "count": len(fail_to_stop_rows),
                "average_predicted_linear_velocity": statistics.mean([r["pred_v"] for r in fail_to_stop_rows]) if fail_to_stop_rows else None,
                "average_predicted_angular_velocity": statistics.mean([r["pred_omega"] for r in fail_to_stop_rows]) if fail_to_stop_rows else None,
                "average_predicted_action_magnitude": statistics.mean([math.hypot(r["pred_v"], r["pred_omega"]) for r in fail_to_stop_rows]) if fail_to_stop_rows else None,
            },
            "OVERSHOOT": {
                "count": len(overshoot_rows),
                "expert_mean_abs_linear": statistics.mean([abs(r["expert_v"]) for r in overshoot_rows]) if overshoot_rows else None,
                "predicted_mean_abs_linear": statistics.mean([abs(r["pred_v"]) for r in overshoot_rows]) if overshoot_rows else None,
                "expert_mean_abs_angular": statistics.mean([abs(r["expert_omega"]) for r in overshoot_rows]) if overshoot_rows else None,
                "predicted_mean_abs_angular": statistics.mean([abs(r["pred_omega"]) for r in overshoot_rows]) if overshoot_rows else None,
            },
        },
    }
    return summary


# --- per-episode analysis (Requirement 13) -----------------------------------------------


def per_episode_analysis(rows: list[dict], thresholds: Thresholds = Thresholds()) -> list[dict]:
    """[] if no row carries an episode_index -- never guessed."""
    by_episode: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        if r["episode_index"] is not None:
            by_episode[r["episode_index"]].append(r)

    results = []
    for episode_index, ep_rows in sorted(by_episode.items()):
        expert_v = [r["expert_v"] for r in ep_rows]
        pred_v = [r["pred_v"] for r in ep_rows]
        expert_omega = [r["expert_omega"] for r in ep_rows]
        pred_omega = [r["pred_omega"] for r in ep_rows]

        expert_angular = [_ANGULAR_CLASS_TO_LABEL[classify_angular(o, thresholds)] for o in expert_omega]
        pred_angular = [_ANGULAR_CLASS_TO_LABEL[classify_angular(o, thresholds)] for o in pred_omega]
        angular_correct = sum(1 for e, p in zip(expert_angular, pred_angular) if e == p)

        expert_stop = [_is_stop(v, o) for v, o in zip(expert_v, expert_omega)]
        pred_stop = [_is_stop(v, o) for v, o in zip(pred_v, pred_omega)]
        stop_tp = sum(1 for e, p in zip(expert_stop, pred_stop) if e and p)
        stop_fn = sum(1 for e, p in zip(expert_stop, pred_stop) if e and not p)
        stop_fp = sum(1 for e, p in zip(expert_stop, pred_stop) if not e and p)

        results.append({
            "episode_index": episode_index, "frame_count": len(ep_rows),
            "angular_accuracy": angular_correct / len(ep_rows),
            "stop_recall": (stop_tp / (stop_tp + stop_fn)) if (stop_tp + stop_fn) else None,
            "stop_precision": (stop_tp / (stop_tp + stop_fp)) if (stop_tp + stop_fp) else None,
            "linear_mae": mae(expert_v, pred_v), "angular_mae": mae(expert_omega, pred_omega),
            "expert_right_pct": 100.0 * expert_angular.count(RIGHT_TURN_LABEL) / len(ep_rows),
            "expert_straight_pct": 100.0 * expert_angular.count("straight") / len(ep_rows),
            "expert_left_pct": 100.0 * expert_angular.count(LEFT_TURN_LABEL) / len(ep_rows),
            "predicted_right_pct": 100.0 * pred_angular.count(RIGHT_TURN_LABEL) / len(ep_rows),
            "predicted_straight_pct": 100.0 * pred_angular.count("straight") / len(ep_rows),
            "predicted_left_pct": 100.0 * pred_angular.count(LEFT_TURN_LABEL) / len(ep_rows),
        })
    return results


# --- normalization metadata inspection (Requirements 17/18) ------------------------------


def find_processor_state_file(checkpoint_dir: Path, processor_json_name: str, registry_name: str) -> Optional[Path]:
    json_path = Path(checkpoint_dir) / processor_json_name
    if not json_path.is_file():
        return None
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    for step in data.get("steps", []):
        if step.get("registry_name") == registry_name and step.get("state_file"):
            return Path(checkpoint_dir) / step["state_file"]
    return None


def find_training_dataset_repo_id(checkpoint_dir: Path) -> Optional[str]:
    """checkpoint_dir is <training_run_dir>/checkpoint -- its sibling
    summary.json (if present) records dataset_repo_id. None if that
    training run's own summary.json can't be found; never guessed."""
    training_summary_path = Path(checkpoint_dir).parent / "summary.json"
    if not training_summary_path.is_file():
        return None
    try:
        data = json.loads(training_summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data.get("dataset_repo_id")


def inspect_normalization_metadata(checkpoint_dir: Optional[Path]) -> dict:
    """Reports the stored action normalizer statistics found in the
    checkpoint's policy_preprocessor.json, if any -- never modifies them,
    never fabricates a value if none is found."""
    if checkpoint_dir is None:
        return {"found": False, "reason": "no checkpoint_dir recorded for this evaluation run"}
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.is_dir():
        return {"found": False, "reason": f"checkpoint_dir does not exist: {checkpoint_dir}"}

    state_file = find_processor_state_file(checkpoint_dir, "policy_preprocessor.json", "normalizer_processor")
    if state_file is None or not state_file.is_file():
        return {"found": False, "reason": "no normalizer_processor step/state_file found in policy_preprocessor.json"}

    try:
        from safetensors import safe_open
        buffers: dict[str, list[float]] = {}
        with safe_open(str(state_file), framework="pt") as f:
            for key in f.keys():
                if ".buffer.action." in key:
                    buffers[key] = f.get_tensor(key).tolist()
    except Exception as exc:  # noqa: BLE001 -- reported, never crashes the whole analysis
        return {"found": False, "reason": f"could not read {state_file}: {exc}"}

    if not buffers:
        return {"found": True, "source_file": str(state_file), "action_buffers": {}, "dataset_names_found": [],
                "warning": "normalizer file exists but has no '*.buffer.action.*' entries"}

    dataset_names_found = sorted({k.split(".buffer.")[0] for k in buffers})
    dataset_repo_id = find_training_dataset_repo_id(checkpoint_dir)
    warning = None
    if dataset_repo_id is not None and not any(name in dataset_repo_id for name in dataset_names_found):
        warning = (
            f"INDICATOR: normalizer action buffers are keyed by {dataset_names_found}, none of which appear in "
            f"this run's training dataset_repo_id={dataset_repo_id!r}. This may mean actions are being "
            "normalized/un-normalized with a DIFFERENT dataset's statistics (e.g. the pretrained checkpoint's "
            "own reference data), not rover-specific values -- not a certain root cause, worth checking directly."
        )
    return {
        "found": True, "source_file": str(state_file), "action_buffers": buffers,
        "dataset_names_found": dataset_names_found, "training_dataset_repo_id": dataset_repo_id, "warning": warning,
    }


# --- automatic diagnostic conclusions (Requirement 16) -----------------------------------


def diagnostic_conclusions(summary: dict) -> list[str]:
    """Phrased as indicators, never a certain root cause -- see the module
    docstring / DIAGNOSTIC THRESHOLDS constants for exact trigger values."""
    conclusions: list[str] = []
    expert_pct = summary["expert_angular_distribution"]["pct"]
    pred_pct = summary["predicted_angular_distribution"]["pct"]
    for label in ANGULAR_LABELS:
        if expert_pct[label] is None or pred_pct[label] is None:
            continue
        diff = pred_pct[label] - expert_pct[label]
        if abs(diff) > ANGULAR_COLLAPSE_PCT_POINTS:
            conclusions.append(
                f"ANGULAR OUTPUT COLLAPSE (indicator): predicted {label} rate is {pred_pct[label]:.0f}% while "
                f"expert {label} rate is {expert_pct[label]:.0f}% (> {ANGULAR_COLLAPSE_PCT_POINTS:.0f}pp difference)"
            )

    stop = summary["stop_motion_confusion"]
    n = stop["expert_stop_predicted_stop"] + stop["expert_stop_predicted_moving"] + stop["expert_moving_predicted_stop"] + stop["expert_moving_predicted_moving"]
    if n:
        expert_stop_pct = 100.0 * (stop["expert_stop_predicted_stop"] + stop["expert_stop_predicted_moving"]) / n
        pred_stop_pct = 100.0 * (stop["expert_stop_predicted_stop"] + stop["expert_moving_predicted_stop"]) / n
        if (expert_stop_pct - pred_stop_pct) > STOP_COLLAPSE_PCT_POINTS:
            conclusions.append(
                f"STOP COLLAPSE (indicator): expert stop rate is {expert_stop_pct:.0f}%, predicted stop rate is "
                f"{pred_stop_pct:.0f}% (> {STOP_COLLAPSE_PCT_POINTS:.0f}pp difference)"
            )

    angular_corr = summary["correlation"]["angular"]
    if angular_corr is not None and angular_corr < 0:
        conclusions.append(f"ANGULAR SIGN FAILURE (indicator): expert/predicted angular correlation is negative ({angular_corr:.2f})")

    for axis in ("linear", "angular"):
        ratio = summary["magnitude_calibration"][axis]["pred_over_expert_ratio"]
        if ratio is None:
            continue
        if ratio > MAGNITUDE_OVERSHOOT_RATIO:
            conclusions.append(f"MAGNITUDE OVERSHOOT (indicator, {axis}): predicted magnitude is {ratio:.2f}x expert magnitude")
        elif ratio < MAGNITUDE_UNDERCOMMAND_RATIO:
            conclusions.append(f"MAGNITUDE UNDER-COMMAND (indicator, {axis}): predicted magnitude is {ratio:.2f}x expert magnitude")

    return conclusions


# --- plots (Plotly) -----------------------------------------------------------------------


def plot_angular_histogram(rows: list[dict]):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(go.Histogram(name="expert", x=[r["expert_omega"] for r in rows], opacity=0.6))
    fig.add_trace(go.Histogram(name="predicted", x=[r["pred_omega"] for r in rows], opacity=0.6))
    fig.update_layout(title="Expert vs predicted angular_velocity_radps", barmode="overlay",
                      xaxis_title="angular_velocity_radps", template="plotly_white")
    return fig


def plot_linear_histogram(rows: list[dict]):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(go.Histogram(name="expert", x=[r["expert_v"] for r in rows], opacity=0.6))
    fig.add_trace(go.Histogram(name="predicted", x=[r["pred_v"] for r in rows], opacity=0.6))
    fig.update_layout(title="Expert vs predicted linear_velocity_mps", barmode="overlay",
                      xaxis_title="linear_velocity_mps", template="plotly_white")
    return fig


def _confusion_heatmap(matrix: dict[str, dict[str, int]], labels: tuple[str, ...], title: str):
    import plotly.graph_objects as go

    z = [[matrix[e][p] for p in labels] for e in labels]
    fig = go.Figure(data=go.Heatmap(z=z, x=list(labels), y=list(labels), colorscale="Blues", texttemplate="%{z}"))
    fig.update_layout(title=title, xaxis_title="predicted", yaxis_title="expert", template="plotly_white")
    return fig


def plot_angular_confusion_heatmap(summary: dict):
    return _confusion_heatmap(summary["angular_confusion_matrix"], ANGULAR_LABELS, "Angular confusion matrix (expert vs predicted)")


def plot_linear_confusion_heatmap(summary: dict):
    return _confusion_heatmap(summary["linear_confusion_matrix"], LINEAR_LABELS, "Linear motion confusion matrix (expert vs predicted)")


def _scatter_with_identity(rows: list[dict], expert_key: str, pred_key: str, title: str, axis_title: str):
    import plotly.graph_objects as go

    expert_vals = [r[expert_key] for r in rows]
    pred_vals = [r[pred_key] for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=expert_vals, y=pred_vals, mode="markers", name="frames", opacity=0.6))
    if expert_vals:
        lo, hi = min(expert_vals + pred_vals), max(expert_vals + pred_vals)
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="y = x", line=dict(dash="dash", color="gray")))
    fig.update_layout(title=title, xaxis_title=f"expert {axis_title}", yaxis_title=f"predicted {axis_title}", template="plotly_white")
    return fig


def plot_angular_scatter(rows: list[dict]):
    return _scatter_with_identity(rows, "expert_omega", "pred_omega", "Expert vs predicted angular_velocity_radps", "angular_velocity_radps")


def plot_linear_scatter(rows: list[dict]):
    return _scatter_with_identity(rows, "expert_v", "pred_v", "Expert vs predicted linear_velocity_mps", "linear_velocity_mps")


def _per_frame_line(rows: list[dict], expert_key: str, pred_key: str, title: str, axis_title: str):
    import plotly.graph_objects as go

    ordered = sorted(rows, key=lambda r: r["frame"] if r["frame"] is not None else 0)
    frames = list(range(len(ordered)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=frames, y=[r[expert_key] for r in ordered], mode="lines", name="expert"))
    fig.add_trace(go.Scatter(x=frames, y=[r[pred_key] for r in ordered], mode="lines", name="predicted"))
    fig.update_layout(title=title, xaxis_title="frame (ordered)", yaxis_title=axis_title, template="plotly_white")
    return fig


def plot_per_frame_angular(rows: list[dict]):
    return _per_frame_line(rows, "expert_omega", "pred_omega", "Per-frame expert vs predicted angular_velocity_radps", "angular_velocity_radps")


def plot_per_frame_linear(rows: list[dict]):
    return _per_frame_line(rows, "expert_v", "pred_v", "Per-frame expert vs predicted linear_velocity_mps", "linear_velocity_mps")


def plot_per_episode_accuracy(episode_rows: list[dict]):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if not episode_rows:
        return go.Figure(layout=dict(title="Per-episode angular accuracy / MAE (no episode_index in this CSV)"))
    labels = [str(r["episode_index"]) for r in episode_rows]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Angular accuracy", "Linear / angular MAE"))
    fig.add_trace(go.Bar(x=labels, y=[r["angular_accuracy"] for r in episode_rows], name="angular accuracy", showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(x=labels, y=[r["linear_mae"] for r in episode_rows], name="linear MAE"), row=1, col=2)
    fig.add_trace(go.Bar(x=labels, y=[r["angular_mae"] for r in episode_rows], name="angular MAE"), row=1, col=2)
    fig.update_layout(title="Per-episode angular accuracy / MAE", barmode="group", template="plotly_white")
    return fig


PLOT_BUILDERS_FRAMES = (
    ("angular_histogram", plot_angular_histogram), ("linear_histogram", plot_linear_histogram),
    ("angular_scatter", plot_angular_scatter), ("linear_scatter", plot_linear_scatter),
    ("per_frame_angular", plot_per_frame_angular), ("per_frame_linear", plot_per_frame_linear),
)


def build_report_html(summary: dict, rows: list[dict], episode_rows: list[dict], output_dir: Path) -> Path:
    import plotly.io as pio

    ensure_dir(output_dir)
    sections = []
    for name, builder in PLOT_BUILDERS_FRAMES:
        fig = builder(rows)
        pio.write_html(fig, str(output_dir / f"prediction_analysis_{name}.html"), include_plotlyjs="cdn")
        sections.append(pio.to_html(fig, include_plotlyjs=False, full_html=False))
    for name, builder in (("angular_confusion", plot_angular_confusion_heatmap), ("linear_confusion", plot_linear_confusion_heatmap)):
        fig = builder(summary)
        pio.write_html(fig, str(output_dir / f"prediction_analysis_{name}.html"), include_plotlyjs="cdn")
        sections.append(pio.to_html(fig, include_plotlyjs=False, full_html=False))
    fig = plot_per_episode_accuracy(episode_rows)
    pio.write_html(fig, str(output_dir / "prediction_analysis_per_episode.html"), include_plotlyjs="cdn")
    sections.append(pio.to_html(fig, include_plotlyjs=False, full_html=False))

    body = "\n<hr>\n".join(sections)
    html = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script>"
        "<title>Prediction analysis report</title></head><body>"
        f"<h1>Prediction analysis report</h1>{body}</body></html>"
    )
    report_path = output_dir / "prediction_analysis_report.html"
    report_path.write_text(html, encoding="utf-8")
    return report_path


# --- terminal summary -------------------------------------------------------------------


def print_terminal_summary(summary: dict, conclusions: list[str], normalization: dict) -> None:
    print(f"Frames analyzed: {summary['num_frames']}")
    print(f"\nAngular correlation (expert, predicted): {summary['correlation']['angular']}")
    print(f"Linear correlation (expert, predicted): {summary['correlation']['linear']}")
    print(f"MAE linear: {summary['error_metrics']['mae_linear']:.4f}   MAE angular: {summary['error_metrics']['mae_angular']:.4f}")
    print(f"RMSE linear: {summary['error_metrics']['rmse_linear']:.4f}   RMSE angular: {summary['error_metrics']['rmse_angular']:.4f}")

    print("\nAngular classification:")
    print(f"  accuracy: {summary['angular_classification_metrics']['accuracy']}")
    print(f"  balanced accuracy: {summary['angular_classification_metrics']['balanced_accuracy']}")
    print(f"  macro F1: {summary['angular_classification_metrics']['macro_f1']}")

    print("\nStop/motion:")
    stop = summary["stop_motion_confusion"]
    print(f"  expert stop -> predicted stop: {stop['expert_stop_predicted_stop']}")
    print(f"  expert stop -> predicted moving: {stop['expert_stop_predicted_moving']}")
    print(f"  expert moving -> predicted stop: {stop['expert_moving_predicted_stop']}")
    print(f"  expert moving -> predicted moving: {stop['expert_moving_predicted_moving']}")
    print(f"  stop precision/recall/F1: {stop['precision']}/{stop['recall']}/{stop['f1']}")

    print("\nFailure category counts:", summary["failure_category_counts"])

    print("\nNormalization metadata:")
    if normalization["found"]:
        print(f"  source: {normalization['source_file']}")
        print(f"  dataset names found in buffers: {normalization['dataset_names_found']}")
        if normalization.get("warning"):
            print(f"  {normalization['warning']}")
    else:
        print(f"  NOT FOUND: {normalization['reason']}")

    if conclusions:
        print("\nDiagnostic conclusions (indicators, not certain root causes):")
        for c in conclusions:
            print(f"  ! {c}")
    else:
        print("\nNo automatic diagnostic conclusions triggered at the configured thresholds.")


# --- CLI ------------------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--failure-analysis", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    failure_analysis_path = args.failure_analysis or (args.evaluation_dir / "failure_analysis.csv")
    summary_path = args.summary or (args.evaluation_dir / "summary.json")
    output_dir = args.output or (args.evaluation_dir / "prediction_analysis")

    if not failure_analysis_path.is_file():
        print(f"CONFIGURATION ERROR: failure_analysis.csv not found: {failure_analysis_path}")
        return 2
    try:
        rows = load_predictions(failure_analysis_path)
    except MissingPredictionColumnsError as exc:
        print(f"CONFIGURATION ERROR: {exc}")
        return 2
    if not rows:
        print(f"CONFIGURATION ERROR: {failure_analysis_path} has no data rows.")
        return 2

    eval_summary_data = {}
    if summary_path.is_file():
        try:
            eval_summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"WARNING: could not read {summary_path}: {exc} (continuing without it)")

    thresholds = Thresholds()
    summary = build_summary(rows, thresholds)
    episode_rows = per_episode_analysis(rows, thresholds)
    conclusions = diagnostic_conclusions(summary)
    normalization = inspect_normalization_metadata(eval_summary_data.get("checkpoint_dir"))
    summary["normalization_metadata"] = normalization
    summary["diagnostic_conclusions"] = conclusions

    ensure_dir(output_dir)
    write_json(summary, output_dir / "prediction_analysis_summary.json")
    write_csv_table(
        episode_rows, output_dir / "prediction_analysis_by_episode.csv",
        fieldnames=["episode_index", "frame_count", "angular_accuracy", "stop_recall", "stop_precision",
                   "linear_mae", "angular_mae", "expert_right_pct", "expert_straight_pct", "expert_left_pct",
                   "predicted_right_pct", "predicted_straight_pct", "predicted_left_pct"],
    )
    write_confusion_matrix_csv(summary["angular_confusion_matrix"], ANGULAR_LABELS, output_dir / "angular_confusion_matrix.csv")
    write_confusion_matrix_csv(summary["linear_confusion_matrix"], LINEAR_LABELS, output_dir / "motion_confusion_matrix.csv")

    report_path = build_report_html(summary, rows, episode_rows, output_dir)

    print_terminal_summary(summary, conclusions, normalization)
    print(f"\nWrote: {output_dir / 'prediction_analysis_summary.json'}")
    print(f"Wrote: {output_dir / 'prediction_analysis_by_episode.csv'}")
    print(f"Wrote: {output_dir / 'angular_confusion_matrix.csv'}")
    print(f"Wrote: {output_dir / 'motion_confusion_matrix.csv'}")
    print(f"Wrote: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
