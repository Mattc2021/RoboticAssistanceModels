"""EDA for the PHYSICAL TELEOP dataset only (source == "teleop").

    python scripts/run_physical_teleop_eda.py \\
        --episodes-dir datasets/custom/vla/rover_episodes/<collection_name> \\
        --splits datasets/custom/vla/splits/<collection_name>.yaml \\
        --alignment-report datasets/custom/vla/rover_episodes/<collection_name>/alignment_report.json \\
        --session-summary datasets/raw/teleop/<session_id>/session_summary.json \\
        --output outputs/eda/physical_teleop/<run_name>

Every table and plot this script writes is PHYSICAL TELEOP DATA only. It
refuses to run (exit 2) unless every episode under --episodes-dir has
metadata.source == "teleop" -- a physical result must never silently pick
up synthetic_fixture or legacy-simulation episodes (see docs/vla.md's
provenance table). Comparing across sources is a separate, explicitly
labelled analysis, never this script.

Run this after the pilot physical collection (Stage B in
docs/teleop_collection.md) and review it before larger collection or training.
"""
# TODO(DATA): The wheel-velocity plots and stats below assume schema 2.0's
# left/right wheel-velocity action. Current physical data is schema 3.0
# ([linear_velocity_mps, angular_velocity_radps] action, raw ODrive turns/s
# state), so those sections report nothing useful for it. Either make this
# script schema-3.0-aware or retire it in favor of
# scripts/analyze_vla_action_distribution.py, which already handles 3.0.
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis import vla_eda
from analysis.common import DataQualityIssue, ensure_dir, write_csv_table, write_data_quality_csv, write_json

LABEL = "PHYSICAL TELEOP DATA"


def _check_all_teleop(episodes_dir: Path, allow_mixed_source: bool) -> list[str]:
    non_teleop = []
    for episode_dir in vla_eda.discover_rover_episode_dirs(episodes_dir):
        import yaml

        raw = yaml.safe_load((episode_dir / "metadata.yaml").read_text(encoding="utf-8"))
        source = raw.get("metadata", {}).get("source")
        if source != "teleop":
            non_teleop.append((episode_dir.name, source))
    if non_teleop and not allow_mixed_source:
        print(f"REFUSING TO RUN: {len(non_teleop)} episode(s) under {episodes_dir} are not source=='teleop':")
        for name, source in non_teleop:
            print(f"  {name}: source={source!r}")
        print("This script only reports PHYSICAL TELEOP DATA. Pass --allow-mixed-source to override (debug only).")
    return non_teleop


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes-dir", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=None)
    parser.add_argument("--alignment-report", type=Path, default=None, help="alignment_report.json from scripts/promote_teleop_dataset.py")
    parser.add_argument("--session-summary", type=Path, action="append", default=[], help="session_summary.json from a raw collection session; repeatable")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-mixed-source", action="store_true", help="debug only -- do not enforce source=='teleop'")
    args = parser.parse_args()

    non_teleop = _check_all_teleop(args.episodes_dir, args.allow_mixed_source)
    if non_teleop and not args.allow_mixed_source:
        return 2

    tables_dir = ensure_dir(args.output / "tables")
    plots_dir = ensure_dir(args.output / "plots")
    quality_issues: list[DataQualityIssue] = []

    episode_table = vla_eda.build_episode_table(args.episodes_dir)
    if not episode_table:
        print(f"No episodes found under {args.episodes_dir}.")
        return 1
    write_csv_table(episode_table, tables_dir / "physical_episode_summary.csv")

    schema_info = vla_eda.detect_action_schema(args.episodes_dir)
    print(f"[{LABEL}] Action schema: {schema_info.schema}")

    validation = vla_eda.validate_rover_dataset(args.episodes_dir)
    quality_issues.append(DataQualityIssue("physical_teleop_episodes", "validation_errors", validation["errors"],
                                            "ERROR" if validation["errors"] else "INFO", "scripts/validate_vla_dataset.py --teleop"))
    quality_issues.append(DataQualityIssue("physical_teleop_episodes", "validation_warnings", validation["warnings"],
                                            "WARNING" if validation["warnings"] else "INFO", "scripts/validate_vla_dataset.py --teleop"))

    vla_eda.plot_episode_duration_histogram(episode_table, plots_dir / "01_episode_duration.png")
    vla_eda.plot_episode_frame_count_histogram(episode_table, plots_dir / "02_episode_frame_count.png")
    vla_eda.plot_instruction_frequency(episode_table, plots_dir / "03_instruction_frequency.png")
    vla_eda.plot_object_category_distribution(episode_table, plots_dir / "04_object_category_distribution.png")

    object_instance_counts = Counter(e["object_instance_id"] for e in episode_table if e["object_instance_id"])
    success_counts = Counter(e["success"] for e in episode_table)

    all_rows = vla_eda.load_all_step_rows(args.episodes_dir)
    wheel_velocity_stats = vla_eda.wheel_velocity_distribution_stats(all_rows, schema_info)
    wheel_velocity_outliers = vla_eda.wheel_velocity_outliers(all_rows, schema_info)
    vla_eda.plot_left_right_wheel_velocity_distribution(all_rows, schema_info, plots_dir / "05_left_right_wheel_velocity_distribution.png")
    vla_eda.plot_differential_wheel_velocity_distribution(all_rows, schema_info, plots_dir / "06_differential_wheel_velocity_distribution.png")
    vla_eda.plot_left_vs_right_wheel_velocity_scatter(all_rows, schema_info, plots_dir / "07_left_vs_right_wheel_velocity.png")
    corr_v = vla_eda.plot_linear_velocity_vs_mean_wheel_velocity(all_rows, schema_info, plots_dir / "08_linear_velocity_vs_mean_wheel_velocity.png")
    corr_omega = vla_eda.plot_angular_velocity_vs_differential_wheel_velocity(all_rows, schema_info, plots_dir / "09_angular_velocity_vs_differential_wheel_velocity.png")

    balance = vla_eda.action_balance(all_rows, schema_info)
    vla_eda.plot_action_balance(balance, plots_dir / "10_action_balance.png")
    stop_pct = (balance.get("percentages") or {}).get("STOP", 0) or 0

    deltas = vla_eda.all_episode_delta_ts(args.episodes_dir)
    vla_eda.plot_delta_t_distribution(deltas, plots_dir / "11_delta_t_distribution.png")
    delta_stats = {
        "mean_hz": (1.0 / (sum(deltas) / len(deltas))) if deltas else None,
        "median_dt_s": sorted(deltas)[len(deltas) // 2] if deltas else None,
        "max_dt_s": max(deltas) if deltas else None,
    }

    split_summary = {}
    if args.splits is not None:
        split_summary = vla_eda.split_summary(args.episodes_dir, args.splits)
        split_rows = [{"split": name, **stats} for name, stats in split_summary.get("splits", {}).items()]
        write_csv_table(split_rows, tables_dir / "physical_split_summary.csv",
                        fieldnames=["split", "episodes", "frames", "unique_objects", "unique_environments",
                                    "unique_instructions", "success_count", "failure_count"])
        if split_summary.get("splits"):
            vla_eda.plot_split_comparison(split_summary, plots_dir / "12_split_comparison.png")
        quality_issues.append(DataQualityIssue("physical_teleop_splits", "episode_id_leakage", len(split_summary.get("leaked_episode_ids", [])),
                                                "ERROR" if split_summary.get("has_leakage") else "INFO", str(split_summary.get("leaked_episode_ids"))))

    # --- collection-quality signals from promotion/session artifacts (not derivable from promoted episodes alone)
    alignment_totals = None
    if args.alignment_report and args.alignment_report.is_file():
        alignment_totals = json.loads(args.alignment_report.read_text(encoding="utf-8")).get("totals")
        if alignment_totals:
            quality_issues.append(DataQualityIssue("physical_teleop_alignment", "unmatched_camera_frames", alignment_totals.get("unmatched_camera_frames", 0), "INFO", str(args.alignment_report)))
            quality_issues.append(DataQualityIssue("physical_teleop_alignment", "unmatched_state_records", alignment_totals.get("unmatched_state_records", 0), "INFO", str(args.alignment_report)))
            quality_issues.append(DataQualityIssue("physical_teleop_alignment", "unmatched_command_records", alignment_totals.get("unmatched_command_records", 0), "INFO", str(args.alignment_report)))

    session_summaries = []
    dropped_frame_events_total = 0
    for p in args.session_summary:
        if p.is_file():
            s = json.loads(p.read_text(encoding="utf-8"))
            session_summaries.append(s)
            dropped_frame_events_total += s.get("dropped_frame_events", 0) or 0
    if session_summaries:
        quality_issues.append(DataQualityIssue("physical_teleop_sessions", "dropped_frame_events", dropped_frame_events_total, "INFO", str(args.session_summary)))

    write_data_quality_csv(quality_issues, tables_dir / "physical_data_quality.csv")

    summary = {
        "label": LABEL,
        "episodes_dir": str(args.episodes_dir),
        "num_episodes": len(episode_table),
        "num_frames": sum(e["frame_count"] for e in episode_table),
        "action_schema": schema_info.schema,
        "object_category_counts": dict(Counter(e["object_category"] for e in episode_table if e["object_category"])),
        "object_instance_counts": dict(object_instance_counts),
        "success_failure_counts": {str(k): v for k, v in success_counts.items()},
        "wheel_velocity_stats": wheel_velocity_stats,
        "wheel_velocity_outliers": wheel_velocity_outliers,
        "action_balance": balance,
        "stop_percentage": stop_pct,
        "linear_velocity_wheel_velocity_correlation": corr_v,
        "angular_velocity_differential_wheel_velocity_correlation": corr_omega,
        "delta_t_stats": delta_stats,
        "split_summary": split_summary,
        "alignment_totals": alignment_totals,
        "dropped_frame_events_total": dropped_frame_events_total,
        "validation": {"errors": validation["errors"], "warnings": validation["warnings"], "valid": validation["valid"]},
    }
    write_json(summary, args.output / "summary.json")

    print(f"[{LABEL}] {len(episode_table)} episodes, {summary['num_frames']} frames")
    print(f"[{LABEL}] Success/failure counts: {summary['success_failure_counts']}")
    print(f"[{LABEL}] STOP frames: {stop_pct:.1f}%")
    print(f"[{LABEL}] Validation errors: {validation['errors']}   warnings: {validation['warnings']}")
    print(f"[{LABEL}] Summary written: {args.output / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
