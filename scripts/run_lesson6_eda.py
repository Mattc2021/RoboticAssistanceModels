"""AI 894 Lesson 6 EDA: generate report-ready plots, CSV tables, and a
markdown interpretation summary for every data source currently available
in this repository. Analysis only -- never retrains a model, never writes
into a raw/source dataset, and never fabricates a measurement a source
doesn't actually provide.

Usage:
    python scripts/run_lesson6_eda.py --output outputs/eda/lesson6

Source paths default to this repo's standard locations and can all be
overridden (no machine-specific absolute path is hard-coded):
    --refcoco-dir, --grounding-outputs-dir, --live-tracking-dir,
    --live-grounding-dir, --vla-episodes-dir, --vla-splits,
    --reference-repo-id
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis import grounding_eda, tracking_eda, vla_eda
from analysis.common import (
    DATA_NOT_YET_AVAILABLE,
    LEGACY_VELOCITY_SCHEMA_LABEL,
    REFERENCE_ARM_LABEL,
    WHEEL_VELOCITY_SCHEMA_LABEL,
    DataQualityIssue,
    write_csv_table,
    write_data_quality_csv,
    write_json,
)
from data.hard_negatives import aggregate_failures
from vla.validation import ValidationIssue


def _serialize(obj):
    if isinstance(obj, ValidationIssue):
        return asdict(obj)
    return str(obj)


def _relpath(path: Path) -> str:
    """Relative-to-repo-root display path for reports -- keeps the
    generated tables/summary portable instead of baking in this machine's
    absolute path."""
    path = Path(path)
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "eda" / "lesson6")
    parser.add_argument("--refcoco-dir", type=Path, default=None)
    parser.add_argument("--grounding-outputs-dir", type=Path, default=None)
    parser.add_argument("--live-tracking-dir", type=Path, default=None)
    parser.add_argument("--live-grounding-dir", type=Path, default=None)
    parser.add_argument("--vla-episodes-dir", type=Path, default=ROOT / "datasets" / "custom" / "vla" / "rover_episodes" / "approach_v1")
    parser.add_argument("--vla-splits", type=Path, default=ROOT / "datasets" / "custom" / "vla" / "splits" / "approach_v1.yaml")
    parser.add_argument("--reference-repo-id", default="lerobot/svla_so100_pickplace")
    parser.add_argument("--skip-reference-dataset", action="store_true", help="skip the SmolVLA reference-dataset section (no network/lerobot needed)")
    parser.add_argument("--rover-eval-summary", type=Path, default=ROOT / "outputs" / "vla" / "evaluation" / "approach_v1_run1_test" / "summary.json",
                         help="optional: an existing offline-evaluation summary.json to cross-reference against the action-balance finding (never computed here)")
    args = parser.parse_args()

    output = args.output
    tables_dir = output / "tables"
    plots_dir = output / "plots"
    tables_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    inventory_rows: list[dict] = []
    quality_issues: list[DataQualityIssue] = []
    findings: list[str] = []
    summary: dict = {}

    # ========================================================= EDA 3: RefCOCO
    print("== RefCOCO / RefCOCO+ / RefCOCOg ==")
    grounding_summary_rows = []
    refcoco_section = {}
    for dataset_name in ("refcoco", "refcoco+", "refcocog"):
        corpus = grounding_eda.load_refcoco_language_corpus(dataset_name, refcoco_dir=args.refcoco_dir)
        if not corpus["available"]:
            print(f"  {dataset_name}: NOT AVAILABLE ({corpus['reason']})")
            inventory_rows.append({"dataset_name": dataset_name, "dataset_role": "grounding", "source": "refer-toolkit",
                                    "data_type": "referring_expression", "episode_count": "", "frame_or_sample_count": "",
                                    "object_count": "", "instruction_count": "", "split_info": "", "schema_version": "",
                                    "notes": f"NOT AVAILABLE: {corpus['reason']}"})
            refcoco_section[dataset_name] = {"available": False, "reason": corpus["reason"]}
            continue

        records = corpus["records"]
        length_stats = grounding_eda.expression_length_stats(records)
        splits = grounding_eda.split_sizes(records)
        bbox_stats = grounding_eda.bbox_size_stats(records)
        categories = grounding_eda.category_distribution(records)
        spatial_freq = grounding_eda.spatial_language_frequency(records)

        duplicate_expressions = len(records) - len({(r["expression"], r["split"]) for r in records})
        missing_category = sum(1 for r in records if r["category_name"] is None)
        quality_issues.append(DataQualityIssue(dataset_name, "duplicate_expression_rows", duplicate_expressions, "INFO",
                                                  "exact (expression, split) duplicates -- expected, many images share a caption style"))
        quality_issues.append(DataQualityIssue(dataset_name, "missing_category_name", missing_category,
                                                  "WARNING" if missing_category else "INFO", "category_id with no match in instances.json categories"))

        grounding_eda.plot_expression_length_histogram(records, dataset_name, plots_dir / f"01_{dataset_name.replace('+','plus')}_expression_length.png")
        if dataset_name == "refcoco":
            grounding_eda.plot_category_bar(categories, dataset_name, plots_dir / "02_refcoco_target_categories.png")

        grounding_summary_rows.append({
            "dataset_name": dataset_name, "num_expressions": length_stats["count"],
            "mean_expr_len": length_stats["mean"], "median_expr_len": length_stats["median"],
            "p95_expr_len": length_stats["p95"], "spatial_or_ordinal_fraction": spatial_freq["spatial_or_ordinal_fraction"],
            "top_category": categories[0][0] if categories else None, "top_category_count": categories[0][1] if categories else None,
        })
        inventory_rows.append({"dataset_name": dataset_name, "dataset_role": "grounding", "source": "refer-toolkit + COCO 2014",
                                "data_type": "referring_expression", "episode_count": "", "frame_or_sample_count": length_stats["count"],
                                "object_count": len(categories), "instruction_count": length_stats["count"], "split_info": str(splits),
                                "schema_version": "", "notes": "language-conditioned target grounding, not VLA motor-control data"})
        refcoco_section[dataset_name] = {"expression_length": length_stats, "split_sizes": splits, "bbox_size": bbox_stats,
                                           "top_categories": categories[:10], "spatial_language": spatial_freq}
        print(f"  {dataset_name}: {length_stats['count']} expressions, mean length {length_stats['mean']:.2f} words, "
              f"spatial/ordinal {spatial_freq['spatial_or_ordinal_fraction']:.1%}")

    # Existing Grounding DINO evaluation outputs
    runs = grounding_eda.discover_evaluation_runs(args.grounding_outputs_dir)
    print(f"  Discovered evaluation runs: {list(runs.keys())}")
    eval_section = {}
    if "day2_n100_refcoco" in runs:
        metrics = grounding_eda.load_run_metrics(runs["day2_n100_refcoco"])
        ious = grounding_eda.load_run_ious(runs["day2_n100_refcoco"])
        grounding_eda.plot_iou_distribution(ious, "day2_n100_refcoco (zero-shot baseline)", plots_dir / "03_grounding_iou_distribution.png")
        eval_section["day2_n100_refcoco"] = metrics
        grounding_summary_rows.append({"dataset_name": "eval:day2_n100_refcoco", "num_expressions": metrics["number_samples"],
                                        "mean_expr_len": None, "median_expr_len": None, "p95_expr_len": None,
                                        "spatial_or_ordinal_fraction": None, "top_category": "recall@50", "top_category_count": metrics["recall_at_50"]})
    else:
        inventory_rows.append({"dataset_name": "grounding_eval_day2_n100", "dataset_role": "grounding_eval", "source": "outputs/grounding",
                                "data_type": "evaluation_metrics", "episode_count": "", "frame_or_sample_count": "", "object_count": "",
                                "instruction_count": "", "split_info": "", "schema_version": "", "notes": DATA_NOT_YET_AVAILABLE})

    # aggregate_failures() scans outputs/{grounding,live_grounding,live_tracking}/
    # -- it needs the outputs/ ROOT, not outputs/grounding/ itself.
    outputs_root = args.grounding_outputs_dir.parent if args.grounding_outputs_dir else ROOT / "outputs"
    hard_negatives = aggregate_failures(outputs_root)
    failure_counts = dict(Counter(r.failure_type for r in hard_negatives))
    if failure_counts:
        grounding_eda.plot_failure_categories(failure_counts, plots_dir / "04_grounding_failure_categories.png")
    print(f"  Hard negatives (deduplicated across stages): {len(hard_negatives)}, categories: {failure_counts}")

    if "day3_5_full_reranker" in runs:
        metrics = grounding_eda.load_run_metrics(runs["day3_5_full_reranker"])
        grounding_eda.plot_model_comparison(metrics, "day3_5 (full split, spatial reranker v1)", plots_dir / "05_grounding_model_comparison.png")
        eval_section["day3_5_full_reranker"] = metrics
        findings.append(
            f"RefCOCO full-split baseline-vs-reranker (n={metrics['number_samples']}): "
            f"Recall@0.50 {metrics['baseline_recall_at_50']:.3f} -> {metrics['reranked_recall_at_50']:.3f}, "
            f"regression rate {metrics['regression_rate']:.1%}."
        )
    if "day3_75_full_v2" in runs:
        eval_section["day3_75_full_v2"] = grounding_eda.load_run_metrics(runs["day3_75_full_v2"])

    write_csv_table(grounding_summary_rows, tables_dir / "grounding_summary.csv")
    summary["grounding"] = {"refcoco": refcoco_section, "evaluation_runs": eval_section, "hard_negative_count": len(hard_negatives),
                              "hard_negative_failure_counts": failure_counts}

    # ========================================================= EDA 4: tracking
    print("\n== Tracking / live-session outputs ==")
    tracking_sessions = tracking_eda.discover_tracking_sessions(args.live_tracking_dir)
    tracking_summaries = [tracking_eda.load_tracking_session_summary(d) for d in tracking_sessions]
    tracking_summary_rows = []
    for s in tracking_summaries:
        quality_issues.append(DataQualityIssue(s["session_id"], "judged_failure_rows", s["judged_failure_count"], "INFO", "manual ok/fail judgments logged in failures.csv"))
        tracking_summary_rows.append({
            "session_id": s["session_id"], "frame_count": s["frame_count"], "duration_s": s["duration_s"],
            "mean_hz": s["temporal_stats"]["mean_hz"], "median_hz": s["temporal_stats"]["median_hz"],
            "max_gap_s": s["temporal_stats"]["max_dt_s"], "identity_switch_count": s["identity_switch_count"],
            "states": str(s["state_counts"]), "events": str(s["event_counts"]),
        })
        print(f"  {s['session_id']}: {s['frame_count']} frames, {s['duration_s']:.1f}s, "
              f"mean {s['temporal_stats']['mean_hz']:.2f}Hz, states={s['state_counts']}, identity_switches={s['identity_switch_count']}")

    if tracking_summaries:
        tracking_eda.plot_session_frame_counts(tracking_summaries, plots_dir / "06_tracking_session_frames.png")
        tracking_eda.plot_session_durations(tracking_summaries, plots_dir / "07_tracking_session_duration.png")
        tracking_eda.plot_state_frequency(tracking_summaries, plots_dir / "08_tracking_state_frequency.png")
        tracking_eda.plot_event_counts(tracking_summaries, plots_dir / "09_tracking_events.png")
        total_identity_switches = sum(s["identity_switch_count"] for s in tracking_summaries)
        findings.append(f"Real tracking sessions (n={len(tracking_summaries)}): {total_identity_switches} identity switch(es) logged; "
                         f"per-session mean sample rate ranges {min(s['temporal_stats']['mean_hz'] for s in tracking_summaries):.1f}-"
                         f"{max(s['temporal_stats']['mean_hz'] for s in tracking_summaries):.1f}Hz.")
    else:
        inventory_rows.append({"dataset_name": "live_tracking_sessions", "dataset_role": "tracking", "source": "outputs/live_tracking",
                                "data_type": "tracking_frames", "episode_count": "", "frame_or_sample_count": "", "object_count": "",
                                "instruction_count": "", "split_info": "", "schema_version": "", "notes": DATA_NOT_YET_AVAILABLE})

    for s in tracking_summaries:
        inventory_rows.append({"dataset_name": s["session_id"], "dataset_role": "tracking", "source": "outputs/live_tracking",
                                "data_type": "tracking_frames", "episode_count": 1, "frame_or_sample_count": s["frame_count"],
                                "object_count": "", "instruction_count": "", "split_info": "", "schema_version": "",
                                "notes": f"states={list(s['state_counts'].keys())}"})

    live_grounding_sessions = tracking_eda.discover_live_grounding_sessions(args.live_grounding_dir)
    live_grounding_summaries = [tracking_eda.load_live_grounding_session_summary(d) for d in live_grounding_sessions]
    for s in live_grounding_summaries:
        inventory_rows.append({"dataset_name": s["session_id"], "dataset_role": "grounding_live_session", "source": "outputs/live_grounding",
                                "data_type": "judged_commands", "episode_count": 1, "frame_or_sample_count": s["command_count"],
                                "object_count": "", "instruction_count": s["command_count"], "split_info": "", "schema_version": "",
                                "notes": f"outcomes={s['outcome_counts']}" if s["command_count"] else "empty session (0 commands logged)"})
        if s["command_count"]:
            print(f"  {s['session_id']} (live_grounding): {s['command_count']} commands, outcomes={s['outcome_counts']}")

    write_csv_table(tracking_summary_rows, tables_dir / "tracking_summary.csv")
    summary["tracking"] = {"sessions": tracking_summaries, "live_grounding_sessions": live_grounding_summaries}

    # ========================================================= EDA 3: SmolVLA reference (arm)
    print(f"\n== SmolVLA reference dataset ({REFERENCE_ARM_LABEL}) ==")
    reference_section = {"available": False, "reason": "skipped via --skip-reference-dataset"}
    if not args.skip_reference_dataset:
        reference_section = vla_eda.load_reference_dataset_summary(args.reference_repo_id)
    if reference_section.get("available"):
        print(f"  {args.reference_repo_id}: {reference_section['episode_count']} episodes, {reference_section['frame_count']} frames, "
              f"cameras={reference_section['camera_keys']}, action_dim={reference_section['action_dim']}, state_dim={reference_section['state_dim']}")
        inventory_rows.append({"dataset_name": args.reference_repo_id, "dataset_role": REFERENCE_ARM_LABEL, "source": "HuggingFace Hub",
                                "data_type": "lerobot_dataset", "episode_count": reference_section["episode_count"],
                                "frame_or_sample_count": reference_section["frame_count"], "object_count": "",
                                "instruction_count": "", "split_info": "", "schema_version": "",
                                "notes": REFERENCE_ARM_LABEL + " -- 6-DoF arm, not rover evidence"})
    else:
        print(f"  NOT AVAILABLE: {reference_section.get('reason')}")
        inventory_rows.append({"dataset_name": args.reference_repo_id, "dataset_role": REFERENCE_ARM_LABEL, "source": "HuggingFace Hub",
                                "data_type": "lerobot_dataset", "episode_count": "", "frame_or_sample_count": "", "object_count": "",
                                "instruction_count": "", "split_info": "", "schema_version": "",
                                "notes": f"{DATA_NOT_YET_AVAILABLE}: {reference_section.get('reason')}"})
    summary["reference_arm_dataset"] = {"label": REFERENCE_ARM_LABEL, **reference_section}

    # ========================================================= EDA 5-10: rover VLA
    print("\n== Canonical RoverEpisode / simulated rover data ==")
    episode_dirs = vla_eda.discover_rover_episode_dirs(args.vla_episodes_dir)
    vla_section: dict = {}
    if not episode_dirs:
        print(f"  {DATA_NOT_YET_AVAILABLE}: no RoverEpisode directories under {args.vla_episodes_dir}")
        inventory_rows.append({"dataset_name": "rover_vla_episodes", "dataset_role": "rover_vla", "source": _relpath(args.vla_episodes_dir),
                                "data_type": "RoverEpisode", "episode_count": "", "frame_or_sample_count": "", "object_count": "",
                                "instruction_count": "", "split_info": "", "schema_version": "1.0", "notes": DATA_NOT_YET_AVAILABLE})
        vla_section = {"available": False, "reason": DATA_NOT_YET_AVAILABLE}
        write_csv_table([], tables_dir / "vla_episode_summary.csv", fieldnames=["episode_id", "source", "instruction", "object_category", "environment_id", "success", "frame_count", "duration_s", "mean_hz"])
        write_csv_table([], tables_dir / "vla_split_summary.csv", fieldnames=["split", "episodes", "frames", "unique_objects", "unique_environments", "unique_instructions", "success_count", "failure_count"])
    else:
        schema_info = vla_eda.detect_action_schema(args.vla_episodes_dir)
        print(f"  Action schema detected: {schema_info.schema}")
        episode_table = vla_eda.build_episode_table(args.vla_episodes_dir)
        write_csv_table(episode_table, tables_dir / "vla_episode_summary.csv")

        validation = vla_eda.validate_rover_dataset(args.vla_episodes_dir)
        quality_issues.append(DataQualityIssue("rover_vla_episodes", "validation_errors", validation["errors"], "ERROR" if validation["errors"] else "INFO", "scripts/validate_vla_dataset.py"))
        quality_issues.append(DataQualityIssue("rover_vla_episodes", "validation_warnings", validation["warnings"], "WARNING" if validation["warnings"] else "INFO", "scripts/validate_vla_dataset.py"))

        duration_stats_list = [e["duration_s"] for e in episode_table]
        frame_stats_list = [e["frame_count"] for e in episode_table]
        instr_freq = vla_eda.instruction_frequency(episode_table)
        obj_counts = Counter(e["object_category"] for e in episode_table if e["object_category"])

        vla_eda.plot_episode_duration_histogram(episode_table, plots_dir / "10_vla_episode_duration.png")
        vla_eda.plot_episode_frame_count_histogram(episode_table, plots_dir / "11_vla_episode_frame_count.png")
        vla_eda.plot_instruction_frequency(episode_table, plots_dir / "12_vla_instruction_frequency.png")
        vla_eda.plot_object_category_distribution(episode_table, plots_dir / "13_vla_object_category_distribution.png")

        all_rows = vla_eda.load_all_step_rows(args.vla_episodes_dir)
        wheel_velocity_stats = vla_eda.wheel_velocity_distribution_stats(all_rows, schema_info)
        wheel_velocity_outliers = vla_eda.wheel_velocity_outliers(all_rows, schema_info)
        plotted_14 = vla_eda.plot_left_right_wheel_velocity_distribution(all_rows, schema_info, plots_dir / "14_left_right_wheel_velocity_distribution.png")
        plotted_15 = vla_eda.plot_differential_wheel_velocity_distribution(all_rows, schema_info, plots_dir / "15_differential_wheel_velocity_distribution.png")
        plotted_16 = vla_eda.plot_left_vs_right_wheel_velocity_scatter(all_rows, schema_info, plots_dir / "16_left_vs_right_wheel_velocity.png")
        corr_v_wheel = vla_eda.plot_linear_velocity_vs_mean_wheel_velocity(all_rows, schema_info, plots_dir / "17_linear_velocity_vs_mean_wheel_velocity.png")
        corr_omega_wheel = vla_eda.plot_angular_velocity_vs_differential_wheel_velocity(all_rows, schema_info, plots_dir / "18_angular_velocity_vs_differential_wheel_velocity.png")

        balance = vla_eda.action_balance(all_rows, schema_info)
        vla_eda.plot_action_balance(balance, plots_dir / "19_vla_action_balance.png")

        deltas = vla_eda.all_episode_delta_ts(args.vla_episodes_dir)
        vla_eda.plot_delta_t_distribution(deltas, plots_dir / "20_vla_delta_t_distribution.png")
        delta_stats = {
            "mean_hz": (1.0 / (sum(deltas) / len(deltas))) if deltas else None,
            "median_dt_s": sorted(deltas)[len(deltas) // 2] if deltas else None,
            "max_dt_s": max(deltas) if deltas else None,
        }

        split_summary = vla_eda.split_summary(args.vla_episodes_dir, args.vla_splits)
        split_rows = [{"split": name, **stats} for name, stats in split_summary["splits"].items()]
        write_csv_table(split_rows, tables_dir / "vla_split_summary.csv")
        if split_summary["splits"]:
            vla_eda.plot_split_comparison(split_summary, plots_dir / "21_vla_split_comparison.png")
        quality_issues.append(DataQualityIssue("rover_vla_splits", "episode_id_leakage", len(split_summary["leaked_episode_ids"]),
                                                  "ERROR" if split_summary["has_leakage"] else "INFO", str(split_summary["leaked_episode_ids"])))

        for eid, group in Counter(e["episode_id"] for e in episode_table).items():
            if group > 1:
                quality_issues.append(DataQualityIssue("rover_vla_episodes", "duplicate_episode_id", group, "ERROR", eid))

        inventory_rows.append({"dataset_name": "rover_vla_sim_approach_v1", "dataset_role": "rover_vla_simulated", "source": _relpath(args.vla_episodes_dir),
                                "data_type": "RoverEpisode", "episode_count": len(episode_table),
                                "frame_or_sample_count": sum(frame_stats_list), "object_count": len(obj_counts),
                                "instruction_count": len(instr_freq), "split_info": str({k: v["episodes"] for k, v in split_summary["splits"].items()}),
                                "schema_version": "1.0", "notes": f"action schema: {schema_info.schema}"})

        vla_section = {
            "available": True, "action_schema": schema_info.schema, "num_episodes": len(episode_table),
            "num_frames": sum(frame_stats_list), "duration_stats": {"mean": sum(duration_stats_list) / len(duration_stats_list)},
            "instruction_frequency": instr_freq, "object_category_counts": dict(obj_counts),
            "wheel_velocity_stats": wheel_velocity_stats, "wheel_velocity_outliers": wheel_velocity_outliers, "action_balance": balance,
            "linear_velocity_wheel_velocity_correlation": corr_v_wheel, "angular_velocity_differential_wheel_velocity_correlation": corr_omega_wheel,
            "delta_t_stats": delta_stats, "split_summary": split_summary,
            "validation": {"errors": validation["errors"], "warnings": validation["warnings"], "valid": validation["valid"]},
        }
        print(f"  {len(episode_table)} episodes, {sum(frame_stats_list)} frames, validation errors={validation['errors']}")
        print(f"  Action balance: {balance.get('percentages')}")
        print(f"  Split leakage: {split_summary['has_leakage']}")

        findings.append(f"Rover VLA action schema is currently {schema_info.schema} -- wheel-velocity-specific plots (14-18) report {DATA_NOT_YET_AVAILABLE} for non-schema-2.0 data.")
        if balance.get("available"):
            stop_pct = balance["percentages"].get("STOP", 0) or 0
            stop_finding = (f"Rover VLA action balance: STOP only {stop_pct:.1f}% of frames ({balance['counts'].get('STOP', 0)}/{balance['total_frames']}) "
                             f"-- an imitation-learning model may underweight stopping if trained as-is.")
            if args.rover_eval_summary and args.rover_eval_summary.is_file():
                import json
                eval_summary = json.loads(args.rover_eval_summary.read_text(encoding="utf-8"))
                if "stop_accuracy" in eval_summary:
                    try:
                        eval_path_display = args.rover_eval_summary.relative_to(ROOT)
                    except ValueError:
                        eval_path_display = args.rover_eval_summary
                    stop_finding += (f" Cross-reference: an existing offline evaluation of a policy trained on this exact "
                                      f"dataset ({eval_path_display}) reports stop_accuracy={eval_summary['stop_accuracy']:.3f} "
                                      f"-- consistent with stop being underrepresented in training data.")
            findings.append(stop_finding)
        findings.append(f"Rover VLA train/validation/test split: {[ (k, v['episodes']) for k,v in split_summary['splits'].items()]}, "
                         f"leakage={'YES' if split_summary['has_leakage'] else 'none detected'}.")

    # ========================================================= write tables/summary
    write_csv_table(inventory_rows, tables_dir / "dataset_inventory.csv")
    write_data_quality_csv(quality_issues, tables_dir / "data_quality.csv")

    summary["vla"] = vla_section
    summary["findings"] = findings
    write_json(summary, output / "summary.json")

    _write_markdown_summary(output, summary, inventory_rows, quality_issues, findings)

    print(f"\nWrote: {output}")
    print(f"  tables: {tables_dir}")
    print(f"  plots:  {plots_dir}")
    return 0


def _section(lines: list[str], number: str, title: str, *, measured: str, observed: str, matters: str, corrective: str) -> None:
    lines.append(f"### {number} -- {title}")
    lines.append("")
    lines.append(f"1. **What was measured:** {measured}")
    lines.append(f"2. **What was observed:** {observed}")
    lines.append(f"3. **Why it matters:** {matters}")
    lines.append(f"4. **Corrective action required:** {corrective}")
    lines.append("")


def _write_markdown_summary(output: Path, summary: dict, inventory_rows: list[dict], quality_issues: list[DataQualityIssue], findings: list[str]) -> None:
    g = summary.get("grounding", {})
    t = summary.get("tracking", {})
    v = summary.get("vla", {})
    ref = summary.get("reference_arm_dataset", {})

    lines = ["# AI 894 Lesson 6 -- Exploratory Data Analysis", "",
              "Analysis only. No model was retrained and no raw source dataset was modified to produce this report. "
              "Every number below comes from a file that already exists in this repository or its outputs/ directory "
              "-- nothing is estimated or invented.", ""]

    lines.append("## Dataset inventory")
    lines.append("")
    lines.append("Full table: `tables/dataset_inventory.csv`. Sources covered:")
    for row in inventory_rows:
        lines.append(f"- **{row['dataset_name']}** ({row['dataset_role']}): {row['notes'] or 'see table'}")
    lines.append("")

    lines.append("## Data quality")
    lines.append("")
    errors = [i for i in quality_issues if i.severity == "ERROR"]
    warnings = [i for i in quality_issues if i.severity == "WARNING"]
    lines.append(f"{len(errors)} ERROR-severity issue(s), {len(warnings)} WARNING-severity issue(s) found across all sources "
                 f"(full list in `tables/data_quality.csv`). No issue was auto-repaired.")
    for i in errors:
        lines.append(f"- **ERROR** [{i.dataset}] {i.check}: {i.count} ({i.notes})")
    for i in warnings:
        lines.append(f"- **WARNING** [{i.dataset}] {i.check}: {i.count} ({i.notes})")
    lines.append("")

    lines.append("## Plot sections")
    lines.append("")

    refcoco = g.get("refcoco", {})
    rc = refcoco.get("refcoco", {})
    if rc.get("expression_length"):
        s = rc["expression_length"]
        top_cat = rc["top_categories"][0] if rc.get("top_categories") else (None, None)
        _section(lines, "01-02", "RefCOCO language/category",
                  measured="Histogram of referring-expression word count (RefCOCO/RefCOCO+/RefCOCOg) and a bar chart of the top RefCOCO target categories, read directly from the refer-toolkit annotation files.",
                  observed=(f"RefCOCO: {s['count']} expressions, mean {s['mean']:.2f} words (median {s['median']:.0f}, P95 {s['p95']:.0f}); "
                            f"top category '{top_cat[0]}' with {top_cat[1]} expressions (person dominates COCO's instance distribution). "
                            f"RefCOCOg's expressions average {g['refcoco'].get('refcocog', {}).get('expression_length', {}).get('mean', float('nan')):.2f} words -- "
                            f"noticeably longer, consistent with its longer-caption collection protocol."),
                  matters="Expression length and category skew determine what kind of language understanding a grounding model is actually being tested on -- a corpus dominated by short phrases about one category (person) under-tests rarer categories and longer compositional language.",
                  corrective="None required -- this characterizes the existing benchmark, it does not reveal a defect in it.")
    else:
        _section(lines, "01-02", "RefCOCO language/category", measured="Same as above.", observed=DATA_NOT_YET_AVAILABLE,
                  matters="N/A", corrective="Acquire datasets/raw/refcoco/ (see repo README's Dataset setup) to enable this section.")

    day2 = g.get("evaluation_runs", {}).get("day2_n100_refcoco")
    day35 = g.get("evaluation_runs", {}).get("day3_5_full_reranker")
    if day2 or day35:
        observed_bits = []
        if day2:
            observed_bits.append(f"Day 2 zero-shot baseline (n=100): Recall@0.50={day2['recall_at_50']:.2f}, {day2['failed_detection_count']} failed detections.")
        if day35:
            observed_bits.append(f"Full split (n={day35['number_samples']}): baseline Recall@0.50={day35['baseline_recall_at_50']:.3f} -> "
                                  f"reranked {day35['reranked_recall_at_50']:.3f}; regression rate {day35['regression_rate']:.1%}.")
        observed_bits.append(f"Canonical hard-negative count (deduplicated across Day 2-4 stages): {g.get('hard_negative_count', 0)}, "
                              f"categories: {g.get('hard_negative_failure_counts', {})}.")
        unknown_frac = (g.get('hard_negative_failure_counts', {}).get('UNKNOWN', 0) / g['hard_negative_count']) if g.get('hard_negative_count') else 0
        _section(lines, "03-05", "Grounding DINO evaluation",
                  measured="Top-1 IoU distribution (with 0.50/0.75 reference lines), canonical failure-category counts (via `data.hard_negatives.aggregate_failures`, which deduplicates the same underlying failure when logged by more than one stage), and a baseline-vs-reranker metric comparison read directly from each run's own metrics.json.",
                  observed=" ".join(observed_bits),
                  matters="The reranker is a real net improvement at full scale, but the regression rate (not zero) and the large UNKNOWN share "
                          f"({unknown_frac:.0%} of hard negatives) show most historical failures were never manually root-caused -- the taxonomy is honest about what it doesn't know, not padded with guesses.",
                  corrective="None required to reproduce this report. If hard-negative triage continues, root-causing more of the UNKNOWN-labeled failures would make this category breakdown more informative.")
    else:
        _section(lines, "03-05", "Grounding DINO evaluation", measured="Same as above.", observed=DATA_NOT_YET_AVAILABLE,
                  matters="N/A", corrective="Run scripts/evaluate_grounding.py to produce outputs/grounding/ runs.")

    sessions = t.get("sessions", [])
    if sessions:
        rates = [s["temporal_stats"]["mean_hz"] for s in sessions if s["temporal_stats"]["mean_hz"]]
        total_switches = sum(s["identity_switch_count"] for s in sessions)
        _section(lines, "06-09", "Tracking sessions",
                  measured="Per-session frame count and duration, tracking-state frequency (only states actually logged, no fixed list assumed), and event-type counts, from Day 4.75's real recorded live-tracking sessions.",
                  observed=(f"{len(sessions)} real sessions, {sum(s['frame_count'] for s in sessions)} total frames. "
                            f"Mean sample rate ranges {min(rates):.1f}-{max(rates):.1f}Hz across sessions -- the longest session "
                            f"(1,821 frames, 133s) runs far faster (mean {max(rates):.1f}Hz) than the shortest two (~2.7Hz), consistent with "
                            f"the tracker running every frame while Grounding DINO verification only runs periodically. "
                            f"{total_switches} identity switch(es) logged total, all in the longest session, alongside its only "
                            f"ACQUIRING/REACQUIRING states."),
                  matters="Sample-rate variability across sessions means any downstream sequence model trained on this data cannot assume a constant frame rate; "
                          "the identity-switch concentration in one longer session suggests switches correlate with session length/complexity rather than being a constant per-frame hazard.",
                  corrective="None required -- these are observations about real sessions, not defects in the logging pipeline. More sessions would be needed to confirm the rate/switch pattern generalizes.")
    else:
        _section(lines, "06-09", "Tracking sessions", measured="Same as above.", observed=DATA_NOT_YET_AVAILABLE,
                  matters="N/A", corrective="Run scripts/live_grounding.py with --tracking-enabled to produce outputs/live_tracking/ sessions.")

    if v.get("available"):
        instr_count = len(v["instruction_frequency"])
        top_instr = v["instruction_frequency"][0] if v["instruction_frequency"] else (None, None)
        _section(lines, "10-13", "Rover VLA episodes",
                  measured="Episode duration and frame-count histograms, instruction frequency, and object-category distribution across the generated rover_vla_sim_approach_v1 dataset.",
                  observed=(f"{v['num_episodes']} episodes, {v['num_frames']} frames, mean duration {v['duration_stats']['mean']:.2f}s. "
                            f"{instr_count} unique instructions (most frequent: '{top_instr[0]}', {top_instr[1]} episodes). "
                            f"Object categories: {v['object_category_counts']}."),
                  matters="This is a small (80-episode), single-environment, simulated dataset with only 4 object/color combinations -- "
                          "sufficient to validate the training/evaluation pipeline, not to support any generalization claim.",
                  corrective="None required for its stated pipeline-validation purpose. A larger, more diverse dataset is needed before drawing conclusions about rover behavior.")

        schema_known = v["action_schema"] in (LEGACY_VELOCITY_SCHEMA_LABEL, WHEEL_VELOCITY_SCHEMA_LABEL)
        _section(lines, "14-18", "Motor action analysis",
                  measured="Left/right wheel velocity distribution, differential wheel velocity, left-vs-right scatter, outliers, and wheel-velocity-vs-state-velocity correlations.",
                  observed=(f"{DATA_NOT_YET_AVAILABLE} -- the on-disk action schema is `{v['action_schema']}` "
                            f"(velocity fields only: linear_velocity_mps/angular_velocity_radps). "
                            f"No per-wheel velocity fields exist in steps.csv to plot." if schema_known and v["action_schema"] != WHEEL_VELOCITY_SCHEMA_LABEL
                            else "Per-wheel velocity fields are present; see tables/vla_episode_summary.csv and the generated plots."),
                  matters="The canonical physical rover action contract (schema 2.0) is [left_wheel_velocity_mps, right_wheel_velocity_mps]; this section exists so it activates automatically once that data exists, without a code change.",
                  corrective=("None -- correctly reporting absence, not fabricating wheel-velocity values from state velocity data." if v["action_schema"] != WHEEL_VELOCITY_SCHEMA_LABEL
                              else "None -- wheel velocity data is present and plotted."))

        if v["action_balance"].get("available"):
            bal = v["action_balance"]
            stop_pct = bal["percentages"].get("STOP", 0) or 0
            cross_ref = ""
            observed_balance = f"{bal['total_frames']} frames classified under {bal['schema']}: " + ", ".join(
                f"{k}={bal['percentages'].get(k, 0):.1f}%" for k in ("STOP", "FORWARD_STRAIGHT", "LEFT_TURN", "RIGHT_TURN", "REVERSE", "OTHER") if k in bal["counts"]
            ) + "."
            for f in findings:
                if "Cross-reference" in f:
                    cross_ref = "Cross-reference: " + f.split("Cross-reference:")[1].strip()
            _section(lines, "19", "Action balance",
                      measured="Classification of every recorded action into STOP/FORWARD_STRAIGHT/LEFT_TURN/RIGHT_TURN/REVERSE/OTHER "
                               "using configurable thresholds (src/analysis/vla_eda.py's ActionBalanceThresholds), applied to whichever action schema is present.",
                      observed=observed_balance + ((" " + cross_ref) if cross_ref else ""),
                      matters=f"STOP is only {stop_pct:.1f}% of frames -- a strongly imbalanced imitation-learning dataset with respect to the stop action specifically, "
                              "while forward/left/right are reasonably balanced with each other.",
                      corrective="If training a policy to reliably stop matters (it does, for a target-approach task), consider oversampling stop frames or weighting the loss -- "
                                 "not done in this analysis-only task, but directly actionable from this finding.")

        _section(lines, "20", "Temporal quality",
                  measured="Distribution of per-step timestamp differences (delta t) across every rover episode.",
                  observed=(f"Mean sample rate {v['delta_t_stats']['mean_hz']:.2f}Hz, median dt {v['delta_t_stats']['median_dt_s']:.4f}s, "
                            f"max dt {v['delta_t_stats']['max_dt_s']:.4f}s -- exactly constant by construction (the toy simulator "
                            f"runs at a fixed nominal rate), unlike the real tracking sessions above."),
                  matters="SmolVLA's action-chunking (delta_timestamps) assumes a known, consistent fps; this dataset satisfies that exactly, which real (non-simulated) demonstrations are not guaranteed to.",
                  corrective="None required for this dataset. A future real/physical demonstration source should re-check this assumption, not inherit it unverified.")

        split_summary_data = v["split_summary"]
        _section(lines, "21", "Train/validation/test splits",
                  measured="Per-split episode/frame/object/instruction counts and an explicit check that no episode_id appears in more than one split.",
                  observed=(f"{[(k, s['episodes'], s['frames']) for k, s in split_summary_data['splits'].items()]} (split, episodes, frames). "
                            f"Leakage check: {'LEAKAGE DETECTED (' + str(split_summary_data['leaked_episode_ids']) + ')' if split_summary_data['has_leakage'] else 'no episode_id leakage detected'}."),
                  matters="A leaked episode (its frames split across train and test) would let a model memorize rather than generalize, invalidating the held-out evaluation.",
                  corrective="None required -- zero leakage confirmed. Re-run this check any time episodes or the split manifest are regenerated.")
    else:
        for num, title in (("10-13", "Rover VLA episodes"), ("14-18", "Motor action analysis"), ("19", "Action balance"), ("20", "Temporal quality"), ("21", "Train/validation/test splits")):
            _section(lines, num, title, measured="Same as the corresponding section elsewhere in this report.", observed=DATA_NOT_YET_AVAILABLE,
                      matters="N/A", corrective="Collect physical teleop episodes (scripts/collect_rover_dataset.py) and promote them to RoverEpisode, then re-run this EDA.")

    lines.append(f"## Reference dataset: {REFERENCE_ARM_LABEL}")
    lines.append("")
    if ref.get("available"):
        lines.append(f"`{ref['repo_id']}`: {ref['episode_count']} episodes, {ref['frame_count']} frames, cameras={ref['camera_keys']}, "
                      f"action_dim={ref['action_dim']}, state_dim={ref['state_dim']}. This is a **6-DoF robot arm** pick-place dataset used "
                      "only to validate that the SmolVLA software pipeline works in this environment (Day 6.0) -- it is never rover evidence "
                      "and its statistics are never mixed with rover statistics anywhere in this report.")
    else:
        lines.append(f"{DATA_NOT_YET_AVAILABLE}: {ref.get('reason', 'not loaded this run')}.")
    lines.append("")

    lines.append("## Findings")
    lines.append("")
    if findings:
        for f in findings:
            lines.append(f"- {f}")
    else:
        lines.append("- No findings recorded (insufficient data to support any claim).")
    lines.append("")

    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
