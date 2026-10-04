"""Summarize a generated RoverEpisode dataset: episode/frame counts, task
and object distribution, trajectory duration, action distributions,
stop-action frequency, approximate sample rate, and validation status. Also
checks a split manifest (if given) for episode-level leakage.

Usage:
    python scripts/summarize_vla_dataset.py --episodes-dir datasets/custom/vla/rover_episodes/approach_v1
    python scripts/summarize_vla_dataset.py --episodes-dir ... --splits datasets/custom/vla/splits/approach_v1.yaml
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml

from vla.validation import validate_dataset


def _load_episode_summary(episode_dir: Path) -> dict:
    metadata = yaml.safe_load((episode_dir / "metadata.yaml").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((episode_dir / "steps.csv").open(encoding="utf-8")))
    timestamps = [float(r["timestamp_s"]) for r in rows]
    linear = [float(r["action_linear_velocity_mps"]) for r in rows]
    angular = [float(r["action_angular_velocity_radps"]) for r in rows]
    stop_frames = sum(1 for v, w in zip(linear, angular) if v == 0.0 and w == 0.0)
    return {
        "episode_id": metadata["episode_id"],
        "instruction": metadata["instruction"],
        "object_category": metadata["metadata"].get("object_category"),
        "environment_id": metadata["metadata"].get("environment_id"),
        "success": metadata["metadata"].get("success"),
        "num_frames": len(rows),
        "duration_s": timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0.0,
        "linear_actions": linear,
        "angular_actions": angular,
        "stop_frames": stop_frames,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes-dir", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=None, help="optional split manifest YAML to check for leakage")
    args = parser.parse_args()

    episode_dirs = sorted(p.parent for p in args.episodes_dir.glob("*/metadata.yaml"))
    if not episode_dirs:
        print(f"No episodes found under {args.episodes_dir}")
        return 1

    summaries = [_load_episode_summary(d) for d in episode_dirs]

    total_frames = sum(s["num_frames"] for s in summaries)
    durations = [s["duration_s"] for s in summaries]
    all_linear = [v for s in summaries for v in s["linear_actions"]]
    all_angular = [v for s in summaries for v in s["angular_actions"]]
    total_stop_frames = sum(s["stop_frames"] for s in summaries)
    task_counts = Counter(s["instruction"] for s in summaries)
    object_counts = Counter(s["object_category"] for s in summaries)
    success_count = sum(1 for s in summaries if s["success"])

    print(f"Dataset: {args.episodes_dir}\n")
    print(f"Episodes: {len(summaries)}")
    print(f"Frames: {total_frames}")
    print(f"Successful episodes (per source metadata): {success_count}/{len(summaries)}\n")

    print("Task distribution (unique instructions):")
    for task, count in sorted(task_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {count:3d}  {task}")

    print("\nObject category distribution:")
    for category, count in sorted(object_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {count:3d}  {category}")

    print(f"\nTrajectory duration (s): mean={statistics.mean(durations):.2f} "
          f"median={statistics.median(durations):.2f} min={min(durations):.2f} max={max(durations):.2f}")

    print(f"\nAction distribution -- linear_velocity_mps: mean={statistics.mean(all_linear):.3f} "
          f"stdev={statistics.pstdev(all_linear):.3f} min={min(all_linear):.3f} max={max(all_linear):.3f}")
    print(f"Action distribution -- angular_velocity_radps: mean={statistics.mean(all_angular):.3f} "
          f"stdev={statistics.pstdev(all_angular):.3f} min={min(all_angular):.3f} max={max(all_angular):.3f}")

    print(f"\nStop-action frequency: {total_stop_frames}/{total_frames} frames "
          f"({100 * total_stop_frames / total_frames:.1f}%)")

    approx_hz = [
        (s["num_frames"] - 1) / s["duration_s"] for s in summaries if s["duration_s"] > 0
    ]
    if approx_hz:
        print(f"Approximate sample rate: {statistics.mean(approx_hz):.2f} Hz (mean across episodes)")

    print("\nValidating full dataset...")
    validation = validate_dataset(args.episodes_dir)
    print(f"Validation errors: {validation['errors']}   Warnings: {validation['warnings']}")
    if not validation["valid"]:
        print("VALIDATION FAILED -- do not train on this dataset until errors are fixed.")

    leakage_ok = True
    if args.splits:
        manifest = yaml.safe_load(args.splits.read_text(encoding="utf-8"))
        seen: dict[str, str] = {}
        for split_name, episode_ids in manifest.items():
            for episode_id in episode_ids:
                if episode_id in seen:
                    print(f"\nLEAKAGE: {episode_id} appears in both {seen[episode_id]!r} and {split_name!r}")
                    leakage_ok = False
                seen[episode_id] = split_name
        all_ids = {s["episode_id"] for s in summaries}
        missing = all_ids - set(seen)
        if missing:
            print(f"\n{len(missing)} episode(s) not present in any split: {sorted(missing)[:5]}...")
        print(f"\nSplit sizes: " + ", ".join(f"{k}={len(v)}" for k, v in manifest.items()))
        print("No train/val/test leakage detected." if leakage_ok else "LEAKAGE DETECTED.")

    ok = validation["valid"] and leakage_ok
    print("\nSUMMARY OK" if ok else "\nSUMMARY FOUND ISSUES")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
