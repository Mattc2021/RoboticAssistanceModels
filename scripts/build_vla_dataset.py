"""Build a real, LeRobot-reloadable dataset from one or more validated
RoverEpisode directories.

Input must be canonical RoverEpisode directories (each containing
metadata.yaml + steps.csv), never arbitrary raw source data -- run a
RoverEpisodeConverter first if
starting from raw simulator/teleop output.

Examples:
    python scripts/build_vla_dataset.py \\
        --episodes-dir datasets/custom/vla/rover_episodes \\
        --repo-id rover/approach_v1 \\
        --output datasets/custom/vla/lerobot/approach_v1

    python scripts/build_vla_dataset.py \\
        --episodes tests/vla/fixtures/simple_rover_episode \\
        --repo-id local/smoke \\
        --output /tmp/rover_ds --cameras front_left front_right --overwrite
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla.config import load_vla_config
from vla.lerobot_writer import WriterConfig, build_lerobot_dataset
from vla.validation import action_bounds_from_config


def _discover_episode_dirs(episodes_dir: Path) -> list[Path]:
    return sorted(p.parent for p in episodes_dir.glob("*/metadata.yaml"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--episodes-dir", type=Path, help="a directory containing one subdirectory per RoverEpisode")
    source.add_argument("--episodes", type=Path, nargs="+", help="one or more explicit RoverEpisode directories")
    parser.add_argument("--repo-id", required=True, help="local dataset identifier, e.g. rover/approach_v1")
    parser.add_argument("--output", type=Path, required=True, help="output directory for the LeRobot dataset")
    parser.add_argument("--cameras", nargs="+", default=["front_left"], choices=["front_left", "front_right"],
                         help="model-facing camera(s); default front_left only")
    parser.add_argument("--state-fields", nargs="+", default=None,
                         help="model-facing state fields, in order (default: inferred from the source "
                              "episodes' own schema -- see vla.schemas.DEFAULT_MODEL_STATE_FIELDS_BY_SCHEMA)")
    parser.add_argument("--fps", type=int, default=None, help="nominal sample rate (default: from configs/vla.yaml training config, else 10)")
    parser.add_argument("--use-videos", action="store_true", help="encode images as video instead of per-frame images")
    parser.add_argument("--config", type=Path, default=None,
                         help="configs/vla.yaml-shaped file for action-bounds checking only "
                              "(default: configs/vla.yaml; pass configs/vla.physical_rover.yaml for schema 3.0 if its "
                              "bounds should differ from the default placeholder)")
    parser.add_argument("--no-action-bounds", action="store_true", help="skip action-bounds check during validation")
    parser.add_argument("--overwrite", action="store_true", help="remove --output first if it already exists")
    args = parser.parse_args()

    if args.episodes_dir is not None:
        episode_dirs = _discover_episode_dirs(args.episodes_dir)
        if not episode_dirs:
            print(f"No RoverEpisode directories found under {args.episodes_dir} (looked for */metadata.yaml)")
            return 1
    else:
        episode_dirs = args.episodes

    # state_fields (like action_fields) is intentionally inferred from the canonical
    # source episodes' own schema by lerobot_writer when not given explicitly --
    # configs/vla.yaml's `inputs.state` is schema 1.0's own choice and must never be
    # applied to a schema 2.0/3.0 episode, whose state fields don't even overlap.
    state_fields = tuple(args.state_fields) if args.state_fields else None
    fps = args.fps if args.fps is not None else 10
    writer_config = WriterConfig(
        cameras=tuple(args.cameras),
        state_fields=state_fields,
        action_fields=None,
        fps=fps,
        use_videos=args.use_videos,
    )
    action_bounds = None if args.no_action_bounds else action_bounds_from_config(load_vla_config(args.config))

    print(f"Source episodes: {len(episode_dirs)}")
    print(f"Cameras: {writer_config.cameras}")
    print(f"State fields: {writer_config.state_fields or 'inferred from source RoverEpisode schema'}")
    print("Action fields: inferred from source RoverEpisode schema")
    print(f"FPS: {writer_config.fps}\n")

    report = build_lerobot_dataset(
        episode_dirs, repo_id=args.repo_id, output_root=args.output,
        config=writer_config, action_bounds=action_bounds, overwrite=args.overwrite,
    )

    print(f"Written episodes: {report.num_written_episodes}/{report.num_source_episodes}")
    print(f"Frames: {report.num_frames}")
    if report.rejected_episodes:
        print(f"\nRejected episodes ({len(report.rejected_episodes)}):")
        for e in report.rejected_episodes:
            print(f"  - {e}")
    if report.errors:
        print("\nErrors:")
        for e in report.errors:
            print(f"  - {e}")

    print("\nBUILD PASSED" if report.ok else "\nBUILD FAILED")
    if report.ok:
        print(f"Dataset written to: {args.output}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())