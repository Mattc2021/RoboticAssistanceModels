from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def find_successful_episodes(episodes_dir: Path) -> list[Path]:
    successful = []

    for metadata_path in sorted(episodes_dir.glob("*/metadata.yaml")):
        with metadata_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        metadata = data.get("metadata", {})
        success = metadata.get("success")

        if success is True:
            successful.append(metadata_path.parent)

    return successful


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a success-only LeRobot dataset from promoted RoverEpisodes."
    )

    parser.add_argument(
        "--episodes-dir",
        type=Path,
        required=True,
        help="Directory containing promoted RoverEpisode directories.",
    )

    parser.add_argument(
        "--repo-id",
        required=True,
        help="LeRobot dataset repo ID, e.g. rover/shoes_pilot_v1_success",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for the success-only LeRobot dataset.",
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "vla.physical_rover.yaml",
        help="VLA config used for physical Schema 3.0 validation.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output dataset if it already exists.",
    )

    args = parser.parse_args()

    episodes_dir = args.episodes_dir

    if not episodes_dir.is_dir():
        print(f"ERROR: episode directory not found: {episodes_dir}")
        return 1

    successful = find_successful_episodes(episodes_dir)

    if not successful:
        print("ERROR: no successful episodes found.")
        return 1

    print(f"Found {len(successful)} successful episode(s):")

    for episode in successful:
        print(f"  {episode.name}")

    command = [
        sys.executable,
        str(ROOT / "scripts" / "build_vla_dataset.py"),
        "--episodes",
        *[str(p) for p in successful],
        "--repo-id",
        args.repo_id,
        "--output",
        str(args.output),
        "--config",
        str(args.config),
        "--cameras",
        "front_left",
    ]

    if args.overwrite:
        command.append("--overwrite")

    print("\nRunning:\n")
    print(" ".join(command))
    print()

    result = subprocess.run(command)

    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())