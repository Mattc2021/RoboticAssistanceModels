"""Convert one raw simulation-episode JSON file into a canonical
RoverEpisode directory.

Expected input JSON shape:

    {
      "episode_id": "sim_0001",
      "environment_id": "toy_room_a",       // optional
      "object_category": "bottle",           // optional
      "object_instance_id": "bottle_red",    // optional
      "success": true,                       // optional
      "failure_reason": null,                // optional
      "source_run": "generate_vla_demonstrations_20260101_000000",  // optional
      "steps": [
        {
          "timestamp_s": 0.0,
          "task": "find the red bottle",
          "front_left_image": "path/to/frame_0_left.png",
          "front_right_image": null,
          "state": {"x_m": 0.0, "y_m": 0.0, "yaw_rad": 0.0, "linear_velocity_mps": 0.0, "angular_velocity_radps": 0.0},
          "action": {"linear_velocity_mps": 0.0, "angular_velocity_radps": 0.4},
          "privileged": {"target_x_m": 2.0, "target_y_m": 0.5}   // optional, never reaches the canonical observation
        },
        ...
      ]
    }

Image paths are resolved relative to the JSON file's own directory unless
absolute. Never modifies the source JSON or its referenced images.

Usage:
    python scripts/convert_simulation_vla.py --source episode.json --output datasets/custom/vla/rover_episodes/sim_0001
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla.converters.simulation import SimulationConverter, SimulationEpisodeSource, SimulationStep, save_privileged_metadata
from vla.episode import save_episode
from vla.validation import validate_episode_directory


def _load_image(path_str: str, base_dir: Path) -> np.ndarray:
    path = Path(path_str)
    if not path.is_absolute():
        path = base_dir / path
    with Image.open(path) as img:
        return np.array(img.convert("RGB"))


def _build_source(raw: dict, base_dir: Path) -> SimulationEpisodeSource:
    steps = []
    for i, raw_step in enumerate(raw["steps"]):
        try:
            front_left = _load_image(raw_step["front_left_image"], base_dir)
        except KeyError as exc:
            raise ValueError(f"step {i}: missing required field {exc}") from exc
        front_right = None
        if raw_step.get("front_right_image"):
            front_right = _load_image(raw_step["front_right_image"], base_dir)
        steps.append(SimulationStep(
            timestamp_s=raw_step["timestamp_s"], task=raw_step["task"],
            front_left_image=front_left, front_right_image=front_right,
            state=raw_step["state"], action=raw_step["action"], privileged=raw_step.get("privileged", {}),
        ))
    return SimulationEpisodeSource(
        episode_id=raw["episode_id"], steps=steps,
        environment_id=raw.get("environment_id"), object_category=raw.get("object_category"),
        object_instance_id=raw.get("object_instance_id"), success=raw.get("success"),
        failure_reason=raw.get("failure_reason"), source_run=raw.get("source_run"),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="raw simulation-episode JSON file")
    parser.add_argument("--output", type=Path, required=True, help="output RoverEpisode directory")
    parser.add_argument("--no-validate", action="store_true", help="skip validating the resulting episode")
    args = parser.parse_args()

    if not args.source.is_file():
        print(f"Source file not found: {args.source}")
        return 1

    try:
        raw = json.loads(args.source.read_text(encoding="utf-8"))
        source = _build_source(raw, args.source.parent)
        converter = SimulationConverter(output_dir=args.output)
        episode = converter.convert(source)
    except (ValueError, KeyError) as exc:
        print(f"CONVERSION FAILED: {exc}")
        return 1

    save_episode(episode, args.output)
    save_privileged_metadata(source, args.output)
    print(f"Wrote RoverEpisode: {args.output}")
    print(f"Steps: {len(episode.steps)}")

    if not args.no_validate:
        report = validate_episode_directory(args.output)
        errors = [i for i in report["issues"] if i.severity == "ERROR"]
        if errors:
            print(f"\nVALIDATION FAILED ({len(errors)} error(s)):")
            for issue in errors:
                print(f"  [{issue.severity}] {issue.code} -- {issue.detail}")
            return 1
        print("VALIDATION PASSED")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
