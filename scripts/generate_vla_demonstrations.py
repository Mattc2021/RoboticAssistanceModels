"""Generate the first rover-relevant demonstration dataset: TARGET IS
VISIBLE AT EPISODE START -> APPROACH TARGET -> STOP NEAR TARGET.

Uses the deterministic toy simulator (src/vla/sim/toy_rover_sim.py) --
pure 2D unicycle kinematics plus a synthetic-image renderer and a
proportional expert controller with privileged target-position knowledge.
This is demonstration generation for software/pipeline verification, NOT
the navigation team's production navigation stack, and NOT physical rover
data. Every generated episode is clearly synthetic-simulation provenance
(RoverEpisodeMetadata.source == "simulation").

Usage:
    python scripts/generate_vla_demonstrations.py --count 80 --seed 42 \\
        --output datasets/custom/vla/rover_episodes/approach_v1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla.converters.simulation import SimulationConverter, save_privileged_metadata
from vla.episode import save_episode
from vla.sim.toy_rover_sim import sample_episode_configs, simulate_episode
from vla.validation import validate_episode_directory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=80, help="number of episodes to generate (default 80)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for deterministic episode-config sampling")
    parser.add_argument("--output", type=Path, required=True, help="output directory; one subdirectory per episode")
    parser.add_argument("--overwrite", action="store_true", help="remove --output first if it already exists")
    args = parser.parse_args()

    if args.output.exists() and not args.overwrite:
        print(f"{args.output} already exists (pass --overwrite to regenerate)")
        return 1
    if args.output.exists():
        import shutil
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)

    configs = sample_episode_configs(args.count, seed=args.seed)
    print(f"Generating {len(configs)} episodes (seed={args.seed}) -> {args.output}\n")

    written, rejected = 0, []
    total_frames = 0
    success_count = 0
    category_counts: dict[str, int] = {}

    for config in configs:
        source = simulate_episode(config)
        episode_dir = args.output / config.episode_id
        converter = SimulationConverter(output_dir=episode_dir)
        episode = converter.convert(source)
        save_episode(episode, episode_dir)
        save_privileged_metadata(source, episode_dir)

        report = validate_episode_directory(episode_dir)
        errors = [i for i in report["issues"] if i.severity == "ERROR"]
        if errors:
            rejected.append((config.episode_id, errors))
            continue

        written += 1
        total_frames += len(episode.steps)
        if source.success:
            success_count += 1
        category_counts[config.object_category] = category_counts.get(config.object_category, 0) + 1

    print(f"Written episodes: {written}/{len(configs)}")
    print(f"Total frames: {total_frames}")
    print(f"Simulator-reported success rate: {success_count}/{len(configs)}")
    print(f"Category distribution: {category_counts}")
    if rejected:
        print(f"\nRejected episodes ({len(rejected)}):")
        for episode_id, errors in rejected:
            for issue in errors:
                print(f"  {episode_id}: [{issue.severity}] {issue.code} -- {issue.detail}")

    print("\nGENERATION PASSED" if not rejected else "\nGENERATION COMPLETED WITH REJECTIONS")
    return 0 if not rejected else 1


if __name__ == "__main__":
    raise SystemExit(main())
