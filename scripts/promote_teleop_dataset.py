"""Promote a raw teleop session into canonical RoverEpisode directories.

    python scripts/promote_teleop_dataset.py \\
        --session datasets/raw/teleop/<session_id> \\
        --output datasets/custom/vla/rover_episodes/<collection_name> \\
        --config configs/teleop_collection.ros2_rover.yaml

Always writes alignment_report.json (unmatched state, command, and camera
records, with reasons) first. Promotion defaults to schema 3.0 (the current
physical rover contract: raw ODrive telemetry state, body-space Twist
action -- see vla.converters.teleop.twist_passthrough_action_mapping) on
every COMPLETE episode whose raw telemetry/command fields satisfy that
schema. Pass --schema-version 2.0 to promote historical fixtures/sessions
against the (no longer default) wheel-velocity schema instead. An episode
missing required fields is rejected with a clear reason, not guessed.

Raw episodes are read and their images copied. The raw directory is never
modified. INCOMPLETE episodes (abrupt shutdown) are skipped unless
--include-incomplete is given.

Exit codes: 0 promoted cleanly, 1 some episodes rejected, 2 blocked/none promoted.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla.converters.teleop import SUPPORTED_TELEOP_SCHEMA_VERSIONS, TeleopConverter
from vla.schemas import PHYSICAL_TELEOP_SCHEMA_VERSION
from vla.teleop.config import TeleopConfigError, load_teleop_config
from vla.teleop.recorder import scan_episode_recovery
from vla.teleop.ros2_sources import Ros2NotAvailableError
from vla.teleop.schemas import EPISODE_METADATA_FILENAME


def _episode_dirs(session_dir: Path) -> list[Path]:
    episodes = session_dir / "episodes"
    if not episodes.is_dir():
        return []
    return sorted(p for p in episodes.iterdir() if p.is_dir() and (p / EPISODE_METADATA_FILENAME).is_file())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", type=Path, required=True, help="raw session directory (datasets/raw/teleop/<session_id>)")
    parser.add_argument("--output", type=Path, required=True, help="promoted RoverEpisode output directory")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "teleop_collection.yaml")
    parser.add_argument("--schema-version", default=PHYSICAL_TELEOP_SCHEMA_VERSION, choices=SUPPORTED_TELEOP_SCHEMA_VERSIONS,
                       help="target RoverEpisode schema (default: 3.0, the current physical rover contract; "
                            "2.0 is kept for historical fixtures/sessions only)")
    parser.add_argument("--include-incomplete", action="store_true")
    args = parser.parse_args()

    if not args.session.is_dir():
        print(f"Raw session not found: {args.session}")
        return 2
    try:
        loaded = load_teleop_config(args.config)
    except TeleopConfigError as exc:
        print(f"CONFIGURATION ERROR: {exc}")
        return 2
    except Ros2NotAvailableError as exc:
        print(f"ROS2 CONFIGURATION ERROR: {exc}")
        print("This config declares a ros2_* source but ROS2 is not available on this machine. "
              "Promotion only needs --config for its alignment tolerances; pass a ROS-free config "
              "(e.g. configs/teleop_collection.yaml) if ROS2 isn't installed here.")
        return 2

    if loaded.ros2_bridge is not None:
        loaded.ros2_bridge.shutdown()  # promotion is offline; it never needs a live ROS2 connection

    converter = TeleopConverter(schema_version=args.schema_version, alignment=loaded.alignment)
    args.output.mkdir(parents=True, exist_ok=True)

    alignment_rows = []
    skipped_incomplete = []
    considered = []
    for ep_dir in _episode_dirs(args.session):
        recovery = scan_episode_recovery(ep_dir)
        if recovery["status"] != "COMPLETE" and not args.include_incomplete:
            skipped_incomplete.append(ep_dir.name)
            continue
        considered.append(ep_dir)
        _, rep = converter.convert_with_report(ep_dir, None, alignment_only=True)
        alignment_rows.append(rep.__dict__ | {"episode_dir": ep_dir.name, "recovery_status": recovery["status"]})

    totals = {
        "episodes_considered": len(alignment_rows),
        "frames_saved": sum(r["frames_saved"] for r in alignment_rows),
        "frames_usable": sum(r["frames_usable"] for r in alignment_rows),
        "unmatched_camera_frames": sum(r["unmatched_camera_frames"] for r in alignment_rows),
        "unmatched_state_records": sum(r["unmatched_state_records"] for r in alignment_rows),
        "unmatched_command_records": sum(r["unmatched_command_records"] for r in alignment_rows),
        "invalid_state_records": sum(r["invalid_state_records"] for r in alignment_rows),
        "invalid_command_records": sum(r["invalid_command_records"] for r in alignment_rows),
    }
    report_path = args.output / "alignment_report.json"
    report_path.write_text(json.dumps({"session": args.session.name, "totals": totals,
                                        "skipped_incomplete": skipped_incomplete, "episodes": alignment_rows},
                                       indent=2, default=str), encoding="utf-8")
    print(f"Alignment report: {report_path}")
    print(json.dumps(totals, indent=2))
    if skipped_incomplete:
        print(f"Skipped INCOMPLETE episodes (use --include-incomplete to keep them): {skipped_incomplete}")

    promoted_ids: list[str] = []
    rejected: list[dict] = []
    for ep_dir in considered:
        # Each episode gets its own subdirectory under --output (matching
        # convert_with_report's one-episode-per-output_dir contract, and the
        # */metadata.yaml convention validate_dataset/build_vla_dataset.py's
        # --episodes-dir expect) -- writing every episode directly to
        # --output would silently overwrite one promoted episode with the next.
        episode, rep = converter.convert_with_report(ep_dir, args.output / ep_dir.name)
        if episode is None:
            rejected.append({"episode_dir": ep_dir.name, "reasons": rep.reasons})
        else:
            promoted_ids.append(episode.episode_id)

    print(f"\nPromoted {len(promoted_ids)} episode(s) to {args.output}")
    if rejected:
        print(f"Rejected {len(rejected)} episode(s):")
        for r in rejected:
            print(f"  {r['episode_dir']}: {'; '.join(r['reasons'])}")

    if not promoted_ids:
        print("\nNo episodes were promoted.")
        return 2
    return 1 if rejected else 0


if __name__ == "__main__":
    raise SystemExit(main())
