"""scripts/promote_teleop_dataset.py's CLI entry point.

Regression coverage for a real bug found while verifying this project's own
documented workflow end to end: every episode of a session was being
written directly into --output instead of --output/<episode_id>, so a
session with more than one episode silently overwrote one promoted
episode's metadata.yaml/steps.csv/images with the next one's.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

from vla.teleop.recorder import EpisodeRecorder
from vla.teleop.schemas import EpisodeMetadata
from vla.teleop.sources import CameraFrame, CommandSample, StateSample

ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = ROOT / "scripts" / "promote_teleop_dataset.py"

ODRIVE_FIELDS = ("left_encoder_count", "right_encoder_count", "left_position_turns",
                 "right_position_turns", "left_velocity_turns_s", "right_velocity_turns_s")
TWIST_FIELDS = ("linear_velocity_mps", "angular_velocity_radps")


def _load_script():
    spec = importlib.util.spec_from_file_location("promote_teleop_dataset", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_physical_episode(session_root: Path, episode_id: str, instruction: str, fill: float) -> None:
    meta = EpisodeMetadata(episode_id=episode_id, session_id=session_root.name, instruction=instruction,
                           object_category="object", environment_id="lab", operator="tester")
    rec = EpisodeRecorder(session_root / "episodes" / episode_id, meta, cameras=("front_left",),
                          telemetry_fields=ODRIVE_FIELDS, command_fields=TWIST_FIELDS, camera_queue_size=32)
    for i in range(12):
        t = i * 0.1
        rec.offer_frame(CameraFrame(camera_name="front_left", timestamp_s=t, device_id="dev",
                                     image=np.full((4, 4, 3), int(fill) + i, dtype=np.uint8)))
        rec.write_telemetry(StateSample(t + 0.01, {f: fill for f in ODRIVE_FIELDS}))
        rec.write_command(CommandSample(t + 0.02, {"linear_velocity_mps": fill, "angular_velocity_radps": 0.0},
                                        "operator_requested"))
    rec.close(outcome=None)


def test_promotes_each_episode_to_its_own_subdirectory(tmp_path):
    session_root = tmp_path / "raw" / "session_x"
    _write_physical_episode(session_root, "ep_a", "find the red backpack", fill=1.0)
    _write_physical_episode(session_root, "ep_b", "find the blue cup", fill=2.0)

    output = tmp_path / "out"
    module = _load_script()
    old_argv = sys.argv
    try:
        sys.argv = ["promote_teleop_dataset.py", "--session", str(session_root), "--output", str(output),
                   "--config", str(ROOT / "configs" / "teleop_collection.yaml")]
        exit_code = module.main()
    finally:
        sys.argv = old_argv

    assert exit_code == 0
    assert (output / "ep_a" / "metadata.yaml").is_file()
    assert (output / "ep_b" / "metadata.yaml").is_file()
    # Neither episode's instruction was overwritten by the other's.
    assert "find the red backpack" in (output / "ep_a" / "metadata.yaml").read_text(encoding="utf-8")
    assert "find the blue cup" in (output / "ep_b" / "metadata.yaml").read_text(encoding="utf-8")
    # Each episode kept its own images -- not overwritten by the other's frames.
    # frame_000000.jpg (camera frame index 0) is excluded under bounded sample-and-hold
    # (no command at or before t=0.0 in this fixture); frame_000001.jpg is the first usable one.
    assert (output / "ep_a" / "front_left" / "frame_000001.jpg").is_file()
    assert (output / "ep_b" / "front_left" / "frame_000001.jpg").is_file()

    # build_vla_dataset.py's discovery convention (*/metadata.yaml) must find both.
    discovered = sorted(p.parent.name for p in output.glob("*/metadata.yaml"))
    assert discovered == ["ep_a", "ep_b"]
