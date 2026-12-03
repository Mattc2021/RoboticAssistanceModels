"""Run a deterministic, hardware-free localization/navigation demo."""
from __future__ import annotations

# TODO(NAV-OWNED): Imports navigation.geometry, navigation.grid, and navigation.validation,
# which do not exist in src/navigation/, so this demo cannot run. Owned by the navigation
# teammate, who should restore those modules or remove the demo (docs/navigation.md and the
# README also point at it).

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from navigation.geometry import CameraIntrinsics, RigidTransform, localize_bbox_target
from navigation.grid import OccupancyGrid, astar_path
from navigation.validation import validate_navigation_state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/navigation/week4_demo.json"))
    args = parser.parse_args()

    depth = np.full((480, 640), 3.0, dtype=float)
    depth[200:280, 280:360] = 2.0
    target = localize_bbox_target(
        (280, 200, 360, 280),
        depth,
        CameraIntrinsics(fx=600.0, fy=600.0, cx=319.5, cy=239.5),
        RigidTransform.from_translation_yaw(0.2, 0.0),
        RigidTransform.from_translation_yaw(4.0, 4.0),
    )

    cells = np.zeros((12, 12), dtype=np.int8)
    cells[5, 2:9] = 100
    cells[5, 7] = 0
    grid = OccupancyGrid(cells, resolution_m=0.5)
    robot_xy = (1.25, 1.25)
    # The synthetic camera coordinate convention makes Z forward; for this
    # 2-D demo we use its map X/Y after the configurable transforms.
    goal_xy = (target.map_xyz[0], target.map_xyz[1])
    validation = validate_navigation_state(grid, robot_xy, goal_xy)
    path = astar_path(grid, grid.world_to_cell(robot_xy), grid.world_to_cell(goal_xy))

    result = {
        "pipeline": "bbox + depth -> camera xyz -> robot xyz -> map xyz -> grid path",
        "target": {
            "depth_m": target.depth_m,
            "camera_xyz": target.camera_xyz,
            "robot_xyz": target.robot_xyz,
            "map_xyz": target.map_xyz,
            "valid_depth_pixels": target.valid_depth_pixels,
        },
        "navigation_validation": {
            "valid": validation.valid,
            "messages": validation.messages,
        },
        "path_cells": path,
        "path_world_xy": [grid.cell_to_world(cell) for cell in path],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nSaved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
