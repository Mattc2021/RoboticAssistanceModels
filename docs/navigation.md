# Week 4 — Target Localization and Classical Navigation

## What this adds

The perception pipeline already returns an object label, confidence, and 2-D
bounding box.  This navigation module owns the next handoff:

`bounding box + aligned depth -> camera xyz -> robot xyz -> map xyz -> navigation goal`

The core math and a reference A* planner are pure Python/NumPy, so they can be
tested before ROS2 or the physical rover is available.  The A* planner is a
verification baseline; Nav2 remains the production planner.

## Coordinate contract

1. `bbox_xyxy` is in pixels in the RGB image and must be aligned to the depth
   image.
2. Depth is in meters. Invalid, NaN, too-near, and too-far samples are removed.
3. The median depth in the center of the box reduces contamination from the
   background around the object.
4. Camera intrinsics deproject `(u, v, depth)` into camera-frame xyz.
5. Calibrated transforms map the point from camera frame to `base_link`, then
   from `base_link` to `map`.
6. The map-frame target is validated against the current occupancy grid before
   it is sent to Nav2.

The expected frames/topics and safety thresholds are recorded in
`configs/navigation.yaml`. Matthew's detector should publish or adapt its
winning `GroundingPrediction` into the configured detection topic. Damon owns
the physical camera/IMU/odometry drivers and their calibrated TF transforms.

## Run the hardware-free demonstration

From the repository root:

```bash
python scripts/demo_navigation.py
```

This creates `outputs/navigation/week4_demo.json` and demonstrates the entire
handoff with synthetic depth and a synthetic occupancy map.

## Run tests

```bash
pytest tests/navigation -q
```

## ROS2 simulation bring-up

Copy or symlink `ros2/seeing_eye_navigation` into a ROS2 workspace `src/`
directory, then run:

```bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
ros2 launch seeing_eye_navigation simulation_navigation.launch.py
```

The launch file starts asynchronous SLAM Toolbox, Nav2, and the target
localizer. `publish_nav_goal` defaults to `false` for safety. First confirm the
published `/seeing_eye/target_point` marker is correct in RViz; only then enable
goal publication in `config/localizer.yaml`.

## What is verified now

- Robust depth sampling inside a detected bounding box
- Pinhole-camera deprojection
- Camera -> robot -> map transform composition
- Rejection of invalid depth, transforms, poses, and goals
- Collision-free reference path planning on a simulated occupancy grid
- A deterministic end-to-end simulated example

## What requires team hardware or ROS2 simulation

- RGB/depth registration and real camera intrinsics
- Static camera-to-robot extrinsic calibration
- Live `map -> base_link` TF supplied by SLAM/AMCL
- SLAM Toolbox map quality and loop closure
- Nav2 goal acceptance, controller tuning, and recovery behavior
- Final topic/message names if the team changes the interface contract

## Acceptance checklist for the team demo

- [ ] Detection bounding box and depth image use the same resolution/alignment
- [ ] CameraInfo intrinsics are populated and nonzero
- [ ] TF contains camera -> base_link -> map at the detection timestamp
- [ ] `/map` updates and the robot pose remains inside known free space
- [ ] The localized marker appears on the correct physical object in RViz
- [ ] Nav2 accepts the goal and plans without crossing occupied/unknown cells
- [ ] Robot stops at the configured stand-off distance rather than colliding
