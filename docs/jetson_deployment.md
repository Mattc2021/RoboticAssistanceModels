# Jetson SmolVLA Deployment Guide

> Formerly `README_JETSON_VLA.md` at the repo root. The top-level [README.md](../README.md)
> has the short version and the `bin/rover.sh` wrapper. This guide is the full step-by-step
> procedure and troubleshooting reference.

This guide describes how to run the current **Seeing-Eye Rover continuous-action SmolVLA checkpoint** on the NVIDIA Jetson Orin Nano.

The live runner is:

```text
scripts/run_rover_vla.py
```

The current Training Cycle 1 deployment candidate is:

```text
outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000
```

This checkpoint is the zero-omega-weighted full-dataset model selected at the end of Training Cycle 1.

> **Important:** The first physical-board run should always use `--dry-run`.  
> Dry-run performs real camera/state inference but forces the published `/cmd_vel_vla` command to zero.

---

## 1. What the live runner does

The live deployment path is:

```text
/camera/left/image_raw
        +
ODrive telemetry
        +
natural-language instruction
        |
        v
SmolVLA checkpoint
        |
        v
[linear_velocity_mps, angular_velocity_radps]
        |
        v
VLA safety wrapper
        |
        v
/cmd_vel_vla
        |
        v
twist_mux                     <-- configured separately
        |
        v
/cmd_vel
        |
        v
ODrive / rover
```

The model input contract is:

```text
Vision:
    front_left RGB

State:
    left_velocity_turns_s
    right_velocity_turns_s

Language:
    natural-language instruction
```

The model output is:

```text
linear_velocity_mps
angular_velocity_radps
```

The runner executes the model in closed loop:

```text
observe
-> infer a 10-action chunk
-> use only the first action
-> observe again
-> infer again
```

It **does not execute the entire predicted one-second action chunk open-loop**.

---

## 2. Current checkpoint

Use:

```text
outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000
```

Do not use the older unweighted baseline for deployment testing:

```text
outputs/vla/training/full_episode_v1_run1/checkpoint_step_17500
```

The weighted `checkpoint_step_20000` is the current Training Cycle 1 candidate.

---

## 3. Get the repository onto the Jetson

If the repository is not already on the board:

```bash
git clone <repository-url>
cd RoboticAssistanceModels
```

If it is already present:

```bash
cd ~/RoboticAssistanceModels
git pull
```

Adjust the path if the repository lives somewhere else.

---

## 4. Copy the checkpoint to the Jetson

The `outputs/` directory is normally not distributed through Git, so the trained checkpoint may need to be copied manually from the training workstation.

Copy the **entire checkpoint directory**, not only a `.safetensors` file.

The desired Jetson path is:

```text
RoboticAssistanceModels/
└── outputs/
    └── vla/
        └── training/
            └── full_episode_v1_loss_weighted_run1/
                └── checkpoint_step_20000/
```

For example, from another Linux machine:

```bash
scp -r \
  outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000 \
  <jetson-user>@<jetson-ip>:~/RoboticAssistanceModels/outputs/vla/training/full_episode_v1_loss_weighted_run1/
```

From Windows PowerShell, the same general form can be used if OpenSSH is installed:

```powershell
scp -r `
  .\outputs\vla\training\full_episode_v1_loss_weighted_run1\checkpoint_step_20000 `
  <jetson-user>@<jetson-ip>:~/RoboticAssistanceModels/outputs/vla/training/full_episode_v1_loss_weighted_run1/
```

On the Jetson, verify the directory:

```bash
ls -lah outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000
```

The complete checkpoint directory must be present because the runner reloads both model configuration and preprocessing/postprocessing information from it.

---

## 5. Jetson Python environment

Use the Python environment prepared for SmolVLA/LeRobot on the Jetson.

For example:

```bash
source .venv/bin/activate
```

or activate the project's Conda environment if one is being used.

### Important Jetson package warning

Do **not** blindly run:

```bash
pip install -r requirements.txt
```

on a working Jetson deployment environment without reviewing the dependencies first.

The repository's `requirements.txt` contains CUDA installation notes intended for the desktop development environment. Jetson uses NVIDIA's JetPack-specific PyTorch build and unified-memory CUDA environment.

Installing generic PyPI `torch`, or allowing another package to replace Jetson's NVIDIA PyTorch build, can remove CUDA support.

Before running the model, verify:

```bash
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Expected:

```text
CUDA: True
```

Also verify LeRobot:

```bash
python -c "import lerobot; print('LeRobot import OK')"
```

And verify the project:

```bash
python -c "import sys; sys.path.insert(0, 'src'); import vla; print('VLA import OK')"
```

---

## 6. Source ROS2

Before running any rover code, source the ROS2 installation used by the board:

```bash
source /opt/ros/<ROS_DISTRO>/setup.bash
```

If the rover workspace has its own overlay:

```bash
source /path/to/rover_ws/install/setup.bash
```

Then activate the Python environment if required:

```bash
source .venv/bin/activate
```

Verify that `rclpy` is visible from the Python interpreter that will run SmolVLA:

```bash
python -c "import rclpy; print('rclpy OK')"
```

If this fails, the selected Python environment cannot currently access the ROS2 Python packages.

---

## 7. Start the normal rover hardware stack

The VLA runner does **not** launch the camera or ODrive drivers.

Start the normal rover ROS2 stack first.

Then verify the graph:

```bash
ros2 topic list
```

The current rover teleop configuration expects the following camera topic:

```text
/camera/left/image_raw
```

and the following ODrive telemetry topics:

```text
/odrive/left/encoder_count
/odrive/right/encoder_count
/odrive/left/position
/odrive/right/position
/odrive/left/velocity
/odrive/right/velocity
```

These are configured in:

```text
configs/teleop_collection.ros2_rover.yaml
```

The live model consumes only:

```text
left_velocity_turns_s
right_velocity_turns_s
```

but `Ros2OdriveTelemetrySource` currently verifies all six ODrive fields as a coherent telemetry snapshot.

---

## 8. Verify camera and telemetry before loading the model

Check camera rate:

```bash
ros2 topic hz /camera/left/image_raw
```

Check the camera message type:

```bash
ros2 topic type /camera/left/image_raw
```

Check wheel velocity telemetry:

```bash
ros2 topic echo /odrive/left/velocity --once
ros2 topic echo /odrive/right/velocity --once
```

Check all configured topic types if hardware integration has changed:

```bash
ros2 topic type /odrive/left/encoder_count
ros2 topic type /odrive/right/encoder_count
ros2 topic type /odrive/left/position
ros2 topic type /odrive/right/position
ros2 topic type /odrive/left/velocity
ros2 topic type /odrive/right/velocity
```

The current config expects:

```text
encoder counts: std_msgs/Int32
positions:      std_msgs/Float32
velocities:     std_msgs/Float32
```

If the real board reports different types, update:

```text
configs/teleop_collection.ros2_rover.yaml
```

before running the VLA.

Do not modify the model to compensate for a ROS message-type mismatch.

---

## 9. Optional: run the ROS2 collection preflight

The existing rover data-collection infrastructure can be used to check the configured ROS graph:

```bash
python scripts/collect_rover_dataset.py \
  --config configs/teleop_collection.ros2_rover.yaml \
  --preflight-only
```

Resolve any camera or telemetry failures before starting live model inference.

---

## 10. Benchmark the checkpoint on the Jetson first

Before combining model inference with ROS2, it is useful to characterize the checkpoint on the Jetson.

Run a short benchmark:

```bash
python scripts/benchmark_smolvla_jetson.py \
  --checkpoint outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000 \
  --mode both \
  --iterations 50 \
  --warmup 5 \
  --monitor-interval-ms 500 \
  --label cycle1_weighted_step20000_orin_short \
  --output outputs/vla/benchmarks/cycle1_weighted_step20000_orin_short
```

Monitor the board in another terminal:

```bash
tegrastats
```

This benchmark is read-only with respect to Jetson clocks and power configuration.

It does not change:

```text
nvpmodel
jetson_clocks
fan configuration
CPU governor
GPU clocks
swap
```

The live runner defaults to 10 Hz, which corresponds to a 100 ms control period.

If `predict_action_chunk()` consistently takes longer than 100 ms on the Jetson, the model cannot truly produce a new action at 10 Hz and the control-loop rate should be adjusted or inference optimized.

---

## 11. First live test: DRY RUN

This should be the first invocation of the VLA runner on the physical board.

Create a log directory:

```bash
mkdir -p outputs/vla/live
```

Run:

```bash
python scripts/run_rover_vla.py \
  --checkpoint outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000 \
  --recipe configs/vla/physical_rover_continuous.yaml \
  --instruction "find the red shoe" \
  --camera-topic /camera/left/image_raw \
  --max-linear-velocity <VALIDATED_LOW_LINEAR_LIMIT> \
  --max-angular-velocity <VALIDATED_LOW_ANGULAR_LIMIT> \
  --command-timeout 0.5 \
  --rate-hz 10 \
  --device cuda \
  --noise-mode fixed \
  --noise-seed 42 \
  --dry-run \
  --log-csv outputs/vla/live/cycle1_step20000_dryrun.csv
```

Replace:

```text
<VALIDATED_LOW_LINEAR_LIMIT>
<VALIDATED_LOW_ANGULAR_LIMIT>
```

with limits that have been approved for the physical rover.

Do **not** copy the placeholder action bounds from:

```text
configs/vla.physical_rover.yaml
```

and assume they are safe hardware limits.

The values in that file are dataset validation bounds, not validated deployment limits.

---

## 12. Expected startup output

The runner should print information similar to:

```text
Recipe: configs/vla/physical_rover_continuous.yaml
Loading checkpoint:
outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000

VLA CHECKPOINT
  checkpoint: ...
  device: cuda
  chunk_size: 10
  n_action_steps: 10
  inference num_steps: 10

INPUTS
  camera: /camera/left/image_raw
  state:
    left_velocity_turns_s
    right_velocity_turns_s
  task: find the red shoe

OUTPUT
  /cmd_vel_vla

SAFETY
  max v: ...
  max omega: ...
  timeout: 0.5

DRY RUN -- MODEL OUTPUT WILL NOT COMMAND MOTION
```

The preflight section should show `PASS` for:

```text
CUDA
camera
ODrive state
preprocessor/postprocessor
/cmd_vel_vla publisher
```

If preflight fails, the runner refuses to enter the control loop.

---

## 13. What dry-run means

Dry-run still performs:

```text
real camera subscription
real ODrive state subscription
real preprocessing
real SmolVLA inference
real postprocessing
real safety logic
real runtime logging
```

but the command actually published to ROS is forced to:

```text
linear.x  = 0
angular.z = 0
```

The runner may print a model prediction such as:

```text
raw=(-0.18, 0.24)
```

while the safe/published value remains:

```text
safe=(0.00, 0.00)
```

This is expected.

---

## 14. Verify `/cmd_vel_vla` during dry-run

Open another terminal:

```bash
source /opt/ros/<ROS_DISTRO>/setup.bash
source /path/to/rover_ws/install/setup.bash
```

Then:

```bash
ros2 topic echo /cmd_vel_vla
```

During dry-run, `/cmd_vel_vla` should contain only zero Twist commands.

Example:

```text
linear:
  x: 0.0
angular:
  z: 0.0
```

If a nonzero command appears during `--dry-run`, stop the process and investigate before proceeding.

---

## 15. Runtime instruction updates

By default, the runner allows the operator to type a new natural-language task into stdin.

While the runner is active, type:

```text
find the red backpack
```

and press Enter.

The console should report:

```text
[instruction updated] find the red backpack
```

The following inference iterations will use the new instruction.

For non-interactive runs, disable this behavior with:

```bash
--disable-stdin-instruction
```

---

## 16. Deterministic vs. stochastic inference

For early physical testing, use:

```bash
--noise-mode fixed
--noise-seed 42
```

This makes the SmolVLA flow-matching initial noise reproducible.

That is useful when comparing behavior across repeated tests.

Later experiments may use:

```bash
--noise-mode random
```

but fixed noise should remain the default for early hardware characterization.

---

## 17. Physical sign validation is required before motion

Before the VLA is given motion authority, physically validate the rover's command-sign convention.

Run:

```bash
python scripts/validate_physical_sign_convention.py --help
```

Then use the sign-validation workflow provided by that script.

The physical test must establish what the rover actually does for:

```text
+linear.x
-linear.x
+angular.z
-angular.z
```

Do not infer this from the dataset alone.

The dataset contains a large amount of negative `linear_velocity_mps`, and the physical motor/wheel sign relationship has not historically been sufficient to prove whether the stored body-space sign corresponds to physical forward or backward.

Do not insert an automatic sign flip into the live runner.

---

## 18. `twist_mux` integration

The runner publishes only:

```text
/cmd_vel_vla
```

It never publishes directly to:

```text
/cmd_vel
/cmd_vel_joy
```

The expected control architecture is:

```text
                              HIGH PRIORITY
joystick -> /cmd_vel_joy --------------------\
                                              \
                                               > twist_mux -> /cmd_vel -> ODrive
                                              /
SmolVLA -> safety -> /cmd_vel_vla ---------/
                              LOW PRIORITY
```

Before allowing the VLA to move the rover:

1. Add `/cmd_vel_vla` to the rover's `twist_mux` configuration.
2. Give `/cmd_vel_vla` a **lower priority** than `/cmd_vel_joy`.
3. Verify manual joystick commands always override the model.
4. Do not remove the physical E-stop.
5. Do not allow the VLA runner to bypass `twist_mux`.

The VLA repository intentionally does **not** edit the live `twist_mux` configuration automatically.

---

## 19. Deadman configuration

The supervised live runner can require a joystick deadman button.

The button index is deliberately not hardcoded.

Inspect the controller:

```bash
ros2 topic echo /joy
```

Press the intended deadman button and observe which `buttons[]` index changes from `0` to `1`.

For example, if the desired button is index `5`:

```text
--deadman-button-index 5
```

Do not assume index 5 is correct for every controller.

---

## 20. Wheels-up supervised test

After:

```text
dry-run passed
sign convention validated
twist_mux configured
joystick confirmed higher priority
deadman button identified
hardware velocity limits approved
```

place the rover safely on a stand so the drive wheels cannot propel the vehicle.

Then run the model without `--dry-run` but with `--require-deadman`.

Example:

```bash
python scripts/run_rover_vla.py \
  --checkpoint outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000 \
  --recipe configs/vla/physical_rover_continuous.yaml \
  --instruction "find the red shoe" \
  --camera-topic /camera/left/image_raw \
  --max-linear-velocity <VALIDATED_LOW_LINEAR_LIMIT> \
  --max-angular-velocity <VALIDATED_LOW_ANGULAR_LIMIT> \
  --command-timeout 0.5 \
  --rate-hz 10 \
  --device cuda \
  --noise-mode fixed \
  --noise-seed 42 \
  --require-deadman \
  --deadman-button-index <BUTTON_INDEX> \
  --log-csv outputs/vla/live/cycle1_step20000_wheels_up.csv
```

Verify:

```text
deadman released -> zero command
deadman pressed  -> bounded VLA command
joystick command -> manual command wins through twist_mux
Ctrl-C           -> emergency zero Twist
camera stops     -> zero Twist
state stops      -> zero Twist
invalid output   -> zero Twist
```

---

## 21. First supervised floor test

Only after the wheels-up test passes should the rover be placed on the floor.

Use conservative, hardware-approved velocity limits.

Keep:

```text
physical E-stop accessible
operator holding deadman
manual joystick connected
joystick priority above VLA
test area clear
short test duration
```

Run the same supervised command:

```bash
python scripts/run_rover_vla.py \
  --checkpoint outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000 \
  --recipe configs/vla/physical_rover_continuous.yaml \
  --instruction "find the red shoe" \
  --camera-topic /camera/left/image_raw \
  --max-linear-velocity <VALIDATED_LOW_LINEAR_LIMIT> \
  --max-angular-velocity <VALIDATED_LOW_ANGULAR_LIMIT> \
  --command-timeout 0.5 \
  --rate-hz 10 \
  --device cuda \
  --noise-mode fixed \
  --noise-seed 42 \
  --require-deadman \
  --deadman-button-index <BUTTON_INDEX> \
  --log-csv outputs/vla/live/cycle1_step20000_floor_test.csv
```

The current checkpoint is a **supervised testing checkpoint**, not an autonomous-deployment checkpoint.

Expect operator intervention.

---

## 22. Safety behavior

The existing safety path validates model output before publication.

The wrapper can force zero for:

```text
deadman released
stale camera
stale state
stale model output
NaN
Inf
missing input
shutdown
exception
Ctrl-C
```

Valid commands are clamped to:

```text
--max-linear-velocity
--max-angular-velocity
```

These limits must be supplied explicitly.

The runner intentionally has no built-in guessed hardware-safe velocity defaults.

---

## 23. Emergency shutdown

Normal shutdown:

```text
Ctrl-C
```

The runner's `finally` path calls:

```text
publish_emergency_stop()
```

before exiting.

The physical rover E-stop remains the independent emergency mechanism and should remain immediately accessible during all physical tests.

---

## 24. Logging

Use:

```bash
--log-csv <path>
```

Example:

```bash
--log-csv outputs/vla/live/cycle1_step20000_dryrun.csv
```

The runner logs fields including:

```text
timestamp
instruction
raw_v
raw_omega
safe_v
safe_omega
safety_reason
inference_latency_ms
left_velocity_turns_s
right_velocity_turns_s
camera_age_s
state_age_s
deadman_enabled
```

This log should be preserved for every physical test.

It can later support Training Cycle 2 failure analysis and supervised correction collection.

---

## 25. Useful runtime monitoring

### Jetson hardware

```bash
tegrastats
```

Watch:

```text
RAM
CPU
GR3D_FREQ / GPU utilization
temperature
power
```

### ROS camera rate

```bash
ros2 topic hz /camera/left/image_raw
```

### VLA output

```bash
ros2 topic echo /cmd_vel_vla
```

### Final selected rover command

```bash
ros2 topic echo /cmd_vel
```

Use `/cmd_vel` only as an observation/diagnostic topic here. The VLA runner itself must never publish directly to it.

---

## 26. Common problems

### `torch.cuda.is_available()` is False

Check whether generic PyPI PyTorch replaced the Jetson-specific NVIDIA build.

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

Do not apply the repository's Windows CUDA wheel command to the Jetson.

Use the PyTorch package compatible with the board's installed JetPack release.

---

### `rclpy` cannot be imported

ROS2 may not be sourced into the shell/environment used by the Python process.

Try:

```bash
source /opt/ros/<ROS_DISTRO>/setup.bash
source /path/to/rover_ws/install/setup.bash
python -c "import rclpy"
```

If a virtual environment hides system ROS Python packages, fix the environment rather than installing an unrelated PyPI substitute for ROS2.

---

### Camera preflight fails

Check:

```bash
ros2 topic list
ros2 topic type /camera/left/image_raw
ros2 topic hz /camera/left/image_raw
```

The runner expects real incoming frames, not merely a topic name.

---

### ODrive preflight fails

Check all six configured topics:

```bash
ros2 topic echo /odrive/left/encoder_count --once
ros2 topic echo /odrive/right/encoder_count --once
ros2 topic echo /odrive/left/position --once
ros2 topic echo /odrive/right/position --once
ros2 topic echo /odrive/left/velocity --once
ros2 topic echo /odrive/right/velocity --once
```

Also verify message types match:

```text
configs/teleop_collection.ros2_rover.yaml
```

The source rejects incoherent telemetry snapshots whose six messages are too far apart in time.

---

### Checkpoint horizon mismatch

The runner intentionally rejects a checkpoint if its saved configuration does not match the current recipe.

The current recipe expects:

```text
chunk_size: 10
n_action_steps: 10
inference_num_steps: 10
```

Use:

```text
configs/vla/physical_rover_continuous.yaml
```

with the current checkpoint.

Do not bypass the validation.

---

### Checkpoint input-contract mismatch

The runner verifies the checkpoint's saved input feature contract.

The real LeRobot feature keys expected by the current model are:

```text
observation.images.front
observation.state
task
```

The physical source is still the front-left camera. `observation.images.front` is simply the LeRobot dataset feature key used when the checkpoint was trained.

Do not rename the checkpoint input key to `observation.images.front_left` in the live runner.

---

### Model runs but rover does not move

Check whether:

```text
--dry-run
```

is still enabled.

Then verify:

```text
/cmd_vel_vla is included in twist_mux
deadman is active
VLA topic priority is lower than joystick
twist_mux is publishing /cmd_vel
```

The runner intentionally does not automatically connect itself to rover motion authority.

---

### Model output is always zero

Check the printed `safety_reason`.

Likely causes include:

```text
deadman_released
stale_data
invalid_output
emergency_stop
```

In dry-run, `emergency_stop` is expected because model output is intentionally prevented from commanding motion.

---

## 27. Recommended test progression

Use this order:

```text
1. Verify Jetson CUDA environment
2. Verify checkpoint files
3. Verify ROS2 camera
4. Verify six ODrive telemetry topics
5. Run ROS2 preflight
6. Benchmark checkpoint on Jetson
7. Run VLA with --dry-run
8. Inspect raw predictions and latency
9. Validate physical sign convention
10. Add /cmd_vel_vla to twist_mux at low priority
11. Confirm joystick override
12. Identify deadman button index
13. Wheels-up supervised test
14. Low-speed supervised floor test
15. Review CSV log
16. Use interventions/failures for Training Cycle 2 data collection
```

Do not skip directly from loading the checkpoint to unsupervised floor motion.

---

## 28. Current Training Cycle 1 deployment command summary

### Dry-run

```bash
python scripts/run_rover_vla.py \
  --checkpoint outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000 \
  --recipe configs/vla/physical_rover_continuous.yaml \
  --instruction "find the red shoe" \
  --camera-topic /camera/left/image_raw \
  --max-linear-velocity <VALIDATED_LOW_LINEAR_LIMIT> \
  --max-angular-velocity <VALIDATED_LOW_ANGULAR_LIMIT> \
  --command-timeout 0.5 \
  --rate-hz 10 \
  --device cuda \
  --noise-mode fixed \
  --noise-seed 42 \
  --dry-run \
  --log-csv outputs/vla/live/cycle1_step20000_dryrun.csv
```

### Supervised live

```bash
python scripts/run_rover_vla.py \
  --checkpoint outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000 \
  --recipe configs/vla/physical_rover_continuous.yaml \
  --instruction "find the red shoe" \
  --camera-topic /camera/left/image_raw \
  --max-linear-velocity <VALIDATED_LOW_LINEAR_LIMIT> \
  --max-angular-velocity <VALIDATED_LOW_ANGULAR_LIMIT> \
  --command-timeout 0.5 \
  --rate-hz 10 \
  --device cuda \
  --noise-mode fixed \
  --noise-seed 42 \
  --require-deadman \
  --deadman-button-index <BUTTON_INDEX> \
  --log-csv outputs/vla/live/cycle1_step20000_supervised.csv
```

---

## 29. Current status

At the end of Training Cycle 1:

- The continuous-action architecture has been proven capable of fitting rover demonstrations.
- The corrected full-data model has a real train-to-test generalization gap.
- The zero-omega-weighted 20,000-step checkpoint is the current best candidate.
- The checkpoint is appropriate for **dry-run and carefully supervised low-speed testing**.
- It is **not yet an autonomous-deployment checkpoint**.
- Training Cycle 2 should use supervised physical rollouts and human corrections to expand the dataset and improve held-out generalization.
