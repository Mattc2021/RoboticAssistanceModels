# Rover teleoperation collection: pilot plan

Status: **collection tooling and read-only ROS2 hardware hooks are implemented.**
An initial raw teleop telemetry log has been captured from the physical rover, but no promoted
physical schema 2.0 RoverEpisode exists yet. This repository still does not publish motor
commands; physical collection observes the rover through ROS2 and remains blocked from training
promotion until the verified state/action conversion is complete.

## What exists

| Piece | Path | State |
|---|---|---|
| Single entry point | `scripts/collect_rover_dataset.py --config configs/teleop_collection.yaml` | runs preflight; blocks while any required source is unconfigured |
| Config | `configs/teleop_collection.yaml` | every hardware-dependent value is empty or `unconfigured` on purpose |
| Raw recorder (immutable) | `src/vla/teleop/recorder.py` | tested with replay sources |
| Source interfaces | `src/vla/teleop/sources.py` | abstract + Unconfigured / Replay / Mock; `WebcamDevCameraSource` is DEV ONLY |
| Session + preflight | `src/vla/teleop/session.py` | tested |
| Terminal keys | `src/vla/teleop/terminal.py` | tested |
| Alignment | `src/vla/teleop/synchronization.py` | tested |
| Promotion (raw -> RoverEpisode) | `src/vla/converters/teleop.py`, `scripts/promote_teleop_dataset.py` | mapping implemented (wheel velocity); still needs real raw session data with `left/right_wheel_velocity_mps` command fields |
| Validation | `scripts/validate_vla_dataset.py --teleop` | tested |
| Splitting (by whole episode) | `scripts/create_vla_splits.py` | tested |
| Training-data manifest | `scripts/build_teleop_manifest.py` | tested; filters to `source == "teleop"` by default |
| Physical-data EDA | `scripts/run_physical_teleop_eda.py` | tested on synthetic stand-in data; refuses to run on non-teleop episodes |
| Software pipeline fixtures (NOT physical data) | `tests/vla/fixtures/wheel_velocity_fixtures/` (`scripts/_gen_wheel_velocity_fixture.py`) | 5 schema 2.0 `synthetic_fixture` episodes; proven through a real SmolVLA forward pass |
| ROS2 adapters (read-only hooks) | `src/vla/teleop/ros2_sources.py` | camera/ODrive-telemetry/Twist-command adapters over one shared bridge; unit-tested without ROS2 installed; see "Physical ROS2 data path" below |
| ROS2 diagnostic (read-only) | `scripts/check_ros2_rover_interfaces.py` | reports publisher/sample status per topic; never publishes |
| Real-rover config template | `configs/teleop_collection.ros2_rover.yaml` | NOT the default config; fills in confirmed topics, leaves unconfirmed ones blank |

Raw data goes to `datasets/raw/teleop/<session_id>/`. It is gitignored and never modified after
it is written.

## Physical ROS2 data path (read-only hooks -- not yet promotable to schema 2.0)

`src/vla/teleop/ros2_sources.py` adds real ROS2 adapters (`Ros2CameraSource`, `Ros2OdriveTelemetrySource`,
`Ros2TwistCommandSource`) behind one shared `Ros2TeleopBridge` (one rclpy node, one executor/spin
thread). They are read-only: this repository still never publishes a ROS2 message. The goal of
this layer is moving preflight substantially closer to READY against the real rover, not motor
control, and it does not by itself make any episode promotable to schema 2.0 -- see "Remaining
blockers" below.

**CONFIRMED HOOKS** (observed on the real rover's ROS2 graph):

- `/cmd_vel_joy` (`geometry_msgs/Twist`) -- the joystick's requested command, after
  `teleop_twist_joy`, before `twist_mux`. Read by `Ros2TwistCommandSource`, always reported as
  `operator_requested` (never `controller_accepted` -- see "Raw command semantics" below).
- `/cmd_vel` (`geometry_msgs/Twist`) -- `twist_mux`'s selected output. Readable the same way, but
  NOT wired into collection as `teleop_input`: it is the input to `odrive_driver`, not confirmed
  proof of what the controller actually applied (see below). Diagnostic use only, via
  `scripts/check_ros2_rover_interfaces.py`.
- `/joy` (`sensor_msgs/Joy`) and `/joint_states` (`sensor_msgs/JointState`) -- diagnostic-only,
  read via the same bridge, not part of the 4-slot collection pipeline.

**OBSERVED TOPICS / STILL-PENDING TYPES**:

- The rover graph exposes `/camera/left/image_raw` and `/camera/right/image_raw`; those names are
  now populated in `configs/teleop_collection.ros2_rover.yaml`. Exact image encoding and the
  physical left/right sensor mapping are still verified at runtime/bench.
- The rover graph exposes the six raw ODrive telemetry topics:
  `/odrive/left|right/encoder_count`, `/odrive/left|right/position`, and
  `/odrive/left|right/velocity`. Topic names are now populated. Exact scalar ROS message types
  remain TODO(HARDWARE), and the config supports a separate message type per field so counts,
  positions, and velocities do not have to share one type.
- Whether `odrive_driver` publishes an accepted/applied command back at all (hardware question
  5) -- `/cmd_vel` is only known to be `twist_mux`'s *selected* output, not proof the motor
  controller applied it or applied it unmodified. Until a real accepted-command topic is
  confirmed, no source reports `kind="controller_accepted"`.
- The `odrive_driver` <-> ODrive wiring, sign convention, and gear ratio/wheel diameter needed
  for the `turns_per_second -> m/s` conversion (hardware questions 4, 6) -- see the `TODO(HARDWARE)`
  comment directly above `apply_diagnostic_sign_candidate` in `ros2_sources.py`, which documents
  the formula without implementing it.

**Diagnostic command** (read-only; never publishes):

```bash
python scripts/check_ros2_rover_interfaces.py --wait-seconds 3
# add --odrive-topic field=/topic/name (repeatable) once ODrive topics are confirmed
# add --sign-check to also print the diagnostic left/right sign-candidate table
```

It reports, per topic: whether a publisher was seen, whether a sample arrived within the wait
window, and a short decoded summary. It never feeds its sign-candidate table back into stored
data or promotion -- that function (`apply_diagnostic_sign_candidate`) exists only for this
script.

**Raw command semantics**: every command sample this layer records is labelled
`kind="operator_requested"`, matching `CommandSample`'s existing contract
(`src/vla/teleop/sources.py`) -- it is what the operator asked for, not what the motor
controller did. This is unchanged from before ROS2 integration; it just now has a real source
instead of `UnconfiguredTeleopCommandSource`.

**Remaining blockers before any physical schema 2.0 `RoverEpisode` can be promoted**:

1. Confirmed camera topics/encoding (NOT YET CONFIRMED above).
2. Confirmed ODrive telemetry topics (NOT YET CONFIRMED above) -- `robot_telemetry` currently
   can only report raw `turns`/`encoder_count` fields, not the five canonical `RoverState`
   fields (hardware question 13 is unchanged by this work).
3. The `turns_per_second -> m/s` conversion (gear ratio, wheel diameter, motor-vs-wheel turns --
   hardware question 6) -- documented, not implemented; promotion from raw ODrive telemetry to
   `left/right_wheel_velocity_mps` stays blocked until this is confirmed.
4. A verified mapping from the observed body-space `/cmd_vel_joy`
   `[linear_velocity_mps, angular_velocity_radps]` command into canonical schema 2.0
   `[left_wheel_velocity_mps, right_wheel_velocity_mps]`. The software intentionally does not
   guess wheel track or motor-driver kinematics, so promotion remains blocked until that
   hardware/control contract is confirmed.

This is expected: the task behind this section was explicitly to get read-only hooks working
and preflight closer to READY, not to claim schema 2.0 readiness.

### ROS2 data-integrity guarantees

The ROS2 collection layer now enforces several rules before physical data is trusted:

- Cross-topic alignment uses one host-monotonic **receipt clock** for cameras, Twist, and ODrive
  telemetry. ROS header timestamps are retained diagnostically but are never compared directly
  against receipt-time-only topics.
- A cached ROS message is returned to the recorder at most once; a faster collection pump cannot
  duplicate a 20 Hz ROS sample into a higher-rate dataset.
- ODrive snapshots are emitted only after **all six** scalar fields have advanced since the prior
  snapshot and only when their receipt-time skew is within configured `max_skew_s` (default
  0.075 s in the rover template).
- Topic rate estimation uses callback arrival history rather than polling frequency.
- `sensor_msgs/Image.step` padding is respected by the raw image decoder.
- `motor_controller.type: no_feedback` is a read-only sentinel: preflight can honestly pass when
  the rover publishes no accepted-command feedback, `read_accepted()` returns None, and
  `send()` always refuses to move hardware.

## Control boundary

```
SmolVLA / teleop expert
        |
        v
left/right wheel velocity [m/s]      <-- this is schema 2.0's RoverAction; the dataset/VLA
        |                                boundary stops here
        v
motor-driver ROS2 node
        |
        v
convert m/s -> turns/s
        |
        v
ODrive
        |
        v
motors
```

The VLA never commands torque directly, and never commands ODrive turns/second directly.
The motor-driver node owns the hardware-specific `wheel_velocity_mps -> turns_per_second ->
ODrive` conversion; nothing under `src/vla/` or `scripts/` implements or guesses that
conversion, or ODrive control logic.

## Action schema

Physical teleop episodes use **schema 2.0**: the action is
`[left_wheel_velocity_mps, right_wheel_velocity_mps]` in meters/second. Positive velocity
drives the rover forward on each wheel; negative drives it backward. The same canonical
sign convention applies to both wheels -- if a physical motor is wired or mounted inverted,
normalizing that sign is the hardware adapter's job, below this schema, never this
contract's. Each episode's `action_source` records whether the action came from
`controller_accepted` (the velocity the controller actually applied, preferred for
training) or `operator_requested` (fallback, when no accepted stream exists).

Legacy schema 1.0 episodes (simulation and fixture data) keep the velocity action
`[linear_velocity_mps, angular_velocity_radps]`. They are never reinterpreted. The
LeRobot writer refuses to mix schema 1.0 and 2.0 in one dataset.

The promotion mapping is a confirmed, direct pass-through implemented in code
(`vla.converters.teleop.wheel_velocity_action_mapping`) -- promotion is no longer
blocked waiting on motor-interface semantics. It is still blocked per episode if that
episode's raw `command_fields` don't include both `left_wheel_velocity_mps` and
`right_wheel_velocity_mps`.

> **SUPERSEDED DESIGN DECISION.** An earlier revision of this document described schema
> 2.0 as motor torque (`left_motor_torque_nm`/`right_motor_torque_nm`, N·m). The rover
> builder clarified that the motor-control software works in wheel velocity, and that the
> motor-driver node (not this dataset layer) owns the velocity -> turns/second -> ODrive
> conversion. No real torque dataset was ever collected under that design; it is recorded
> here, not erased, since earlier sessions' work referenced it.

## Software pipeline validation (synthetic fixtures -- not physical data)

`tests/vla/fixtures/wheel_velocity_fixtures/` holds 5 small schema 2.0 episodes, built by
`scripts/_gen_wheel_velocity_fixture.py`: target centered, target left, target right, target
reached (stop), and a corrective-then-reverse trajectory. Every one of them has
`metadata.source == "synthetic_fixture"`, never `"teleop"` -- they prove the software path
works, and are never cited as rover evidence (see "Dataset provenance" below).

They are proven through the full path: save/load round trip, `validate_vla_dataset.py`
(0 errors), `src/vla/lerobot_writer.py` (writes the real `WHEEL_VELOCITY_ACTION_SCHEMA_2_0`
dataset), a fresh `LeRobotDataset` reload, and one real SmolVLA forward pass with a finite
loss (`tests/vla/test_wheel_velocity_fixture_pipeline_integration.py`, `pytest -m
vla_integration`). No training step runs against them -- forward pass only.

## Running a session

```bash
# 1. Check hardware and configuration. Exits 2 while any required row is FAIL.
python scripts/collect_rover_dataset.py --config configs/teleop_collection.yaml --preflight-only

# 2. Collect
python scripts/collect_rover_dataset.py --config configs/teleop_collection.yaml

# 3. Promote (always writes alignment_report.json; promotes any episode whose raw
#    command_fields include left/right_wheel_velocity_mps, rejects the rest with a reason)
python scripts/promote_teleop_dataset.py --session datasets/raw/teleop/<session_id> \
    --output datasets/custom/vla/rover_episodes/<collection_name>

# 4. Validate promoted episodes
python scripts/validate_vla_dataset.py --path datasets/custom/vla/rover_episodes/<collection_name> \
    --dataset --teleop

# 5. Split by whole episode, never by frame
python scripts/create_vla_splits.py --episodes-dir datasets/custom/vla/rover_episodes/<collection_name> \
    --output datasets/custom/vla/splits/<collection_name>.yaml

# 6. Build the training-data manifest (never deletes a bad episode -- just marks it excluded)
python scripts/build_teleop_manifest.py --episodes-dir datasets/custom/vla/rover_episodes/<collection_name> \
    --splits datasets/custom/vla/splits/<collection_name>.yaml \
    --output datasets/custom/vla/manifests/<collection_name>_manifest.csv

# 7. Run physical-data EDA and review it -- required before Stage C collection or any training
python scripts/run_physical_teleop_eda.py --episodes-dir datasets/custom/vla/rover_episodes/<collection_name> \
    --splits datasets/custom/vla/splits/<collection_name>.yaml \
    --alignment-report datasets/custom/vla/rover_episodes/<collection_name>/alignment_report.json \
    --output outputs/eda/physical_teleop/<collection_name>

# 8. Only after review: build the LeRobot dataset and train by hand (never automatic)
python scripts/build_vla_dataset.py --episodes-dir datasets/custom/vla/rover_episodes/<collection_name> \
    --repo-id rover/<collection_name> --output datasets/custom/vla/lerobot/<collection_name>
python scripts/train_rover_vla.py --dataset-root datasets/custom/vla/lerobot/<collection_name> \
    --splits datasets/custom/vla/splits/<collection_name>.yaml --output outputs/vla/training/<run>
```

Collection never triggers any of steps 3-8 automatically. Each is a separate, hand-run command,
and step 8 (training) is never run until a person has reviewed step 7's EDA output.

`scripts/train_rover_vla.py`/`scripts/evaluate_rover_vla.py` currently accept only legacy schema
1.0 velocity datasets (`TODO(VLA)` in both files) -- step 8's training command is the target
sequence, not yet runnable on real schema 2.0 wheel-velocity data until that TODO is resolved.

Keys during collection: `N` new episode (asks instruction, category, instance, environment, notes),
`S` start recording, `E` end, `K` success, `F` failure (requires a reason), `A` abort (keeps partial
data), `Q` quit. `X` is disabled: there is **no software ESTOP** in this repository. Use the
physical E-stop process.

Preflight refuses to start while any of these is true: an unconfigured required source, an empty
`session.operator`, empty `telemetry_fields` or `command_fields`, or `estop.available: true`.

## Recording rules

- Camera frames are offered to a bounded per-camera queue (`camera_queue_size`). When the queue
  is full, the **oldest** frame is evicted and a `DROPPED_FRAME` event is logged with its index.
  Offered = saved + dropped; nothing disappears silently.
- Raw timestamps are stored exactly as received. Nothing is interpolated, re-sorted, or clamped.
- Telemetry and commands are written only for fields listed in the config. Undeclared fields are
  rejected. A declared field that is missing for a row is written as an empty cell.
- A command record is `controller_accepted` (what the controller applied) or `operator_requested`.
  Promotion prefers accepted commands and records which stream it used in `action_source`.
  Streams are never mixed within one episode.
- If the process dies, completed rows are still readable. `scripts/promote_teleop_dataset.py`
  skips `INCOMPLETE` episodes unless `--include-incomplete` is given.

## Open hardware questions

These block collection, promotion, or training on bounds-checked data. Each answer should be
written into `configs/teleop_collection.yaml` or `configs/hardware.yaml`, not guessed.

**TODO(HARDWARE):**

1. Confirm the exact left/right wheel-velocity command ROS2 interface (topic, message type).
2. Confirm the command update rate.
3. Confirm command timeout/watchdog behavior (what happens if commands stop arriving).
4. Confirm min/max per-wheel velocity limits (feeds `configs/teleop_collection.yaml`'s
   `wheel_velocity_bounds`, currently null -- no values are invented).
5. Confirm whether accepted/applied velocity is published back (feeds `action_source`; if not,
   promotion falls back to `operator_requested`).
6. Confirm ODrive telemetry fields and ROS2 topic (measured wheel velocity, encoder position,
   motor current, torque estimate if available, DC bus voltage, controller/motor faults,
   accepted command, timestamps -- the motor-driver node must publish these before the teleop