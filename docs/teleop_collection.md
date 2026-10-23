# Rover teleoperation collection: pilot plan

Status: **collection tooling and read-only ROS2 hardware hooks are implemented, and promotion
to schema 3.0 (the current physical rover contract -- see docs/vla.md) is unblocked in code.**
An initial raw teleop telemetry log has been captured from the physical rover. This repository
still does not publish motor commands; physical collection observes the rover through ROS2
only. No physical schema 3.0 training run has happened yet -- promotion being unblocked is not
the same as training having started; see "Prerequisites" below.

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
| Promotion (raw -> RoverEpisode) | `src/vla/converters/teleop.py`, `scripts/promote_teleop_dataset.py` | defaults to schema 3.0 (Twist action, raw ODrive state); `--schema-version 2.0` kept for historical wheel-velocity fixtures/tests only |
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

## Physical ROS2 data path (read-only hooks -- promotable to schema 3.0)

`src/vla/teleop/ros2_sources.py` adds real ROS2 adapters (`Ros2CameraSource`, `Ros2OdriveTelemetrySource`,
`Ros2TwistCommandSource`) behind one shared `Ros2TeleopBridge` (one rclpy node, one executor/spin
thread). They are read-only: this repository still never publishes a ROS2 message. The goal of
this layer is moving preflight substantially closer to READY against the real rover, not motor
control.

**Schema 3.0 superseded schema 2.0 as the promotion target** (see
`src/vla/schemas.py` and docs/vla.md's "Schema 3.0" section): schema 2.0
needed canonical wheel velocity in m/s and the five `RoverState` fields
(x/y/yaw/v/omega), neither of which this ROS2 path -- or any real rover
session -- has ever produced. Schema 3.0 instead requires exactly what the
six raw ODrive topics and `/cmd_vel_joy` actually provide, so promotion
from a real ROS2-collected session is no longer blocked on an
unconfirmed hardware conversion -- see "Remaining verification" below for
what is still worth confirming before trusting the data's quality.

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

**Remaining verification** (does not block schema 3.0 promotion mechanically, but matters for
trusting the data once collected):

1. Camera topic/encoding verification at the bench -- `/camera/left|right/image_raw` names are
   populated in `configs/teleop_collection.ros2_rover.yaml`, but the exact encoding and physical
   left/right sensor mapping are still confirmed at runtime, not guessed.
2. Whether `odrive_driver` publishes an accepted/applied command back at all (hardware question
   5) -- until a real accepted-command topic is confirmed, every schema 3.0 action comes from
   `kind="operator_requested"` (`action_source` records this per episode).
3. The `odrive_driver` <-> ODrive wiring/sign convention and the `turns_per_second -> m/s`
   conversion (gear ratio, wheel diameter, motor-vs-wheel turns -- hardware question 6) remain
   genuinely undone. Schema 3.0 does not need either of these (it records raw turns/second and a
   body-space Twist action directly), but they would still matter for any future schema that
   wants wheel velocity in m/s.

**Schema 2.0 remains historical/experimental**: it needed a verified mapping from body-space
`/cmd_vel_joy` into `[left_wheel_velocity_mps, right_wheel_velocity_mps]`, which no real ROS2
session has ever produced (hardware questions 4/6 above). `wheel_velocity_action_mapping` is kept
only for fixtures/tests built directly with canonical wheel-m/s fields, never for data collected
through this ROS2 path.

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
linear_velocity_mps, angular_velocity_radps      <-- canonical schema 3.0 action (LegacyVelocityAction,
        |                                            reused verbatim -- the SAME body-space Twist quantity)
        v
/cmd_vel_joy (geometry_msgs/Twist)                <-- the VLA's command IS this topic's content; no
        |                                            conversion layer in between
        v
teleop_twist_joy -> twist_mux -> odrive_driver
        |
        v
hardware-specific conversion (turns/second, ODrive control -- NOT this repository's concern)
        |
        v
ODrive
        |
        v
motors
```

The VLA never commands torque, PWM, or ODrive turns/second directly, and -- as of schema
3.0 -- it never needs to command wheel velocity in m/s either: its action is the exact
body-space Twist the rover already consumes. Nothing under `src/vla/` guesses hardware
geometry, gearing, or ODrive control semantics.

## Action schema

Physical teleop episodes default to **schema 3.0** (the current physical rover contract --
see `src/vla/schemas.py` and docs/vla.md's "Schema 3.0" section): the action is
`[linear_velocity_mps, angular_velocity_radps]`, the same body-space Twist command already
read from `/cmd_vel_joy`. It is `LegacyVelocityAction`, reused verbatim from schema 1.0 (same
type, same sign convention: positive linear = forward, positive angular = counterclockwise/left)
-- not a new, duplicate type, because the quantity is genuinely identical. The promotion mapping
(`vla.converters.teleop.twist_passthrough_action_mapping`) is a direct pass-through of the raw
command's `linear_velocity_mps`/`angular_velocity_radps` fields. Each episode's `action_source`
records whether the action came from `controller_accepted` (preferred, when a verified accepted
stream exists -- see "Remaining verification" above) or `operator_requested` (today's only real
source).

Schema 3.0's canonical state is the six raw ODrive telemetry fields
(`left/right_encoder_count`, `left/right_position_turns`, `left/right_velocity_turns_s`) --
`PhysicalRoverState`, not the legacy `RoverState` ([x_m, y_m, yaw_rad, v, omega]). Promotion
requires exactly these six fields in the raw session's declared `telemetry_fields`; it never
requires x_m/y_m/yaw_rad or wheel velocity in m/s, since the rover does not expose them.

**Schema 2.0 (historical/experimental)**: the action is
`[left_wheel_velocity_mps, right_wheel_velocity_mps]` in meters/second, with the same per-wheel
sign convention. `vla.converters.teleop.wheel_velocity_action_mapping` is kept only for
fixtures/tests built directly with canonical wheel-m/s command fields -- no real ROS2 session has
ever produced them, so no physical episode should be promoted to schema 2.0. **Schema 1.0
(historical/simulation)**: the action is `[linear_velocity_mps, angular_velocity_radps]`,
identical in shape to schema 3.0's but used by simulation/fixture data, never physical sessions.
None of the three schemas are ever reinterpreted into one another, and the LeRobot writer refuses
to mix schema versions in one dataset. Pass `--schema-version 2.0` to
`scripts/promote_teleop_dataset.py` to promote historical fixtures/sessions against the
(no-longer-default) wheel-velocity schema instead.

> **SUPERSEDED DESIGN DECISIONS.** An earlier revision of this document described the physical
> action as motor torque (`left_motor_torque_nm`/`right_motor_torque_nm`, N·m); the rover builder
> clarified the control software works in wheel velocity, not torque. A later revision then made
> wheel velocity (schema 2.0) the physical target; first real ROS2 hardware integration showed
> the rover does not expose that interface either -- only raw ODrive turns and a body-space Twist
> command, which schema 3.0 now reflects. No real torque or wheel-m/s dataset was ever collected
> under either superseded design; both are recorded here, not erased, since earlier sessions'
> work referenced them.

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

Schema 3.0 has no equivalent hand-built, GPU-proven fixture set yet -- its software path is
instead covered by ordinary unit/integration tests (`tests/vla/teleop/test_physical_schema_conversion.py`,
`tests/vla/test_lerobot_writer.py`'s physical-episode tests, `tests/vla/test_episode.py`'s
round-trip test), which don't need GPU/SmolVLA. A `pytest -m vla_integration`-level forward-pass
proof for schema 3.0, mirroring the schema 2.0 fixtures above, has not been built.

## Running a session

```bash
# 1. Check hardware and configuration. Exits 2 while any required row is FAIL.
python scripts/collect_rover_dataset.py --config configs/teleop_collection.yaml --preflight-only

# 2. Collect
python scripts/collect_rover_dataset.py --config configs/teleop_collection.yaml

# 3. Promote (always writes alignment_report.json; defaults to schema 3.0 -- requires the raw
#    session's telemetry_fields to cover the six ODrive fields and command_fields to cover
#    linear_velocity_mps/angular_velocity_radps; rejects the rest with a reason. Pass
#    --schema-version 2.0 to promote historical wheel-velocity fixtures/sessions instead.)
python scripts/promote_teleop_dataset.py --session datasets/raw/teleop/<session_id> \
    --output datasets/custom/vla/rover_episodes/<collection_name> \
    --config configs/teleop_collection.ros2_rover.yaml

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

`scripts/train_rover_vla.py`/`scripts/evaluate_rover_vla.py` read schema_version/action_fields
from the written dataset's own metadata and accept schema 1.0, 2.0, or 3.0 generically -- step
8's training command is runnable on real schema 3.0 physical data once Stage A/B are complete
and reviewed (see "Prerequisites" below); no physical SmolVLA training run has happened yet.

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
written into `configs/teleop_collection.yaml` or `configs/hardware.yaml`, not guessed. Items
marked **CONFIRMED** below were answered by first ROS2 hardware integration and schema 3.0 (see
"Physical ROS2 data path" and docs/vla.md's "Schema 3.0" section) -- kept here rather than
deleted, since schema 2.0's own promotion path still depends on the un-confirmed version of them.

**TODO(HARDWARE):**

1. **CONFIRMED** for schema 3.0 (not for schema 2.0): the rover's command ROS2 interface is
   `/cmd_vel_joy` (`geometry_msgs/Twist`, body-space linear/angular velocity) -- not
   left/right wheel-velocity. Schema 2.0 would still need an exact left/right wheel-velocity
   ROS2 interface, which does not exist on this rover; that is why schema 2.0 stays historical.
2. Confirm the command update rate.
3. Confirm command timeout/watchdog behavior (what happens if commands stop arriving).
4. Confirm min/max per-wheel velocity limits (feeds `configs/teleop_collection.yaml`'s
   `wheel_velocity_bounds`, currently null -- no values are invented).
5. Confirm whether accepted/applied velocity is published back (feeds `action_source`; if not,
   promotion falls back to `operator_requested`).
6. Confirm ODrive telemetry fields and ROS2 topic (measured wheel velocity, encoder position,
   motor current, torque estimate if available, DC bus voltage, controller/motor faults,
   accepted command, timestamps -- the motor-driver node must publish these before the teleop
   collector can consume them; none are invented here).
7. Confirm whether the BNO085 or the camera-module IMU will be used (or both).
8. Confirm the IMU ROS2 topic and rate. Raw telemetry recording already accepts optional IMU
   fields (timestamps, quaternion orientation) once exposed -- it is not converted to Euler/yaw
   and not fabricated here; that stays a later, explicit decision.
9. Confirm the camera access method on the Jetson (ROS2 node, GStreamer, V4L2, or other).
10. Confirm the camera transport to the dev laptop.
11. Confirm the camera frame timestamp source.
12. Confirm the front-left/front-right physical sensor mapping (`sensor_id` in
    `configs/hardware.yaml`, currently null).
13. Confirm the physical source of the five canonical `RoverState` fields (`x_m`, `y_m`,
    `yaw_rad`, `linear_velocity_mps`, `angular_velocity_radps`) -- localization for pose,
    odometry or a wheel-velocity-derived estimate for the velocity fields. This remains a real
    blocker for schema 1.0/2.0-style promotion and for any future schema that wants localization,
    but it is **no longer a blocker for schema 3.0**, whose canonical state
    (`PhysicalRoverState`) is the six raw ODrive fields the rover actually publishes, not
    `RoverState` -- that was the state-contract revision this question anticipated.

Not in scope and not planned here: LiDAR or IMU as a mandatory VLA input (navigation-owned,
enforced in `src/vla/hardware.py`), ODrive control logic, motor firmware, and any change to
navigation or SLAM.

## Physical dataset stages

Three stages, each gated on reviewing the one before it. Exact episode counts are targets, not
hard requirements -- data quality and variation matter more than hitting a number, and none of
these stages should be forced into artificial balance if that makes field collection unsafe.

### Stage A -- integration dataset (5-10 episodes)

Goal: prove the chain end to end on the real rover, not collect training data.

- One object, one environment if possible.
- Purpose is purely to verify: camera capture, command signs, wheel-velocity units, timestamps,
  telemetry, raw recording, promotion, validation, and alignment.
- Do not train on this dataset. Review every session's preflight output, session summary, and
  alignment report (match rates, unmatched camera frames, dropped-frame counts, timing gaps)
  before trusting anything downstream of it.

### Stage B -- pilot physical dataset (approximately 20-30 episodes)

Only after Stage A is clean. Limited object variety, but vary:

- target left / center / right, target distance, starting orientation, approach path, stopping
  behavior, and a small number of instruction paraphrases.

Run `scripts/run_physical_teleop_eda.py` (see "Physical dataset EDA" below) after this
collection and **before** Stage C. Use it to catch action imbalance, stop imbalance, timing
problems, category imbalance, instruction imbalance, dropped-frame problems, telemetry quality
issues, and alignment quality -- do not proceed to large-scale collection without reviewing it.

### Stage C -- first training dataset (approximately 75-150 episodes)

Only after Stage B's EDA is clean. Target variation in: physical object instance, object
category, target left/center/right, near/medium/far distance, rover starting orientation,
environment/background, language paraphrase, approach speed, correction behavior, and stopping
distance. Report the actual distribution (via the manifest and EDA) and rebalance later if
needed, rather than forcing balance that would make field collection unsafe.

### Deliberately collect stop examples

Previous simulated data showed STOP behavior is underrepresented (0% stop accuracy on the toy
dataset, Day 6.5). During successful demonstrations, continue recording briefly after the rover
reaches the target -- roughly 0.5-1.0 seconds of legitimate stationary behavior, recording real
zero-velocity commands only. At ~10 Hz this naturally yields about 5-10 real stop frames per
successful episode. This is preferred over synthetic oversampling or duplicated frames -- never
artificially duplicate frames to manufacture stop examples.

### Keep corrective demonstrations

Do not automatically discard a trajectory just because the operator made a small correction
(a slight over-turn followed by correction, an initial heading error followed by recovery, a
target temporarily off-center followed by steering correction). These teach recovery behavior
and are valuable training signal, not noise.

Only mark an episode excluded (via the manifest's `include_in_training`, never by deletion) when
the data is actually invalid: camera stream failure, telemetry loss, command loss, timestamp
corruption, accidental operator input, or a safety intervention that makes the action ambiguous.
Even excluded episodes stay in raw storage -- see "Training data manifest" below.

### Preserve causal alignment

A valid imitation-learning sample is visual observation at time *t*, plus measured rover state
at time *t*, plus the expert command associated with time *t* -- exactly what the alignment
engine (`src/vla/teleop/synchronization.py`) already ties together by timestamp. Never build a
large manually-labelled dataset by pairing arbitrary images with guessed actions. The
`synthetic_fixture` episodes above are the only hand-constructed action labels in this
repository, and they are software validation only -- never physical training evidence (see
"Dataset provenance" below).

## Dataset splitting

Never split individual frames. `scripts/create_vla_splits.py` splits by whole episode (the
default `--group-by episode`), and no episode may appear in more than one split -- the script's
own leakage check and `src/analysis/vla_eda.py`'s `split_summary` both verify this. The first
training run should use this ordinary episode-level split; the report should state that
explicitly. Once enough physical data exists, `--group-by object` or `--group-by environment`
support harder holdouts (unseen object instance, unseen environment); unseen instruction
paraphrase and unseen starting configuration are not yet implemented grouping keys.

## Training data manifest

`scripts/build_teleop_manifest.py` builds an explicit per-episode manifest (never a per-frame
one) recording: `episode_id`, `source_run` (session), `schema_version`, `source` (filtered to
`"teleop"` by default), `object_category`, `object_instance_id`, `environment_id`, `success`,
`action_source`, `usable_frame_count`, `split`, `include_in_training`, and `exclusion_reason`.

An episode is excluded from training (`include_in_training: false`) without ever being deleted:
automatically when `validate_episode_directory` finds a real ERROR, or manually via a
`--exclusions` YAML file (`episode_id: reason`) for judgment calls the validator cannot make --
camera stream failure, telemetry/command loss, timestamp corruption, accidental operator input,
or an ambiguous safety intervention. Raw and promoted files for an excluded episode are
untouched; only the manifest records the exclusion.

## Field-day checklist

Before leaving the lab:

- [ ] Open hardware questions 1-13 answered and written into `configs/teleop_collection.yaml` or `configs/hardware.yaml`
- [ ] `session.operator` set
- [ ] `--preflight-only` shows READY with every required row PASS
- [ ] Physical E-stop tested by the team, with its process written down
- [ ] Enough disk space (`min_free_disk_gb`)
- [ ] A dry run with the rover stationary, all three camera/telemetry/command streams visible

During each episode:

- [ ] Instruction, category, environment entered
- [ ] Session started with `S`, ended with `E`, outcome labelled (`K`/`F`/`A`)
- [ ] Failure reasons written

After each session:

- [ ] `session_summary.md` checked: episode counts, dropped frames, camera Hz
- [ ] `recover_session` output checked for any `INCOMPLETE` episode
- [ ] Raw data copied to backup storage (raw is the source of truth)

## Physical dataset EDA

`scripts/run_physical_teleop_eda.py` runs after Stage B and must be reviewed before Stage C
collection or any physical training (Stage B's own section above). It refuses to run (exit 2)
if any episode under `--episodes-dir` is not `source == "teleop"`, so a physical result can
never silently absorb `synthetic_fixture` or legacy-simulation frames -- comparing across
sources is a separate, explicitly labelled analysis, never this script.

It reports, all labelled **PHYSICAL TELEOP DATA**: episode duration and frame counts,
instruction frequency, object category and (when known) object instance distribution, left and
right wheel-velocity distributions, differential wheel velocity, action balance (including STOP
proportion and the straight/left/right/reverse/spin breakdown), outliers, state-to-action
correlation, sampling-interval distribution, success/failure counts, and train/validation/test
counts. Dropped-frame and unmatched-telemetry/command counts come from `--alignment-report`
(`alignment_report.json`) and `--session-summary` (`session_summary.json`), since those aren't
derivable from promoted episodes alone.

**Not yet updated for schema 3.0**: this script and its underlying `src/analysis/vla_eda.py`
helpers were built around schema 2.0's per-wheel action shape (left/right wheel velocity
distributions, differential wheel velocity) -- they have not been made schema-aware the way
`validation.py`/`lerobot_writer.py`/`evaluation.py` were. Running it against a schema 3.0
dataset is expected to need that same treatment first; this is flagged here rather than
assumed to already work.

## Dataset provenance

Four kinds of data exist or will exist in this project, and no result should describe one as
another:

| Kind | `source` value | Purpose |
|---|---|---|
| Synthetic fixture | `synthetic_fixture` | Software pipeline validation only (schema 1.0: `tests/vla/fixtures/simple_rover_episode/`; schema 2.0: `tests/vla/fixtures/wheel_velocity_fixtures/`; schema 3.0: no hand-built fixture set yet, see "Software pipeline validation" above) |
| Legacy simulation | `simulation`, schema 1.0 | Historical pipeline validation (the removed toy simulator's `approach_v1` episodes) -- a previous experiment, not current rover evidence |
| Physical teleop | `teleop`, schema 3.0 (default) or 2.0 (historical) | Real rover training and evaluation -- the only kind that is ever physical rover evidence. Schema 3.0 is the current promotion target; no schema 2.0 physical episode was ever promoted (no real session ever produced canonical wheel-m/s) |
| External reference | n/a (`lerobot/svla_so100_pickplace`) | Framework/model validation only (Day 6.0) -- a 6-DoF arm, not the rover |

See `docs/vla.md`'s "Four kinds of provenance" table for the same distinction in the VLA
pipeline's own history.

## Prerequisites before the first physical SmolVLA training run

All of these must be true. Until then, do not train on rover data.

1. Action mapping: already implemented in code (`twist_passthrough_action_mapping`), producing
   schema 3.0's `[linear_velocity_mps, angular_velocity_radps]` action directly from the raw
   `/cmd_vel_joy` command fields. No longer a blocker.
2. Telemetry provides all six `PhysicalRoverState` fields (confirmed ODrive topics -- see
   "Physical ROS2 data path" above). No longer a blocker, unlike schema 2.0's five-`RoverState`-field
   requirement, which no real session has ever satisfied.
3. Promotion produces episodes that pass `validate_vla_dataset.py --teleop` with no ERROR
   (default `--schema-version` is now 3.0).
4. Safety action bounds (linear/angular velocity) configured from real hardware limits, not
   guessed -- see `configs/vla.physical_rover.yaml`'s `safety.action_bounds` (currently a
   placeholder, same caveat as `configs/vla.yaml`'s).
5. Stage A (integration) and Stage B (pilot) are both complete and reviewed: alignment reports
   are acceptable. `scripts/run_physical_teleop_eda.py` is NOT yet schema-3.0-aware (see
   "Physical dataset EDA" above) -- its output cannot be trusted for a schema 3.0 dataset
   without that update first.
6. A training-data manifest (`scripts/build_teleop_manifest.py`) and an episode-level split
   (`scripts/create_vla_splits.py`) exist for the dataset about to be trained on.
7. `scripts/train_rover_vla.py`/`scripts/evaluate_rover_vla.py` already accept schema 3.0
   (and 1.0/2.0) generically, reading schema_version/action_fields from the dataset's own
   metadata. No longer a blocker.
8. A closed-loop rollout path exists for evaluation. Offline action agreement alone is not enough.
9. Training is started by hand after review. Collection never triggers training automatically --
   the sequence is collect -> promote -> validate -> split -> manifest -> EDA -> review -> build
   LeRobot dataset -> train, each a separate, hand-run command.