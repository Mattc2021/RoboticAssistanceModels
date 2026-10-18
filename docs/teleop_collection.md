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
left/right wheel velocity [m/s]      <-- canonical schema 2.0 RoverAction
        |
        v
verified rover-control adapter        <-- still requires confirmed differential-drive mapping
        |
        v
/cmd_vel body-space Twist
        |
        v
odrive_driver / motor-control stack
        |
        v
hardware-specific conversion
        |
        v
ODrive
        |
        v
motors
```

The VLA never commands torque directly and never commands ODrive turns/second directly.
The observed physical interface is currently `/cmd_vel` body-space Twist, so the exact
wheel-m/s <-> Twist/control mapping must be verified before closed-loop use. Nothing under
`src/vla/` guesses hardware geometry, gearing, or ODrive control semantics.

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