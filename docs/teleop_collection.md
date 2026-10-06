# Rover teleoperation collection: pilot plan

Status: **collection tooling is built and mock-tested. No physical rover data has been collected.**
Nothing in this repository talks to the rover's motors, cameras, or telemetry yet. Those
interfaces are placeholders until the hardware team answers the questions in
"Open hardware questions" below.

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
| Promotion (raw -> RoverEpisode) | `src/vla/converters/teleop.py`, `scripts/promote_teleop_dataset.py` | **blocked**: no confirmed action mapping |
| Validation | `scripts/validate_vla_dataset.py --teleop` | tested |

Raw data goes to `datasets/raw/teleop/<session_id>/`. It is gitignored and never modified after
it is written.

## Action schema

Physical teleop episodes use **schema 2.0**: the action is
`[left_motor_torque_nm, right_motor_torque_nm]` in newton-meters. Positive torque is
forward for both motors, with the same sign convention on each side. Each episode's
`action_source` records whether the action came from `controller_accepted` (the torque
the controller applied, preferred for training) or `operator_requested` (fallback).

Legacy schema 1.0 episodes (simulation and fixture data) keep the velocity action
`[linear_velocity_mps, angular_velocity_radps]`. They are never reinterpreted as
torque. The LeRobot writer refuses to mix schema 1.0 and 2.0 in one dataset.

The promotion script still refuses to run until `action_mapping` is implemented in code.
Whether the motor controller reports applied torque back (Question 6) is still open.

## Running a session

```bash
# 1. Check hardware and configuration. Exits 2 while any required row is FAIL.
python scripts/collect_rover_dataset.py --config configs/teleop_collection.yaml --preflight-only

# 2. Collect
python scripts/collect_rover_dataset.py --config configs/teleop_collection.yaml

# 3. Promote (blocked until action_mapping is implemented; always writes alignment_report.json)
python scripts/promote_teleop_dataset.py --session datasets/raw/teleop/<session_id> \
    --output datasets/custom/vla/rover_episodes/<collection_name>

# 4. Validate promoted episodes
python scripts/validate_vla_dataset.py --path datasets/custom/vla/rover_episodes/<collection_name> \
    --dataset --teleop
```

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
  Promotion prefers accepted commands and records which stream it used.
- If the process dies, completed rows are still readable. `scripts/promote_teleop_dataset.py`
  skips `INCOMPLETE` episodes unless `--include-incomplete` is given.

## Open hardware questions

These block collection and promotion. Each answer should be written into
`configs/teleop_collection.yaml`, not guessed.

1. **Motor command interface.** Confirmed: the action is torque in N·m for left and right
   motors. Still to confirm: how the controller takes that torque (direct, or converted from a
   lower-level command inside a hardware adapter), and the controller's torque limits.
   (Blocks promotion; `action_mapping` is not yet implemented.)
2. **Rover telemetry fields.** Which state fields does the rover actually report? The canonical
   `RoverState` needs `x_m`, `y_m`, `yaw_rad`, `linear_velocity_mps`, `angular_velocity_radps`.
   Episodes missing any of these are rejected, never filled in. (Blocks `telemetry_fields`.)
3. **Camera transport.** How are the two Waveshare IMX219 CSI cameras read on the laptop side
   (streaming, capture tool, sensor_id mapping)? Which physical camera is `front_left` and which
   is `front_right`? (Blocks the front-left camera source.)
4. **Telemetry transport.** How does the laptop receive rover telemetry (serial, network, ROS 2
   topic, or other)? Navigation's ROS 2 topic names are owned by the navigation team and are not
   used here.
5. **Teleop input API.** How does the operator's controller send commands, and at what rate?
6. **Accepted-command feedback.** Does the controller report the torque it actually applied,
   and with what timestamp? If not, promotion falls back to `operator_requested` and records
   that in `action_source`.

Also to confirm: the controller update rate, the clock source for each stream, and safety action
bounds. Action bounds are not invented; `validate_teleop_promoted_episode` warns when none are set.

Not in scope and not planned here: LiDAR or IMU as a VLA input (navigation-owned, enforced in
`src/vla/hardware.py`), and any change to navigation or SLAM.

## Pilot plan

**Stage 1: pilot (10-20 episodes).** Goal: prove the chain end to end on the real rover, not
collect training data.

- One instruction, one object category, one environment.
- Record preflight output and the session summary for every session.
- Check the alignment report before trusting anything: match rates, unmatched camera frames,
  dropped-frame counts, timing gaps.
- Do not start training from these episodes. Review them first.

**Stage 2: collection (50-100 episodes).** Only after Stage 1 is clean.

- Vary instruction, category, and environment.
- Include deliberate **stopping examples** (approach, then stop near the target). The simulator
  showed that stop frames are rare and a policy trained without many of them does not learn to
  stop (0% stop accuracy on the toy dataset).
- Include failures and aborts. Label them; do not discard them.
- Use `--preflight-only` before each session.

## Field-day checklist

Before leaving the lab:

- [ ] Open hardware questions 1-6 answered and written into `configs/teleop_collection.yaml`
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

## EDA and dataset handoff

- Teleop data is physical. Simulator and reference-arm data are different sources. Never mix them
  in one dataset or one statistic without a `source` field and a stated reason.
- Each promoted episode records `source: teleop`, `source_version: 1.0-raw`, and `source_run`
  (the session id), so the EDA can filter by source.
- The EDA should read `session_summary.json` and `alignment_report.json` first, then the promoted
  episodes.

## Prerequisites before the first physical SmolVLA training run

All of these must be true. Until then, do not train on rover data.

1. Action mapping implemented in code from the confirmed motor interface (Question 1), producing
   schema 2.0 torque actions.
2. Telemetry provides all five `RoverState` fields (Question 2).
3. Promotion produces episodes that pass `validate_vla_dataset.py --teleop` with no ERROR.
4. Safety action bounds configured from hardware limits, not guessed.
5. At least the Stage 1 pilot is complete, reviewed, and its alignment report is acceptable.
6. A closed-loop rollout path exists for evaluation. Offline action agreement alone is not enough.
7. Training is started by hand after review. Collection never triggers training automatically.
