# VLA strategy: proving the external stack, then freezing our own contract

This is the narrative companion to `configs/vla.yaml` (model/device/data-key
settings) and `configs/datasets.yaml` (the `smolvla_reference`/`rover_vla`
registry entries). It covers two separate things built together as Day 6:
whether LeRobot + SmolVLA work at all in this environment (Day 6.0), and
what our own rover-specific data contract looks like independent of that
external stack (Day 6.5).

**Revision note**: Day 6.5's schema was revised once the actual rover
hardware was documented (`configs/hardware.yaml`, new). The rover has two
cameras and no depth sensor, so `RoverObservation` was changed from a
single `rgb_path`/nullable-`depth_path` pair to required `front_left` +
optional `front_right` `CameraObservation`s, with depth removed from the
schema entirely. Everything under "Day 6.5" below reflects that revision.

**This week's addition**: a real, trainable data pipeline on top of that
schema (Tasks 1-4 below) -- a LeRobot dataset writer, the first real
`RoverEpisodeConverter`, a deterministic toy-simulator demonstration
generator, and the first actual SmolVLA training + offline evaluation run
on rover-shaped (not arm-shaped) data. See "This week: a trainable rover
dataset pipeline and first training run" further down.

## Two halves, deliberately kept separate

```
        EXTERNAL STACK                          OUR STACK
             |                                       |
Known LeRobot data (lerobot/svla_so100_pickplace)   RoverTask / RoverState /
             |                                       RoverAction / RoverObservation
          SmolVLA                                    |
             |                                    RoverStep -> RoverEpisode
       train step / checkpoint / reload / infer       |
             |                                    validation (src/vla/validation.py)
             v                                       |
      "the framework works"                    LeRobotAdapter (src/vla/lerobot_adapter.py)
                                                      |
                                                "consumable by the framework,
                                                 without depending on it"
```

`src/vla/schemas.py` (our canonical `RoverEpisode` contract) never imports
`lerobot`. `src/vla/lerobot_adapter.py` is the *only* module that knows
LeRobot's data conventions (`observation.images.*`, `observation.state`,
`action`, `task`). If the project ever swaps training frameworks, only that
one file changes -- LeRobot is a training-framework detail downstream of our
own data model, not our application's core data model.

## Day 6.0: the reference dataset is software validation only

`configs/vla.yaml`'s `reference_dataset.repo_id` points at
`lerobot/svla_so100_pickplace` (50 episodes, 19,631 frames, two cameras
["top", "wrist"], a 6-DoF arm state/action space) purely because it is
known to work with SmolVLA out of the box. It is **not** semantically
representative of the rover (different robot, different task, different
action space entirely) and no result on it should ever be cited as evidence
the rover VLA works -- see `configs/datasets.yaml`'s `smolvla_reference`
entry, which is marked `VALIDATED` for exactly that narrow purpose
(pipeline smoke test), nothing more.

### Real environment findings, worth remembering

**Installing `lerobot[smolvla]` silently breaks two things already working
in this project**, discovered the hard way by re-running the full test
suite immediately after installing it (not assumed to be safe just because
the install itself succeeded):

1. It pulls in a CPU-only `torch`/`torchvision` as a transitive dependency,
   silently downgrading the CUDA build this project depends on
   (`torch.cuda.is_available()` went from `True` to `False`). Fix: redo the
   CUDA wheel-index reinstall (`pip install --index-url
   https://download.pytorch.org/whl/cu130 torch==<version>
   torchvision==<version> --force-reinstall --no-deps`) *after* installing
   or upgrading lerobot, every time.
2. It pulls in `opencv-python-headless`, which conflicts with this
   project's `opencv-contrib-python` (both packages ship a top-level `cv2`
   module; having both installed corrupts the merged install and silently
   drops the CSRT tracker Day 4.75's tracking code depends on --
   `cv2.TrackerCSRT_create()` started raising `AttributeError`). Fix:
   uninstall both, then reinstall only `opencv-contrib-python`.

Both are now documented directly in `requirements.txt` so they aren't
rediscovered the hard way again. **The general lesson: a fresh
`pip install` of anything in this project must be immediately followed by a
full `pytest` run before trusting the environment, not just a `pytest
--collect-only` or an import check** -- both breakages here imported fine;
only the *tests that actually exercise CUDA/CSRT* caught them.

**The reference dataset requires action-chunking (`delta_timestamps`), and
skipping it fails deep inside the model with a confusing error, not an
obviously-relevant one.** SmolVLA (like ACT/Diffusion/pi0-family policies)
trains on a *chunk* of `chunk_size` (50, for `smolvla_base`) future actions
per sample via a flow-matching objective -- not a single-timestep action.
`lerobot_train.py` gets this via `resolve_delta_timestamps(cfg, ds_meta)`
before constructing the `LeRobotDataset`. Building the dataset the naive
way (`LeRobotDataset(repo_id)`, no `delta_timestamps`) doesn't error at
dataset-construction or preprocessing time -- it silently returns a
single-timestep action, and the failure only surfaces deep inside
`SmolVLAPolicy.forward()`'s attention-mask construction as
`RuntimeError: The size of tensor a (227) must match the size of tensor b
(179) at non-singleton dimension 2`. Root-caused by monkeypatching
`make_att_2d_masks` to print the two mask tensors' shapes and noticing the
difference (48) exactly matched `tokenizer_max_length` -- i.e. the model's
attention-mask length accounting and its padding-mask length accounting
disagreed by exactly the language segment once the *actual* action tensor
didn't have the chunk dimension the suffix-embedding code assumed. Fixed by
mirroring `lerobot_train.py`'s own pattern: `src/vla/policy.py`'s
`build_dataset()` always resolves and passes `delta_timestamps`. **If a
future policy type (ACT, Diffusion, pi0, pi05) is ever added here, check
whether it needs the same treatment before assuming a bare
`LeRobotDataset(repo_id)` is enough.**

### What Day 6.0 actually verified (real run, RTX 3090 Ti)

- `lerobot==0.4.4` + SmolVLA import and preflight cleanly (Python, PyTorch,
  CUDA, GPU, LeRobot, SmolVLA, Hub checkpoint access, Hub dataset access all
  `PASS`) -- `python scripts/vla_smoke_test.py --preflight`.
- `lerobot/svla_so100_pickplace` loads and inspects correctly: 50 episodes,
  19,631 frames, keys `observation.images.top` / `observation.images.wrist`
  / `observation.state` / `action`, matching the printed shapes.
- `lerobot/smolvla_base` loads on CUDA: 450,046,176 parameters
  (99,880,992 trainable -- `freeze_vision_encoder`/`train_expert_only` per
  its own checkpoint config), 1,153.8MB GPU memory immediately after load,
  35.5s load time.
- Forward pass: finite loss (817.30), 616ms latency.
- Backward pass (10 steps): finite loss each step, nonzero gradient norm
  (1693.29 on the final step), optimizer steps without CUDA OOM.
- Mini training (100 steps, batch size 2): loss 866.19 -> 492.73 --
  **informational only, not a claim of a useful policy**, per the spec's
  own instruction not to read anything into loss improvement here. Median
  forward latency across the run: 151.2ms. Peak GPU memory: 2,237.3MB.
- Checkpoint saved under `outputs/vla/smoke_tests/<run>/checkpoint/`.
- **Fresh-process reload verified for real**, not just in the same Python
  session: `python scripts/vla_smoke_test.py --checkpoint
  outputs/vla/smoke_tests/<run>/checkpoint --inference-only` in a separate
  process invocation loaded the checkpoint (34.95s load time) and produced
  a finite `[1, 6]`-shaped action (example:
  `[0.965, -4.862, 4.222, 3.551, 14.347, 4.114]` -- an untrained/undertrained
  action, not evidence of a working policy, just proof the lifecycle works).
- Full environment captured to `outputs/vla/smoke_tests/<run>/environment.json`
  (torch 2.10.0+cu130, CUDA 13.0, lerobot 0.4.4, transformers 4.57.6, RTX
  3090 Ti).

Real run: `outputs/vla/smoke_tests/smoke_test_20260924_014941/summary.json`
(gitignored like all `outputs/`, per Day 2's convention -- regenerate with
`python scripts/vla_smoke_test.py --run`). Every field in that file's
`*_pass` group is `true` and `errors` is empty.

## Day 6.5 (revised): the rover's own contract, matched to real hardware

Day 6.5 was revised once the actual rover hardware was documented
(`configs/hardware.yaml`): two Waveshare IMX219 cameras (`front_left`
primary, `front_right` auxiliary) and no depth sensor at all. The schema
below reflects that -- **depth was removed from `RoverObservation`
entirely**, not kept as an always-nullable field, since there is nothing to
make optional. The RPLIDAR C1 and IMU are real components of the rover but
are navigation/hardware-owned and never appear in this schema; see
"Hardware boundary" below for how that's enforced, not just documented.

### Hardware record (`configs/hardware.yaml`, `src/vla/hardware.py`)

`hardware.yaml` is a **descriptive** record of the physical rover, not
driver code -- nothing under `src/vla/` imports a sensor SDK (no
`rplidar`, no ROS), and `tests/vla/test_hardware_config.py` statically
checks that no file under `src/vla/` ever does. `sensor_id` for both
cameras stays `null` until the real Jetson Orin bring-up determines which
physical camera maps to which CSI sensor -- never guessed ahead of the
real hardware.

`HardwareConfig.__post_init__` enforces the architecture boundary at load
time, not just by convention: it **raises** if `hardware.yaml` ever sets
`lidar.vla_input`/`imu.vla_input` to `true`, or points `vla.primary_camera`
at anything other than `front_left`. `configs/vla.yaml`'s own
`hardware_features.lidar_used_by_vla` flag gets the same treatment in
`VLAConfig.__post_init__` -- redundant with hardware.yaml's own guarantee,
but cheap insurance against the two config files drifting apart.

### Schema (`src/vla/schemas.py`)

`ROVER_EPISODE_SCHEMA_VERSION = "1.0"`, separate from Day 5's
`DATASET_SCHEMA_VERSION` (perception datasets and VLA episodes are
different lifecycles and may version independently).

- **`RoverTask`** (frozen): the instruction, stored verbatim. Not parsed
  here -- that's the modular grounding pipeline's job (`src/grounding/`),
  not the VLA dataset layer's.
- **`RoverState`**: `[x_m, y_m, yaw_rad, linear_velocity_mps,
  angular_velocity_radps]`.
- **`RoverAction`** (schema 2.0): `[left_wheel_velocity_mps, right_wheel_velocity_mps]` in m/s, the learned action space. The observed physical rover command path currently exposes body-space /cmd_vel Twist, so a verified adapter is required before this canonical action can drive the real controller. **`LegacyVelocityAction`** (schema 1.0): `[linear_velocity_mps, angular_velocity_radps]`, kept for historical data only. Turns/second, PWM, per-wheel voltage, motor duty cycle, and torque are explicitly disallowed from entering either contract -- that conversion belongs to the motor-driver node, not this schema. (SUPERSEDED DESIGN DECISION: schema 2.0 was originally defined as `[left_motor_torque_nm, right_motor_torque_nm]`; the rover builder clarified the control software works in wheel velocity, not torque, before any torque data was collected.)
- **`CameraObservation`**: `image_path` (a media reference, never an
  embedded array) + its own `timestamp_s`.
- **`RoverObservation`**: a timestamp, a required `front_left:
  CameraObservation` (the primary VLA camera), a `RoverState`, and an
  *optional* `front_right: CameraObservation`. **Two cameras are treated as
  independent observations, not a synchronized stereo pair** -- code must
  never assume `front_left.timestamp_s == front_right.timestamp_s`. No
  depth, no LiDAR scan, no occupancy map, no SLAM pose, no ROS message, no
  Grounding DINO bbox, no Nav2 object, no PWM -- all intentionally absent,
  keeping this contract independent of the modular perception/navigation
  stack.
- **`RoverStep`**: `observation` + `action` only -- no separate top-level
  timestamp; `step.observation.timestamp_s` is the single source of truth
  for when a step occurred.
- **`RoverEpisodeMetadata`** (frozen): provenance (`source` one of
  `simulation` / `teleop` / `classical_navigation` / `synthetic_fixture`,
  plus `source_run`/`source_version`/`source_commit`) and
  generalization-analysis fields (`environment_id`, `object_category`,
  `object_instance_id`, `success`, `failure_reason`, ...) -- all optional
  except `episode_id` and `source`, since most aren't available for every
  source yet.
- **`RoverEpisode`**: `episode_id` + `RoverTask` + `list[RoverStep]` +
  `RoverEpisodeMetadata`. Construction fails fast (raises) if
  `episode_id` doesn't match `metadata.episode_id`.

### Units and sign conventions (frozen)

| Quantity | Unit | Sign convention |
|---|---|---|
| `x_m`, `y_m` | meters, map/world frame | -- |
| `yaw_rad` | radians | 0 faces +x; **positive = counterclockwise (left)** |
| `linear_velocity_mps` | meters/second | **positive = forward**, negative = reverse |
| `angular_velocity_radps` | radians/second | **positive = counterclockwise/left**, negative = clockwise/right |
| `timestamp_s` | seconds | monotonic from episode start (0.0 at the first step) -- never a wall-clock/absolute date; independently per camera for `front_left`/`front_right` |

`tests/vla/test_conventions.py` freezes the sign convention with a concrete
example: the synthetic fixture approaches a target left of center with a
*positive* (left/CCW) angular velocity, since turning left brings a
left-of-center target toward the image's center. A sign mismatch here would
silently invert an entire imitation dataset, which is why it has its own
test rather than living only in a docstring.

### Persistence (`src/vla/episode.py`)

One episode = one directory:

```
<episode_dir>/
├── metadata.yaml   # task, metadata
├── steps.csv       # one row per step: timestamp, task (redundant, for
│                   # consistency checking), state, action,
│                   # front_left/front_right path + timestamp
├── front_left/     # per-camera image files (a converter writes these)
└── front_right/    # optional -- absent if the episode has no right-camera frames
```

Never a single giant blob, and never an embedded media array -- consistent
with Day 5's CSV-manifest convention (`src/data/promotion.py`).
`save_episode`/`load_episode` do strict round-trip construction (a
malformed row raises immediately); the *dataset validator* deliberately
reads the raw CSV itself instead, so it can accumulate a full report
instead of stopping at the first bad row -- the same "never silently
repair, but do accumulate a report" split Day 5 used. The instruction is
stored once in `metadata.yaml` but also redundantly per-row in `steps.csv`
(matching how LeRobot itself stores `task` per-frame, not per-episode) so
`validate_episode_directory` can genuinely detect an instruction that
drifts mid-episode, not just assume it can't happen.

### Validation (`src/vla/validation.py`, `scripts/validate_vla_dataset.py`)

```bash
python scripts/validate_vla_dataset.py --path tests/vla/fixtures/simple_rover_episode
python scripts/validate_vla_dataset.py --path <dataset_dir> --dataset   # many episodes at once
```

Checks: instruction present and consistent across every row of one episode
(`INCONSISTENT_INSTRUCTION`), at least one step, `front_left` (primary
camera) media exists on disk (`MISSING_PRIMARY_CAMERA` -- `front_right` is
optional unless `--require-front-right`), state/action finite, state
dimension exactly 5 and action dimension exactly 2 (enforced by the schema
itself, not just the validator), no NaN velocity commands, action inside
the bounds configured in `configs/vla.yaml`'s `safety.action_bounds` block
(robot-specific safety limits belong in config, not hard-coded -- current
values are placeholders pending the real robot/safety team's numbers),
timestamp monotonicity (duplicate and backward timestamps are both
errors), and episode-ID uniqueness across a whole dataset directory.
`compute_temporal_stats` reports mean/median Hz, P95 dt, and the largest
gap -- informational, since constant sampling frequency isn't required.

### LeRobot adapter (`src/vla/lerobot_adapter.py`) -- V1, single camera

Maps a `RoverEpisode` to LeRobot-shaped frame dicts
(`observation.images.front`, `observation.state`, `action`, `task`) and
back, using only `front_left` by default. Deliberately works with plain
dicts, not a real `lerobot.LeRobotDataset` -- this keeps the round-trip
test (`tests/vla/test_lerobot_adapter.py`) a fast unit test that never
needs the (heavy, optional) `lerobot` package, while still proving the
shape/field mapping is lossless: task, image path, state vector, action
vector, episode boundaries, and `front_right`'s path/timestamp all survive
a `RoverEpisode -> LeRobot frames -> RoverEpisode` round trip even though
V1 doesn't use `front_right` as a model input.

**Two-camera support is a configuration switch, not a second schema**:
`episode_to_lerobot_frames(episode, cameras=("front_left", "front_right"))`
additionally emits an `observation.images.wrist` key when
`front_right` is present -- SmolVLA already supports multi-camera inputs,
so Experiment A (`front_left` only) vs. Experiment B
(`front_left` + `front_right`) is a call-site choice, not a dataset
rewrite. `configs/vla.yaml`'s `inputs.cameras` list documents which
experiment is currently active (`[front_left]` today).

### Converter interface (`src/vla/episode.py`)

`RoverEpisodeConverter` (abstract, one `convert(source) -> RoverEpisode`
method) is the interface every future data source implements --
`HabitatConverter`, `TeleopConverter`, `ClassicalNavigationConverter`. None
of the three are implemented yet; only the interface and the
fixture-generation script (`scripts/_gen_vla_fixture.py`, a one-off used to
build `tests/vla/fixtures/simple_rover_episode/`) exist so far.

### Synthetic fixture (`tests/vla/fixtures/simple_rover_episode/`)

Instruction "find the red bottle", four frames at 10Hz:

| t (s) | target position | action `[v, omega]` |
|---|---|---|
| 0.00 | left | `[0.0, +0.4]` |
| 0.10 | less left | `[0.0, +0.25]` |
| 0.20 | centered | `[+0.3, 0.0]` |
| 0.30 | centered, close | `[0.0, 0.0]` |

Real tiny PNGs are rendered for **both** `front_left` and `front_right`
(with independently offset timestamps, `front_right` 4ms after
`front_left`, deliberately never equal) so the primary-camera-exists check
has something real to check against and the "independent observations, not
a synchronized pair" rule has a concrete example. No depth anywhere in the
fixture, since the schema has no depth field to populate. **This is
software-verification data only, not an experimental result** -- it was
never run through training and never will be reported as if it were.

### What Day 6.5 explicitly did not do

No Habitat/teleop/classical-navigation converter implementations, no real
episode collection, no training on the synthetic fixture, no navigation
logic, no LiDAR/IMU integration (navigation/hardware team's scope), no
two-camera VLA training (the config switch exists; nobody has run it), no
physical Jetson Orin / IMX219 driver bring-up. All deliberately deferred
per the spec's postponed-items table.

## This week: a trainable rover dataset pipeline and first training run

Four tasks, in order: a real LeRobot dataset writer (Task 1), freezing the
V1 model-facing state and the first real converter (Task 2), the first
rover-relevant demonstration dataset (Task 3), and the first actual
training + offline evaluation run (Task 4). Everything in this section is
**simulated demonstration data**, not physical rover data -- see "Four
kinds of provenance" below for how to keep that straight going forward.

### Task 1: `src/vla/lerobot_writer.py` -- RoverEpisode -> real LeRobotDataset

`src/vla/lerobot_adapter.py` only ever produced LeRobot-*shaped* dicts in
memory, for fast dependency-free unit testing. `lerobot_writer.py` is the
actual writing layer: it validates every input episode
(`validate_episode_directory`, rejecting -- never repairing -- anything
with an ERROR-severity issue), then uses LeRobot's own recording API
(`LeRobotDataset.create` / `add_frame` / `save_episode`) to produce a real,
LeRobot-reloadable dataset on disk.

```bash
python scripts/build_vla_dataset.py --episodes-dir <rover_episodes_dir> \
    --repo-id rover/approach_v1 --output <lerobot_dataset_dir>
```

**Real LeRobot API constraint discovered and documented, worth
remembering**: `LeRobotDataset.add_frame()` does not accept an explicit
`"timestamp"` key in the frame dict -- `validate_frame()` rejects it as an
unrecognized "extra feature," even though `add_frame()`'s own code pops
`"timestamp"` from the frame *after* calling `validate_frame()`. In
practice this means a RoverEpisode's own recorded per-step timestamps are
**not** literally preserved in the written LeRobot dataset; LeRobot always
recomputes `frame_index / fps`. This isn't a workaround around a bug in our
code -- it's how `LeRobotDataset` expects a constant-rate recording to
work, which is why `WriterConfig.fps` must match the actual intended
sample rate (our toy simulator runs at a fixed 10Hz, so this is exact for
Task 3's dataset; a future variable-rate source would need resampling
before writing, not after).

A second real bug (in *our* code, caught by the "optional right camera"
test): the first version of the per-episode write loop would call
`add_frame()` for every step, skipping only the specific steps missing a
`front_right` observation when `front_right` was requested -- silently
producing a truncated episode with gaps, instead of rejecting the whole
episode. Fixed to validate camera availability across the whole episode
*before* writing any frame of it, so an episode is either written whole or
rejected whole, never partially.

`cameras`, `state_fields`, and `action_fields` are all configurable via
`WriterConfig` (defaults come from `configs/vla.yaml`); the *canonical*
RoverEpisode always keeps the full state regardless of what a given writer
config exposes. Dataset-level metadata (`rover_dataset_metadata.yaml`:
schema version, source episode count, camera configuration, state/action
fields, fps, git commit) and per-episode provenance
(`rover_provenance.json`: episode_id, source, source_run, object_category,
success, source directory) are written as sidecars next to LeRobot's own
files -- LeRobot's schema has no generic provenance field, so this avoids
inventing one inside it.

**DoD verified for real** (`tests/vla/test_lerobot_writer.py`, including a
`vla_integration`-marked end-to-end test): a tiny dataset built from
`tests/vla/fixtures/simple_rover_episode/` is written, reloaded via
`LeRobotDataset(repo_id, root=...)`, and passed through a real SmolVLA
forward pass with a finite loss -- no schema/shape errors. 18 unit tests +
1 integration test, deterministic-repeated-conversion included (same input
-> byte-identical dataset metadata and frame content, run order
independent since episode directories are always processed in sorted
order).

### Task 2: freezing V1's model-facing state, and the first real converter

> **Removed.** `SimulationConverter` was deleted with the simulator. The model-facing state decision below still stands.

`configs/vla.yaml`'s `inputs.state` is now `[linear_velocity_mps,
angular_velocity_radps]` -- **not** the full canonical `RoverState`. This
is a model-facing-only change: `src/vla/schemas.py`'s `RoverState` is
untouched, and every RoverEpisode still records the full
`[x_m, y_m, yaw_rad, linear_velocity_mps, angular_velocity_radps]`. The
reasoning: excluding `x_m`/`y_m`/`yaw_rad` from what the policy actually
sees means the first learned policy can't depend on localization/absolute
map coordinates, and can't degenerate into memorizing "the target is
always near position X" instead of reacting to the image and its own
current velocity.

`src/vla/converters/simulation.py`'s `SimulationConverter` is the first
real `RoverEpisodeConverter` implementation (the other two,
`HabitatConverter`/`TeleopConverter`, remain interface-only). It takes a
`SimulationEpisodeSource` (raw per-step: timestamp, task, front camera
image, optional right image, full honest rover state, expert action, and
a free-form `privileged` dict) and enforces the privileged/observable
boundary at the type level: only `state` and the two images ever reach the
canonical `RoverObservation`; `privileged` (e.g. the target's exact
position, which a real rover would never know without solving the task
itself) never does. It's preserved separately, if useful, via
`save_privileged_metadata()` writing a `privileged_metadata.json` sidecar
next to the episode -- not a new schema field, since a free-form blob has
no place in a typed, versioned schema.

The converter also validates temporal consistency (raises on
non-monotonic/duplicate timestamps), required-field presence (raises with
the exact missing field name), and per-episode task consistency (raises if
any step's task string differs from the rest) -- fail-fast, matching the
"never silently repair" rule, since converting bad source data into a
plausible-looking RoverEpisode would be exactly that.


14 unit tests were written for it (`tests/vla/test_simulation_converter.py`, removed with the simulator), including an
end-to-end check that only the configured 2-field state subset actually
reaches a built LeRobot dataset even though the canonical episode carries
all 5 fields.

### Task 3: the first rover-relevant demonstration dataset

> **Removed.** The toy simulator, `SimulationConverter`, and the demonstration generator were deleted once the physical rover became the data source. The synthetic `approach_v1` episodes already on disk (gitignored) and the schema 1.0 velocity pipeline that uses them remain. This section describes what was built and is no longer runnable.

Task scope, exactly as specified: **target is visible at episode start ->
approach target -> stop near target**. No active search, no obstacle
avoidance, no navigation stack. `src/vla/sim/toy_rover_sim.py` is a
deliberately minimal, deterministic simulator built for this one purpose:
2D unicycle kinematics (`x, y, yaw` integrated from `[v, omega]` at a fixed
10Hz), a synthetic image renderer (a colored patch on a gray background,
positioned by bearing and sized by distance -- not photorealistic, just
enough for genuinely different-looking observations per episode), and a
proportional "expert" controller that uses *privileged* exact
bearing/distance to produce a turn-then-drive-then-stop `[v, omega]`
trajectory. This is demonstration generation for pipeline verification,
explicitly **not** the navigation team's production stack and **not**
physical rover data.

The generator and its commands were removed with the simulator. Current commands are listed in the top-level [README.md](../README.md) under **CLI reference**.

**Real generated dataset** (seed=42): 80 episodes, 3333 frames, 100%
reached the stop condition within the step budget (zero timeouts). Object
category distribution: bottle 22, box 23, ball 19, cup 16 (4 distinct
category/color combinations, 5 instruction phrasing templates per
category). Mean trajectory duration 4.07s (2.60s-5.70s), mean sample rate
10.00Hz exactly (by construction). Action distribution: linear velocity
mean 0.213 m/s (max 0.4, the configured cap), angular velocity mean ~0
(symmetric left/right sampling) with stdev 0.153 rad/s. Stop-action
frequency 2.4% of frames (80/3333 -- exactly one stop frame per episode,
matching the "stop once, don't idle" controller design).

`scripts/create_vla_splits.py` splits by whole episode (mandatory -- reuses
`src/data/splitting.py`'s deterministic group-hash assignment from Day 5,
proven leak-free there already) and defaults to grouping by *episode*
rather than by object/environment: with only 4 distinct
category/color combinations in this dataset, grouping by object instead
would leave a whole split empty (verified directly -- `--group-by object`
on this dataset produces `train=41, validation=39, test=0`). The script
detects and reports this rather than silently producing a degenerate
split; stricter object/environment-grouped splits become meaningful once
the catalog is larger. At seed=42, episode-level grouping gives
`train=55, validation=12, test=13` with zero leakage (verified by
`scripts/summarize_vla_dataset.py --splits ...` and by a dedicated pytest
check).

### Task 4: first training run and offline evaluation

```bash
python scripts/train_rover_vla.py \
    --dataset-root datasets/custom/vla/lerobot/approach_v1 \
    --splits datasets/custom/vla/splits/approach_v1.yaml \
    --output outputs/vla/training/approach_v1_run1 --steps 2000 --batch-size 8 --seed 42

python scripts/evaluate_rover_vla.py \
    --checkpoint outputs/vla/training/approach_v1_run1/checkpoint \
    --dataset-root datasets/custom/vla/lerobot/approach_v1 \
    --splits datasets/custom/vla/splits/approach_v1.yaml --eval-split test
```

`src/vla/training.py` initializes from `lerobot/smolvla_base` and trains on
`rover/approach_v1` (our own dataset, built by Task 1's writer from Task
3's generated episodes) -- never on `lerobot/svla_so100_pickplace`, which
stays pipeline-validation-only. Model inputs: `front_left` RGB, state
`[linear_velocity_mps, angular_velocity_radps]`, language task. Model
output: `[commanded_linear_velocity_mps, commanded_angular_velocity_radps]`.
Action chunking uses the same `resolve_delta_timestamps(policy.config,
ds_meta)` call Day 6.0 and Task 1 already established -- not
reimplemented. Seed is set across `random`/`numpy`/`torch`/`torch.cuda`
before any data loading, and the DataLoader's own shuffling uses a
seeded `torch.Generator`, for reproducibility. Saves: `training_config.yaml`
(all hyperparameters + resolved train-episode indices),
`environment.json` (Python/torch/CUDA/LeRobot/transformers versions, GPU,
git commit, `smolvla_base` checkpoint id), `training_log.csv` (per-step
loss/latency), `checkpoint/`, and `summary.json`.

**Real training run** (RTX 3090 Ti, seed=42, 2000 steps, batch size 8,
lr=1e-5, train split: 55 episodes / 2,258 frames):

- Loss: 0.0626 -> 0.0023 (median of last 10%: 0.0021).
  **Informational only** -- this is not a claim of a useful or converged
  policy; see the offline evaluation numbers below for an actual measure
  of policy quality against held-out data. (For reference, this loss scale
  is nowhere near comparable to Day 6.0's reference-dataset run, which
  started around 700-800 on a completely different, 6-DoF action space --
  the two are not meaningfully comparable numbers.)
- Median step latency: 270.8ms. Peak GPU memory: 2,880.5MB. Duration:
  697.7s (~11.6 minutes).
- Checkpoint: `outputs/vla/training/approach_v1_run1/checkpoint/`.

`src/vla/evaluation.py`'s `evaluate_offline()` reloads the checkpoint in a
genuinely fresh call to `reload_policy_for_inference` (the same
fresh-process guarantee Day 6.0 established, exercised here against our
own checkpoint rather than the reference one) and compares
`policy.predict_action_chunk()`'s first predicted action against the
recorded expert action for every held-out frame. `predict_action_chunk` is
used instead of `select_action` deliberately: it's stateless per call (no
internal action queue), so held-out frames can be evaluated as ordinary
shuffled batches instead of needing strict per-episode sequential replay.

**Real offline evaluation** (test split: 13 episodes / 524 frames):

| Metric | Value |
|---|---|
| MAE linear_velocity_mps | 0.0606 |
| MAE angular_velocity_radps | 0.0417 |
| Turn-direction agreement | 0.708 |
| Motion-category (forward/reverse/stop) agreement | 0.851 |
| Stop accuracy (on expert-stop frames) | **0.000** |
| Mean action magnitude error | 0.0569 |
| Mean action smoothness (consecutive-frame delta) | 0.0708 |
| Median inference latency | 41.3ms |
| Finite-action rate | 1.000 |

Failure-category counts (524 frames total, from `failure_analysis.csv`):
`WRONG_TURN_DIRECTION` 152 (29.0%), `OVERSHOOT` 18 (3.4%), `FAIL_TO_STOP`
13 (2.5% -- exactly the count of expert-stop frames, consistent with
0.000 stop accuracy), everything else (`OSCILLATION`/`COLLISION`/
`TARGET_LOST`/`STUCK`/`LANGUAGE_CONFUSION`/`OTHER`) zero.

**Honest read of this first result**: motion-category agreement (85.1%)
is reasonable -- the policy has learned *whether* to move forward/reverse/
stop -- but turn-direction agreement (70.8%) and especially stop accuracy
(0.000) show it has not learned *precise* control yet. Stop accuracy
requires simultaneously hitting `|v| <= 0.05` and `|omega| <= 0.05`, a
strict joint threshold, and stop frames are only ~2.5% of all frames (13 of
524, matching the training set's own 2.4% stop-frame frequency) -- a class
imbalance a 2000-step run on 55 episodes has not overcome. This is a real,
first, honest result, not a converged or deployable policy -- exactly what
was scoped ("do not claim convergence or useful control based only on
training loss"). No rollout (closed-loop, policy-driving-the-simulator)
evaluation was run this week -- `rollout_evaluate`-style metrics
(target-approach success rate, collision rate, path length, oscillation
count) require the *policy's own* actions to drive `toy_rover_sim`'s
kinematics forward, which is a meaningfully different (and not yet built)
code path from offline action comparison. Flagged as a natural next step,
not silently skipped.

### Four kinds of provenance -- keep these straight

| Kind | Example | What it's evidence of |
|---|---|---|
| Synthetic fixture | `tests/vla/fixtures/simple_rover_episode/` (schema 1.0), `tests/vla/fixtures/wheel_velocity_fixtures/` (schema 2.0) | Schema/validator/adapter/LeRobot-writer software correctness only -- the schema 2.0 fixtures are now proven through a real SmolVLA forward, backward, and one optimizer step (`pytest -m vla_integration`); this is still not evidence of useful rover behavior |
| Simulated demonstration | `rover_vla_sim_approach_v1` (this week; simulator since removed) | The training/evaluation *pipeline* worked end-to-end on rover-shaped data, historically |
| Reference SmolVLA arm data | `lerobot/svla_so100_pickplace` (Day 6.0) | The external LeRobot+SmolVLA *framework* works in this environment |
| Physical teleop data | schema 2.0, `source: teleop`, not yet collected | The only thing that can ever be cited as real rover performance -- see `docs/teleop_collection.md`'s Stage A/B/C plan |

None of the first three should be read as evidence the rover VLA "works" in
any real-world sense -- only physical teleop data can be, once it exists.

### What this week explicitly did not do

No Habitat/teleop/classical-navigation converters (still interface-only),
no rollout/closed-loop evaluation, no hyperparameter tuning, no multi-task
or active-search scope, no physical rover data, no claim of a converged or
deployable policy, no LiDAR/IMU/ROS/motor-driver code anywhere under
`src/vla/` (checked by `tests/vla/test_hardware_config.py`'s static import
guard, unaffected by anything added this week).

## Teleoperation collection (physical rover)

Collection tooling for real rover demonstrations includes read-only ROS2
camera/ODrive/Twist hooks (`src/vla/teleop/ros2_sources.py`). Entry point:
`python scripts/collect_rover_dataset.py --config configs/teleop_collection.yaml`
(or `configs/teleop_collection.ros2_rover.yaml` for the real rover's ROS2
topics). Full pilot plan, the confirmed vs. not-yet-confirmed ROS2 topic
list, and open hardware questions: `docs/teleop_collection.md`.

## Schema 3.0: the physical rover's actual data contract

First hardware integration showed what the rover genuinely exposes over
ROS2 -- not what schema 2.0 had assumed. The rover publishes raw per-wheel
ODrive telemetry (encoder counts, position/velocity in turns) and a
body-space Twist command (`/cmd_vel_joy`), the same interface the
motor-driver node already consumes directly. It does not expose
localization (x_m/y_m/yaw_rad), wheel velocity in m/s (no gear
ratio/wheel diameter/wheel track is confirmed), or a verified
controller-accepted command stream. Rather than fabricate those missing
fields to keep pretending physical data is schema 2.0, schema 3.0
(`src/vla/schemas.py`) was added to describe what is actually available:

- **Canonical state**: `PhysicalRoverState` -- `left/right_encoder_count`,
  `left/right_position_turns`, `left/right_velocity_turns_s`, recorded
  verbatim, nothing derived.
- **Action**: `LegacyVelocityAction`, reused verbatim (not duplicated) --
  the exact same `[linear_velocity_mps, angular_velocity_radps]` type and
  sign convention as schema 1.0, because schema 3.0's command is the
  identical body-space Twist quantity. The design intent: SmolVLA learns
  to output the same command the rover already consumes directly, with no
  wheel-m/s conversion or geometry anywhere in this pipeline.
- **Model-facing state (V1 default)**: just `left/right_velocity_turns_s`
  -- raw turns/second, never converted to m/s.
- **Promotion** (`src/vla/converters/teleop.py`): `TeleopConverter` now
  defaults to schema 3.0 (`twist_passthrough_action_mapping`, a direct
  pass-through of the raw `/cmd_vel_joy` fields); schema 2.0's
  `wheel_velocity_action_mapping` is kept only for historical
  fixtures/tests (`schema_version="2.0"`), since no real ROS2 session has
  ever produced canonical per-wheel m/s.
- **Validation, LeRobot writer/adapter, training, offline evaluation**:
  all made schema-aware (`STATE_FIELDS_BY_SCHEMA`/`STATE_CLASS_BY_SCHEMA`
  alongside the existing `ACTION_FIELDS_BY_SCHEMA`/`ACTION_CLASS_BY_SCHEMA`
  maps) rather than assuming one global state shape. Training and offline
  evaluation needed zero schema-3.0-specific code: schema 3.0's action
  field names are identical to schema 1.0's, so the existing body-space
  metrics (turn-direction agreement, stop accuracy, etc.) and training
  path already apply unchanged -- wheel-direction metrics are never used
  for schema 3.0.
- **Stale preflight/pre-episode sample protection**: `CameraSource`/
  `RobotStateSource`/`TeleopCommandSource`/`MotorCommandSink` gained a
  `reset_for_new_episode()` hook (default no-op; the three ROS2 adapters
  override it), called by `CollectionSession.start_recording()` before
  the first read of a new episode. Without it, a ROS2 topic sample that
  arrived before `S` was pressed could sit in the bridge's cache and
  become the new episode's first recorded frame.
- **Configuration**: `configs/vla.physical_rover.yaml` carries schema
  3.0's input/output contract; `configs/vla.yaml` (schema 1.0's
  simulation/fixture config) is unchanged.

Schema 1.0 and 2.0 are kept exactly as they were -- historical/legacy
contracts, never redefined, never deleted, and never mixed with schema 3.0
episodes in one training dataset. See `src/vla/schemas.py`'s module
docstring for the full account, including why `RoverAction`'s wheel-m/s
design (schema 2.0) was itself superseded by the same kind of finding that
superseded the original torque design before it.

**What schema 3.0 does not change**: no localization is fabricated, no
wheel-diameter/gear-ratio/wheel-track conversion is introduced anywhere,
and the ROS2 collection interface is unchanged except for the stale-sample
fix above. No physical SmolVLA training run has happened yet -- schema 3.0
is the corrected data contract, not a claim that training has started.

## SmolVLA hardware benchmark

`scripts/benchmark_smolvla_windows.py` (helpers in `src/vla/benchmark.py`) measures SmolVLA
inference hardware cost on real hardware -- CPU, system and process RAM, GPU utilization,
VRAM, PyTorch's own CUDA memory counters, GPU power and temperature, latency distribution, and
action-chunk generation frequency. It is benchmarking tooling only: it does not retrain
SmolVLA, change its architecture or action-chunk length, or touch any rover schema or
interface.

### Why two separate modes

`policy.select_action()` is the high-level interface a real control loop would call -- it
serves a cached/queued action most of the time and only periodically regenerates a full
action chunk. Averaging its latency produces a misleading number (mostly near-zero cached
calls diluting the rare expensive ones), so the benchmark measures it separately from
`policy.predict_action_chunk()`, which forces a real model computation on every call and is
the number that actually matters for judging inference hardware (including, eventually,
Jetson). High-latency `select_action()` calls are reported as `probable_chunk_generation_events`
-- never asserted as confirmed chunk generations, since SmolVLA's internals are not directly
instrumented here.

### Running it (Windows PowerShell; also runs on Linux/macOS)

```powershell
# Short test
python scripts/benchmark_smolvla_windows.py `
    --checkpoint <checkpoint> `
    --mode both `
    --iterations 100 `
    --warmup 10 `
    --output outputs/vla/benchmarks/smolvla_short

# Full test
python scripts/benchmark_smolvla_windows.py `
    --checkpoint <checkpoint> `
    --mode both `
    --iterations 500 `
    --warmup 25 `
    --monitor-interval-ms 500 `
    --output outputs/vla/benchmarks/smolvla_3090ti
```

`<checkpoint>` is a local directory from `scripts/vla_smoke_test.py --run` or
`scripts/train_rover_vla.py` -- the same command works unchanged before and after rover
fine-tuning; use `--label` (e.g. `smolvla_base_3090ti`, `rover_finetuned_orin`) to tell runs
apart in `summary.json`. Hardware is sampled on an independent background thread
(`--monitor-interval-ms`, default 500ms) -- nvidia-smi is never called synchronously inside
the timed inference loop. Each run writes `summary.json`, `select_action_latency.csv`,
`predict_action_chunk_latency.csv`, `gpu_samples.csv`, `system_samples.csv`, and
`benchmark_config.yaml`.

### Real RTX 3090 Ti result (500 iterations, 25 warmup, `lerobot/smolvla_base`)

| | select_action() | predict_action_chunk() |
|---|---:|---:|
| Median | 2.46 ms | 398.28 ms |
| P95 | 2.75 ms | 439.45 ms |
| P99 | 393.93 ms | 475.27 ms |
| Max | 406.91 ms | 540.51 ms |

11 of 500 `select_action()` calls (2.2%) were probable chunk-generation events (threshold
derived from the distribution itself: median + 10x median-absolute-deviation = 3.21 ms here,
never a fixed 100ms constant) -- consistent with `predict_action_chunk()`'s own ~400ms median,
and with roughly one chunk generation every ~45 calls. **The real per-inference cost is
`predict_action_chunk()`'s ~400ms, not `select_action()`'s ~2.5ms median** -- do not call the
latter "model inference latency."

Memory: process RAM 1801 MB after load, 3248 MB peak. VRAM 3559 MB after load, 3925 MB peak.
PyTorch's own peak CUDA allocation: 1220 MB -- deliberately reported separately from
nvidia-smi's VRAM figure above; they measure different things (PyTorch's allocator cache vs.
the driver's view of total GPU memory in use). Compute: GPU utilization mean/peak 29.6/64.0%
during `select_action()`, 33.2/64.0% during `predict_action_chunk()`; process CPU mean 98.6%
(dataset/preprocessor work is not free even when the GPU is idle); GPU power mean/peak
157.8/173.5 W; GPU temperature mean/peak 54.1/58.0 C.

This is an RTX 3090 Ti result. It is not a Jetson performance claim -- the whole point of
separating the two call modes is to have a defensible `predict_action_chunk()` number to later
compare against a Jetson run of the same script, not to extrapolate from this one.

### Limitations

No Jetson run exists yet. `select_action()`'s queueing/caching behavior is observed only
through timing, not direct instrumentation, so `probable_chunk_generation_events` is a
statistical label, not a confirmed internal event. The fixed single dataset sample (`lerobot/
svla_so100_pickplace`, `--sample-index 0`) measures model execution cost, not realistic
image-loading or data-loader variability. CPU/GPU sampling is independent of the inference
loop (by design, to avoid distorting scheduling), so a hardware sample and a specific
inference call are correlated by timestamp/phase, not frame-exact.

Tests: `tests/vla/test_benchmark.py` (statistics, spike classification, nvidia-smi parsing,
hardware monitor, summary assembly -- no GPU needed) and
`tests/vla/test_benchmark_integration.py` (`pytest -m vla_integration`, a real short run
against whatever local checkpoint already exists).

## SmolVLA Jetson benchmark

`scripts/benchmark_smolvla_jetson.py` is the Jetson Orin Nano counterpart to
`scripts/benchmark_smolvla_windows.py`, sharing as much logic as practical
through `src/vla/benchmark.py` (latency/spike statistics, CSV writing, CUDA
memory reporting, count validation, output-directory creation, and the
`prepare_batch`/`run_timed_calls` inference-timing helpers are the exact
same code on both platforms). What differs is only what genuinely differs
between the platforms: Jetson has no `nvidia-smi` and no discrete GPU, so
hardware sampling uses `tegrastats` instead.

This is inference/deployment characterization only. It does not train or
fine-tune SmolVLA, and it is read-only with respect to Jetson hardware
configuration: it never changes `nvpmodel` mode, `jetson_clocks`, fan
settings, thermal configuration, the CPU governor, GPU clocks, or swap, and
never touches ROS, motors, or cameras. The first run on new hardware should
be model-only -- no camera, Grounding DINO, ROS2, or motor workload running
at the same time; add those as separate, later, intentional benchmarks.

### Why tegrastats, not nvidia-smi

Jetson has neither `nvidia-smi` nor a discrete GPU/VRAM -- CPU and GPU share
one physical memory pool, and `tegrastats` is JetPack's own tool for
GPU/CPU/power/temperature. The benchmark launches **one** long-running
`tegrastats --interval <ms>` process (never one per inference call) and
reads its stdout on a background thread, tagging every parsed line with
whichever phase (`baseline`, `model_loading`, `model_loaded`,
`select_action[_warmup]`, `predict_action_chunk[_warmup]`) was active when
it arrived. If `tegrastats` cannot be found at `/usr/bin/tegrastats`,
`/usr/local/bin/tegrastats`, or on `PATH`, the benchmark fails immediately
with a clear configuration error -- it never fabricates GPU/power/
temperature numbers. Parsing is tolerant: every field (RAM, swap, per-core
CPU, `GR3D_FREQ`, `EMC_FREQ`, `cpu`/`gpu`/`soc*`/`tj` temperatures,
`VDD_IN`/other power rails) is searched for independently via regex, so a
JetPack version that renames or omits one field never breaks the rest of
the line, and a field tegrastats did not report comes back `None`, never a
fabricated `0`.

### Unified memory

Jetson has **one shared physical memory pool** for CPU and GPU. This
benchmark never reports a fake "VRAM used" number. Instead, `summary.json`'s
`memory` section reports system RAM (baseline, after model load, peak),
process RSS (baseline, after load, peak), and PyTorch's own
`torch.cuda.memory_allocated`/`memory_reserved` counters side by side, with
an explicit `note` field stating: **Jetson RAM and CUDA allocations share
the physical memory pool -- the `cuda_*` values are a diagnostic subset of
system RAM, not additional memory on top of it.**

### Running it (Linux/JetPack)

```bash
# Short test
python scripts/benchmark_smolvla_jetson.py \
    --checkpoint <checkpoint> \
    --mode both \
    --iterations 50 \
    --warmup 5 \
    --monitor-interval-ms 500 \
    --label smolvla_base_orin_short \
    --output outputs/vla/benchmarks/smolvla_base_orin_short

# Full test
python scripts/benchmark_smolvla_jetson.py \
    --checkpoint <checkpoint> \
    --mode both \
    --iterations 500 \
    --warmup 25 \
    --monitor-interval-ms 500 \
    --baseline-seconds 10 \
    --loaded-idle-seconds 10 \
    --label smolvla_base_orin \
    --output outputs/vla/benchmarks/smolvla_base_orin
```

`<checkpoint>` is the same local checkpoint directory the Windows benchmark
uses (from `scripts/vla_smoke_test.py --run` or `scripts/train_rover_vla.py`)
-- the exact same command works unchanged for the current 6-action reference
checkpoint and, later, a rover fine-tuned 2-action checkpoint, since the
dataset/batch preparation is schema-agnostic (`--dataset-root` for a local
LeRobot dataset). `nvpmodel -q` and `jetson_clocks --show` are read
(never written) and recorded in `summary.json.platform` so the report
states the actual tested power configuration, not an assumed one.

Output: `summary.json`, `select_action_latency.csv`,
`predict_action_chunk_latency.csv`, `jetson_samples.csv`, `system_samples.csv`,
`benchmark_config.yaml` -- deliberately parallel to the Windows benchmark's
output, with `jetson_samples.csv` in place of `gpu_samples.csv`.

### Cross-platform comparison

```bash
python scripts/compare_benchmark_summaries.py \
    --summary rtx_3090ti=outputs/vla/benchmarks/smolvla_3090ti/summary.json \
    --summary orin_nano=outputs/vla/benchmarks/smolvla_orin_nano/summary.json
```

Compares only the metrics that genuinely mean the same thing on both
platforms (latency percentiles, finite-output rate, process/total CPU, GPU
utilization, power in watts -- Jetson's native milliwatts are converted for
this comparison only, never in the raw per-platform output -- and peak
process RAM). RTX VRAM and Jetson's unified RAM are never compared against
each other; that field is simply absent from the Jetson side.

### Limitations

No real Jetson run has been performed yet -- `tests/vla/test_benchmark_jetson_integration.py`
(`pytest -m jetson_hardware`) skips on every dev machine used so far (all
Windows/RTX), with a clear reason, exactly as intended. The script's full
orchestration (model load, both inference modes, phase accounting, summary
and terminal-report assembly, cleanup on exit) has been verified end to end
on real GPU hardware by pointing `--tegrastats-path` at a stand-in binary
that produces no real samples; every GPU/power/temperature field correctly
came back `None` rather than fabricated, confirming the "never invent"
behavior, but this is not a substitute for a real tegrastats run.
JetPack-version-specific tegrastats field names (e.g. whether a dedicated
`gpu@` temperature exists, vs. only `soc*`/`tj`) are handled tolerantly but
have only been exercised against hand-built example lines, not a real
JetPack's actual output.

Tests: `tests/vla/test_benchmark.py` covers the tegrastats parser (including
malformed/empty lines and missing optional fields), `TegrastatsMonitor`
(fake process launcher, no real subprocess), `nvpmodel`/`jetson_clocks`/
JetPack-version reading (fake runners), the Jetson phase summaries, the
Jetson terminal report, and the cross-platform comparison helpers -- none
need a GPU or a Jetson.

## Live closed-loop deployment (`scripts/run_rover_vla.py`)

The production-oriented live runner: loads a trained checkpoint, reads the
live front_left camera + ODrive state over ROS2, runs one inference step at
a time (observe -> infer -> execute first action of the predicted chunk ->
observe again -- never the whole chunk open-loop), passes the result
through the existing safety wrapper (`src/vla/deployment.py`), and
publishes ONLY to `/cmd_vel_vla`. It never publishes to `/cmd_vel` or
`/cmd_vel_joy`, never edits twist_mux, and never enables autonomous motion
by itself.

**Reuses rather than reimplements**: `vla.policy.reload_policy_for_inference`
(checkpoint loading), `vla.teleop.config.load_teleop_config` (ODrive/camera
ROS2 topics -- never hardcoded, read from `configs/teleop_collection.ros2_rover.yaml`
by default), `vla.teleop.ros2_sources.{Ros2CameraSource, Ros2OdriveTelemetrySource,
VlaSafetyNode, JoyMapping, joy_to_fields}`, `vla.deployment.SafetyWrapperConfig`,
`vla.evaluation.generate_fixed_noise`, and `vla.recipe.load_training_recipe`.
No second ROS2 subscription implementation was added.

**Real discrepancy caught against an actual trained checkpoint**: the
written dataset (`src/vla/lerobot_writer.py`'s `IMAGE_KEY`) stores the
single front camera under the LeRobot feature key
`"observation.images.front"`, not `"observation.images.front_left"`. This
was confirmed two ways before the runner was written to use the real key:
reading a real checkpoint's saved `config.json` (`input_features`), and a
one-off smoke test that built a minimal live-style batch
(`{"observation.images.front": ..., "observation.state": ..., "task": [...]}`)
and ran it through a real checkpoint's preprocessor + `predict_action_chunk`
+ postprocessor end to end, which produced a finite `[1, 2]` action.
`validate_checkpoint_contract()` makes this check permanent: it rejects any
checkpoint whose own declared `input_features` don't exactly match
`{IMAGE_KEY, STATE_KEY}` (e.g. a checkpoint trained with `front_right` or a
different schema), rather than silently feeding it inputs it never saw in
training.

**Safety architecture**: a finite/range check -> deadman gate -> stale-data
watchdog -> velocity clamp, exactly `src/vla/deployment.py`'s existing
`compute_safe_twist()` (unchanged) -- every failure path returns a zero
Twist, there is no "don't publish" state. `--require-deadman` gates model
commands behind a real, operator-configured `Joy.buttons` index
(`--deadman-button-index`, via the existing `JoyMapping`/`joy_to_fields` --
never a hardcoded Xbox/PS button) read over the SAME shared
`Ros2TeleopBridge` used for camera/state, not a second bridge. Without
`--require-deadman`, the deadman gate is explicitly disabled
(`safety.set_deadman(True)` once at startup) rather than left at
`VlaSafetyNode`'s own default-disabled state, which would otherwise zero
every command forever.

**Dry-run** (`--dry-run`, the first mode to actually run on the Jetson):
runs the full pipeline for real -- camera/state subscriptions, inference,
the safety decision -- but the published command is always the
unconditional `publish_emergency_stop()` zero, never the model's output,
regardless of deadman/watchdog state. The console/CSV log still records
the model's raw (un-published) prediction for inspection.

**Shutdown**: `run_loop`'s `finally` block unconditionally calls
`safety.publish_emergency_stop()` on every exit path -- normal completion,
`--max-steps` reached, Ctrl-C, or any exception -- before the exception (if
any) propagates and the script exits.

**Required sequence before any supervised floor test** (this script alone
starting does NOT make the rover move):

1. source the ROS2 environment
2. start the camera/ODrive driver stack
3. run `scripts/validate_physical_sign_convention.py` (prepared, see that
   script's own docs -- confirms the hardware sign convention against the
   frozen software convention before trusting any model output's sign)
4. run `scripts/run_rover_vla.py ... --dry-run` and inspect predictions
   (console output and/or `--log-csv`) -- confirm raw predictions look
   sane and the published Twist is always zero
5. configure `/cmd_vel_vla` as a LOW-priority twist_mux input (not done by
   this script or any other code here -- a human edits the twist_mux
   config)
6. confirm `/cmd_vel_joy` (joystick) remains at a HIGHER twist_mux priority
   than `/cmd_vel_vla`
7. perform a wheels-up/deadman bench test (`--require-deadman`, rover on a
   stand) before the rover can touch the floor
8. perform a low-speed, supervised floor test only after all of the above

**Tests**: `tests/vla/test_run_rover_vla.py`, 31 tests, no ROS2/GPU
required -- CLI validation (required `--max-linear-velocity`/
`--max-angular-velocity`, the deadman-button-index config-error path),
checkpoint horizon/contract mismatch rejection, state-field-name-not-
position batch ordering, first-action-only chunk selection, postprocessor
application, fixed-noise reproducibility across calls, dry-run always
publishing zero regardless of the model's output, stale-camera/stale-state/
deadman-released/invalid-output all forcing zero (composed from the REAL
`vla.deployment.compute_safe_twist` logic, not a reimplementation of it, via
a small `FakeSafetyNode` test double), and the Ctrl-C/exception shutdown
path always publishing an emergency stop before the exception propagates.
Camera/state sources in tests are the project's own ROS-free
`ReplayCameraSource`/`ReplayStateSource`.

**Not yet done**: no real ROS2/physical-rover run of this script (same
hardware-access limitation noted throughout Day 4 onward -- this dev
environment has no ROS2 installation or physical camera/ODrive). Checkpoint
loading, the checkpoint-contract validation, and the exact live batch shape
were verified for real against an actual trained checkpoint (see the
"real discrepancy" note above); the ROS2 sources, safety-node construction,
and the full `main()` wiring have only been verified by unit tests against
fakes, consistent with every other ROS2-dependent module in this project.

## Jetson precision benchmark (FP16 autocast)

Added FP16 as an optional deployment/benchmark inference mode on top of
the EXISTING trained rover checkpoint
(`outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000`)
-- no retraining, no new weights, no action/state schema change, no
TensorRT/ONNX. FP16 is applied purely via `torch.autocast(device_type="cuda",
dtype=torch.float16)` around one `select_action()`/`predict_action_chunk()`
call at a time (`src/vla/inference.py`'s `inference_context`); the policy's
own parameter dtype is never mutated (`policy.half()` is deliberately not
used), so FP32 and FP16 runs execute the identical checkpoint weights.

**FP32 baseline** (measured before this work, Orin Nano,
`predict_action_chunk`, 50 iterations): median ~1400.8 ms, p95 ~1511.9 ms,
output shape `[1, 10, 2]`, finite output rate 1.0. **FP16 has not yet been
measured on real Jetson hardware as of this change** -- do not assume it is
faster, and do not assume output-equivalence with FP32, until the commands
below are actually run on the Orin Nano. `inference_context` and the
comparison helpers are unit-tested (CPU-only, no CUDA required) in
`tests/vla/test_inference.py`; the real-hardware path is
`tests/vla/test_benchmark_jetson_integration.py::test_benchmark_runs_fp16_with_fp32_comparison_on_real_jetson_hardware`
(marked `jetson_hardware`, skips cleanly without a CUDA device).

**Usage**:
```bash
# FP32 baseline (unchanged default)
python scripts/benchmark_smolvla_jetson.py \
  --checkpoint outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000 \
  --mode predict_action_chunk --iterations 50 --warmup 5 \
  --precision fp32 --label cycle1_step20000_orin_fp32 \
  --output outputs/vla/benchmarks/cycle1_step20000_orin_fp32

# FP16 autocast
python scripts/benchmark_smolvla_jetson.py \
  --checkpoint outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000 \
  --mode predict_action_chunk --iterations 50 --warmup 5 \
  --precision fp16 --label cycle1_step20000_orin_fp16 \
  --output outputs/vla/benchmarks/cycle1_step20000_orin_fp16

# FP32-vs-FP16 output-equivalence comparison (same checkpoint, same sample, identical
# fixed noise per Part 5 -- seed defaults to 42, --noise-seed overrides)
python scripts/benchmark_smolvla_jetson.py \
  --checkpoint outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000 \
  --mode predict_action_chunk --iterations 50 --warmup 5 \
  --precision fp16 --compare-to-fp32 --compare-iterations 5 \
  --label cycle1_step20000_orin_fp16_compare \
  --output outputs/vla/benchmarks/cycle1_step20000_orin_fp16_compare

# FP16 dry-run on the live rover runner
python scripts/run_rover_vla.py \
  --checkpoint outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000 \
  --recipe configs/vla/physical_rover_continuous.yaml \
  --instruction "find the red shoe" --camera-topic /camera/left/image_raw \
  --max-linear-velocity <VALIDATED_LOW_LINEAR_LIMIT> --max-angular-velocity <VALIDATED_LOW_ANGULAR_LIMIT> \
  --command-timeout 0.5 --rate-hz 10 --device cuda \
  --precision fp16 --noise-mode fixed --noise-seed 42 --dry-run
```

**`--compare-to-fp32`** reports differences only (`mean_abs_action_diff`,
`max_abs_action_diff`, separate linear/angular diffs, finite-output
agreement, linear/angular sign agreement, and stop/move agreement using the
project's existing deadband convention from `vla.evaluation._is_stop`/
`_angular_class`) -- it does not invent a pass/fail threshold, since none
exists in this repo yet for FP16 output drift.

**Dataset/sample compatibility (Part 8)**: the benchmark's default dataset
(`lerobot/svla_so100_pickplace`, a 6-DOF arm) previously caused a
`observation.state` width mismatch (6 vs. the rover checkpoint's 2) that
only surfaced as a confusing tensor-size exception deep inside
normalization. `src/vla/benchmark.py`'s
`validate_checkpoint_sample_compatibility()` now checks the checkpoint's
own declared `input_features` against the sample's actual state width and
image keys BEFORE `prepare_batch()`/preprocessing runs, and fails with
`"Checkpoint expects observation.state width 2 / Benchmark sample provides
width 6 / Refusing incompatible benchmark input"` rather than falling back
to anything.

## Jetson torch.compile benchmark (optional, on top of FP16)

Added an OPTIONAL `torch.compile` inference path on top of the existing
FP16-eager stack above -- same checkpoint, same dataset/sample, same fixed
noise, same benchmark infrastructure. `torch.compile` does not retrain,
does not change the checkpoint, and does not change precision handling:
`--compile`/`--compile-mode` and `--precision fp16` are independent flags
that compose (compiling only ever changes HOW the existing FP16-autocast-
wrapped forward pass executes, never what it computes).

**Optimization progression**:

| Mode | Median latency | vs. FP32 eager |
|---|---:|---|
| FP32 eager | ~1400.8 ms | baseline |
| FP16 eager | ~1362.0 ms | ~2.8% faster |
| FP16 + torch.compile | **TBD** | not yet measured |

**Do not claim a speedup before it is measured, and do not claim
output-equivalence before it is measured** -- `torch.compile` has not yet
been run on real Jetson hardware as of this change. If it turns out slower,
unsupported on this JetPack/PyTorch combination, or causes excessive graph
breaks, that is still a valid, reportable benchmark result (see
`scripts/benchmark_smolvla_jetson.py`'s `--compile` handling: a compile
failure on the first real call exits with a clear error, code 3, rather
than silently falling back to eager and mislabeling the result "compiled").

**What is compiled, and why**: `SmolVLAPolicy.predict_action_chunk()`/
`.select_action()` never call `forward()`/`__call__()` -- they call
`VLAFlowMatching.sample_actions()`, which calls `VLAFlowMatching.denoise_step()`
once per ODE integration step (`num_steps=10` per this project's frozen
recipe) in a plain Python loop. Wrapping the whole policy via
`torch.compile(policy, ...)` would therefore compile code this inference
path never executes (torch.compile only instruments `forward()`), while
still being able to report `"compiled": true` -- exactly the kind of
silently-mislabeled result this change must not produce. Instead,
`src/vla/inference.py`'s `compile_policy_for_inference()` wraps
`policy.model.denoise_step` directly (`torch.compile(policy.model.denoise_step,
mode=...)`, mode default `"reduce-overhead"`) and assigns the result back
onto the model instance, so every internal `self.denoise_step(...)` call
inside the untouched `sample_actions()` picks it up automatically. Never
calls `policy.half()` or mutates any parameter's dtype.

**First-call compilation is excluded from steady-state inference metrics**:
`torch.compile(...)` itself only WRAPS the target (fast, no real compilation
yet); the real graph compilation happens lazily on the function's first
actual call. The benchmark script times that first `predict_action_chunk()`
call separately via `vla.benchmark.time_single_call()` (CUDA-synchronized
before/after, same discipline as `run_timed_calls`) and records it as
`first_compiled_call_ms`, runs the normal `--warmup` iterations (untimed),
resets CUDA peak stats, and only then runs the normal timed benchmark
iterations via the existing `run_timed_calls()` -- so `predict_action_chunk`
median/p95/p99 in `summary.json` never includes compilation cost.

**Usage**:
```bash
# FP16 + torch.compile (reduce-overhead, the conservative default)
python scripts/benchmark_smolvla_jetson.py \
  --checkpoint outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000 \
  --repo-id rover/approach_v1 \
  --dataset-root datasets/custom/vla/lerobot/full_episode_v1_success \
  --mode predict_action_chunk --iterations 50 --warmup 10 --monitor-interval-ms 500 \
  --precision fp16 --compile --compile-mode reduce-overhead \
  --compare-to-eager --compare-iterations 10 --noise-seed 42 \
  --label cycle1_step20000_orin_fp16_compile \
  --output outputs/vla/benchmarks/cycle1_step20000_orin_fp16_compile

# FP16 + torch.compile dry-run on the live rover runner
python scripts/run_rover_vla.py \
  --checkpoint outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000 \
  --recipe configs/vla/physical_rover_continuous.yaml \
  --instruction "find the red shoe" --camera-topic /camera/left/image_raw \
  --max-linear-velocity <VALIDATED_LOW_LINEAR_LIMIT> --max-angular-velocity <VALIDATED_LOW_ANGULAR_LIMIT> \
  --command-timeout 0.5 --rate-hz 10 --device cuda \
  --precision fp16 --compile --compile-mode reduce-overhead \
  --noise-mode fixed --noise-seed 42 --dry-run
```

**`--compare-to-eager`** compares FP16-eager vs. FP16-compiled using the
SAME checkpoint/sample/fixed-noise (`generate_fixed_noise`, default seed
42), reusing the same generalized comparison math as `--compare-to-fp32`
(`vla.inference.compare_action_pair`/`aggregate_action_comparisons` --
mean/max abs action/linear/angular diff, finite/linear-sign/angular-sign/
stop-move agreement; no invented pass/fail threshold). It loads a
**second, separate policy instance** from the same checkpoint for the
compiled side rather than toggling one instance's `denoise_step` back and
forth, specifically so SmolVLA's internal action queue/cache state
(`self._queues`, mutated by every `predict_action_chunk()` call) cannot
leak between the eager and compiled runs -- at the cost of a second
checkpoint load and GPU memory footprint, a deliberate, conservative
tradeoff over trying to prove the queue is contamination-free under
compilation.

**Update -- live-runner `--compile` is no longer dry-run-only**: the
original version of this feature refused `--compile` without `--dry-run`
outright. That blanket rule has been replaced by the compile-warmup/arming
state machine documented in the next section below, which makes supervised
compiled live motion possible under `--require-deadman` while keeping the
exact same safety guarantee (no real command before the first compiled
call, and several more, have been proven healthy).

No new dependency was added (`torch-tensorrt`/`tensorrt`/`onnx`/
`onnxruntime` are not used) -- `torch.compile` is already part of the
installed PyTorch stack. TensorRT support is still not started, as before.

**Live runner safety (Part 7)**: `--precision fp16` on
`scripts/run_rover_vla.py` wraps only the `predict_action_chunk()` call;
deadman, command-timeout, velocity limits, twist_mux wiring, and
`/cmd_vel_vla`-only publishing are all unchanged by this flag, and
`--device cpu` combined with `--precision fp16` is rejected at startup
(`validate_args`) rather than silently doing something unsupported. FP16
on the live runner is intended for `--dry-run` evaluation first, same as
any other new deployment-path change in this project.

**No new dependencies**: FP16 uses the existing PyTorch stack
(`torch.autocast`) only -- no `torch-tensorrt`, `tensorrt`, `onnxruntime`,
or `onnx` were added, and the Jetson CUDA installation/site-packages were
not touched.

## Compile-warmup/arming state machine (live runner)

Replaces the earlier blanket "`--compile` requires `--dry-run`" rule with
an explicit state machine so `torch.compile` can safely complete using
REAL camera/state inputs while model motion remains impossible, and only
becomes possible after several consecutive healthy compiled inference
calls. No training/checkpoint/schema/precision/`torch.compile`-target/
command-timeout/velocity-bound/topic-name/sign changes.

States: `STARTING -> WAITING_FOR_INPUTS -> COMPILING/WARMING_UP -> READY ->
ARMED`. `scripts/run_rover_vla.py`'s `StepLog.control_state` reports one of
four diagnostic labels -- `waiting_for_inputs` (no camera/state sample
received yet), `compile_warmup` (compiling and/or not yet armed),
`dry_run` (compiled dry-run, permanently unarmed), `armed` -- plus
`warmup_good_count`/`warmup_required_count` (both in the console line and
every `CSV_FIELDS` row). The label is purely diagnostic; the actual
publish decision is separate boolean logic in `run_control_step`.

**Published Twist is exactly zero in every state before ARMED** -- before
arming, `run_control_step` calls ONLY `safety.publish_emergency_stop()`,
never `safety.publish_model_output()`, regardless of the raw model output
or `dry_run`. There is no code path that can put a real (even momentarily
nonzero) command on `/cmd_vel_vla` before ARMED.

**Warmup uses real observations only** -- the warmup/health check runs
inside the existing live control loop (real camera frame, real ODrive
state, the real instruction, the real preprocessor, the already-selected
noise mode), never a dataset sample or a fabricated observation. The first
compiled `predict_action_chunk()` call happens naturally on the first
control step that has a real camera+state pair -- exactly like every
other control step, just potentially much slower (measured on Jetson:
~101s for the first compiled call vs. ~313-378ms steady-state).

**Healthy-call definition (Part 4), reusing existing logic, not a second
threshold**: a call counts toward arming only if
`VlaSafetyNode.evaluate_model_output()` -- a new, side-effect-free twin of
`publish_model_output()` added to `src/vla/teleop/ros2_sources.py` (shares
one private `_compute_result()` helper with it, so it is the IDENTICAL
`vla.deployment.compute_safe_twist()` decision, never a divergent rule) --
returns `reason == vla.deployment.REASON_OK`. That one check already
covers finite output, camera/state/model-output freshness against
`--command-timeout` (no second `--compile-warmup-max-latency` threshold
was added, per instruction -- the existing timeout serves this cleanly),
and deadman. An unhealthy call resets `warmup_good_count` to 0; a healthy
call increments it. Once `warmup_good_count >= --compile-warmup-calls`
(default 5), the state is ARMED and stays armed (monotonic -- a later
unhealthy call does not un-arm, it is simply handled by the unchanged
SafetyWrapper exactly like any other step).

**Dry-run stays permanently unarmed from a motion perspective (Part 6)**:
warmup/arming bookkeeping still runs and is still visible in
`control_state`/`warmup_good_count` for diagnostics, but the actual
publish is unconditionally `safety.publish_emergency_stop()` whenever
`--dry-run` is set, regardless of `is_armed`.

**Arming rule (Part 5)**: `validate_args()` now rejects `--compile` +
non-dry-run + no `--require-deadman` with "Compiled live motion requires
--require-deadman...". `--compile` + `--dry-run` remains always allowed
(with or without deadman). `--compile` + non-dry-run + `--require-deadman`
(+ `--deadman-button-index`) is the one allowed non-dry-run compiled
configuration.

**After ARMED, nothing is bypassed (Part 8)**: every step still goes
through the real, unmodified `safety.publish_model_output()` --
stale-camera/state watchdog, model-output freshness, finite check,
velocity clamp, and deadman gate all still apply every single step. A
later stale/non-finite/deadman-released step after arming still publishes
zero; arming is never latched as permission to ignore it.

**Usage**:
```bash
# Compiled dry-run (always zero output; warmup/arming bookkeeping runs for diagnostics only)
python scripts/run_rover_vla.py \
  --checkpoint outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000 \
  --recipe configs/vla/physical_rover_continuous.yaml \
  --instruction "find the red shoe" --camera-topic /camera/left/image_raw \
  --max-linear-velocity <VALIDATED_LOW_LINEAR_LIMIT> --max-angular-velocity <VALIDATED_LOW_ANGULAR_LIMIT> \
  --command-timeout 0.5 --rate-hz 10 --device cuda \
  --precision fp16 --compile --compile-mode reduce-overhead --compile-warmup-calls 5 \
  --noise-mode fixed --noise-seed 42 --dry-run

# Compiled "wheels-up" supervised live run -- requires --require-deadman
python scripts/run_rover_vla.py \
  --checkpoint outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000 \
  --recipe configs/vla/physical_rover_continuous.yaml \
  --instruction "find the red shoe" --camera-topic /camera/left/image_raw \
  --max-linear-velocity <VALIDATED_LOW_LINEAR_LIMIT> --max-angular-velocity <VALIDATED_LOW_ANGULAR_LIMIT> \
  --command-timeout 0.5 --rate-hz 10 --device cuda \
  --precision fp16 --compile --compile-mode reduce-overhead --compile-warmup-calls 5 \
  --noise-mode fixed --noise-seed 42 --require-deadman --deadman-button-index 5
```

Not yet run on real Jetson hardware as of this change -- do not assume
the arming sequence has been exercised physically until the wheels-up
command above has actually been run on the rover, with the deadman held
and a human ready to release it.

### Bugfix: warmup health must not depend on deadman state

A real early-wheels-up observation showed `warmup_good_count` resetting to
0 whenever the operator released the deadman during warmup
(`state=compile_warmup warmup=2/5 ... deadman=True` immediately followed
by `warmup=0/5 ... deadman=False`), because the warmup health check
originally called `VlaSafetyNode.evaluate_model_output()`, which enforces
deadman via the same decision real motion publication uses. Compile/
runtime health (is the model producing finite output on fresh inputs) and
operator intent-to-move (deadman) are orthogonal -- an operator should be
able to release the deadman mid-warmup (e.g. to reposition) without
restarting compilation.

Fixed with a new `enforce_deadman: bool = True` parameter on
`vla.deployment.compute_safe_twist()` (default preserves every existing
caller's behavior exactly) and a new `VlaSafetyNode.evaluate_model_health()`
method (`src/vla/teleop/ros2_sources.py`) that calls the same decision
with `enforce_deadman=False` -- side-effect-free, never publishes. The
warmup health check in `scripts/run_rover_vla.py` now calls
`evaluate_model_health()` instead of `evaluate_model_output()`.
`publish_model_output()` (the real motion path) was deliberately left
calling the shared helper with its default (`enforce_deadman=True`) --
it was never given an easy flag to bypass deadman, by design, so the one
real publication path cannot accidentally go deadman-free.

Confirmed after the fix: warmup now reaches 5/5 and ARMED with the
deadman held released throughout; releasing deadman after arming still
does not reset the counter or de-arm; the real publish path still
enforces deadman exactly as before (tested directly). `/cmd_vel_vla`
remains the only topic either safety method ever touches --
`evaluate_model_health`/`evaluate_model_output` never publish.

## Receding-horizon action execution (temporal-execution upgrade)

Context: the checkpoint predicts a `chunk_size`=10 action chunk per
inference call, but the live runner only ever executed action 0
(`first_action` mode) before re-observing and re-inferring -- on Jetson,
~320-400ms of compiled FP16 inference to execute ~100ms of motion, 9/10
predicted actions discarded every call. **SmolVLA remains the sole source
of `[v, omega]` throughout this change** -- nothing added computes
steering from bounding boxes, a planner, or hardcoded logic.

**New module, `src/vla/action_executor.py`**, split for testability:
- Pure decision logic: `ActionPlan`/`ExecutorState`/`get_next_action()` --
  newest completed plan always wins and resets `action_index` to 0,
  discarding whatever remained of the previous plan; a plan tagged with a
  stale instruction generation is never adopted; plan age is measured
  against the camera/state observation the chunk was PREDICTED from (never
  against publish time) and is a check SEPARATE from the existing
  camera/state watchdog, which stays active unmodified; buffer underrun
  (no fresh plan by the time the horizon is exhausted) returns zero,
  never loops/restarts/invents a command.
- `apply_gain`/`apply_deadband`/`apply_ema`/`apply_action_pipeline` --
  Part 10's fixed order (gain -> deadband -> EMA -> SafetyWrapper),
  applied to EVERY tick's raw action in BOTH execution modes. All defaults
  (gain=1.0, deadband=0.0, alpha=1.0) make the pipeline a bit-for-bit
  no-op, confirmed since `first_action` mode's existing 87-test suite
  passed unchanged after wiring it in.
- `InferenceWorker` -- at most one inference in flight on a dedicated
  background thread; a newer `submit_observation()` call overwrites
  whatever hasn't been picked up yet (never an unbounded queue); a newly
  completed plan overwrites the previous unconsumed one. The worker NEVER
  publishes -- only the control loop may call
  `safety.publish_model_output()`/`publish_emergency_stop()`.
  `process_one()` runs the worker synchronously for deterministic tests;
  `start()`/`stop()` exercise the real thread.

**`scripts/run_rover_vla.py`**: new `--action-execution-mode
{first_action,receding_horizon}` (default `first_action`, byte-for-byte
unchanged -- confirmed by the full pre-existing 87-test suite passing
without modification). `receding_horizon` mode: `run_control_step` (single-
shot, synchronous) still runs the compile-warmup phase UNCHANGED --
warmup chunks are discarded entirely, never handed to the executor
(Part 15's "warmup predictions must NOT become executable action chunks").
Once `CONTROL_STATE_ARMED`, `run_loop_receding_horizon` starts the async
`InferenceWorker` and switches to `run_receding_horizon_control_step`,
which begins with an EMPTY `ExecutorState` -- there is nothing to execute
until the worker's first post-arm plan lands, satisfying "require a fresh
post-arm chunk before motion" structurally, not via a special case.

**Deadman and instruction-change invalidation (Part 13/14)**: on an
instruction change (`InstructionHolder` gained a monotonically increasing
generation, bumped only on an actual value change) or whenever the
deadman is released, BOTH `ExecutorState` and `EmaState` are reset -- a
fresh plan is required before any nonzero motion resumes; `get_next_action`
independently refuses to adopt a plan tagged with a superseded
instruction generation even if one arrives late from the worker, so no
separate in-flight-inference cancellation was needed.

**New CLI flags** (all additive, all default to a no-op):
`--receding-horizon-actions` (default 3, range 1-5), `--max-plan-age`
(default 0.5s, separate from but never looser than `--command-timeout`'s
own watchdog), `--action-ema-alpha` (default 1.0 = no smoothing),
`--linear-command-deadband`/`--angular-command-deadband` (default 0.0 =
no-op, never raises a small command to a minimum nonzero value),
`--linear-action-gain`/`--angular-action-gain` (default 1.0 = no-op;
applied BEFORE the SafetyWrapper's velocity clamp, which remains the
final authority either way).

**Logging**: `StepLog`/`CSV_FIELDS` gained
`action_execution_mode`/`inference_in_flight`/`chunk_generation`/
`instruction_generation`/`chunk_observation_timestamp`/
`chunk_created_timestamp`/`plan_age_s`/`action_index`/`horizon_actions`/
`buffer_remaining`/`buffer_empty`/`raw_chunk_v`/`raw_chunk_omega`/
`gained_v`/`gained_omega`/`deadband_v`/`deadband_omega`/`filtered_v`/
`filtered_omega` -- enough to tell apart whether an oscillation
originated from the model's own chunk, the temporal-execution layer, the
smoothing stage, or the safety system.

**Tests**: `tests/vla/test_action_executor.py` (31 tests, pure logic +
synchronous/real-thread `InferenceWorker` coverage) and ~25 new tests in
`tests/vla/test_run_rover_vla.py` (in-order consumption then underrun,
new-chunk preemption, plan-age staleness isolated from the real camera
watchdog, instruction-change invalidation, deadman release/re-engage,
dry-run always zero, gain/deadband/EMA pipeline logging, CLI defaults/
validation, and two real-background-thread end-to-end runs of
`run_loop_receding_horizon`). 1257 fast tests total (up from 1210), zero
regressions.

**Real bugs found and fixed while writing these tests, worth
remembering**: (1) several receding-horizon tests built a chunk shorter
than the worker's `horizon`, so `build_inference_fn`'s `chunk[:, i, :]`
indexing raised `IndexError` -- silently swallowed by
`InferenceWorker.process_one()`'s own try/except (by design, so a real
inference failure never crashes the control loop) -- meaning those tests
were accidentally asserting "no plan was ever produced" instead of the
behavior they claimed to test (a real plan going stale, or a real
instruction-invalidation). Caught by noticing an assertion failed with a
suspiciously *exact* zero rather than the expected mid-pipeline value, not
by the test merely passing/failing. (2) The first version of these
integration tests constructed a BRAND NEW `FakeSafetyNode` on every
simulated control tick, which is not representative of the real
`run_loop_receding_horizon` (one long-lived `safety` instance for the
whole loop) and silently reset the camera/state-timestamp watchdog state
every tick -- fixed by threading one shared instance across every tick
within a test, the same functional-threading discipline already used for
`last_frame`/`last_state`/`ema_state` themselves.

**Not started, deliberately, per instruction**: the optional
GroundingDINO goal-verification integration ("prepare interfaces only,
and do not let it delay the primary task") -- no interface, flag, or
module for it exists yet. This is a clean, separable follow-up, not a
blocker: DINO would only ever provide a target-visible/goal-reached
diagnostic signal, never `[v, omega]`.

**Not yet run on real hardware** -- the exact dry-run, wheels-up, and
first-floor-test commands, and the recommended A/B procedure against
`first_action`, are in the report delivered with this change; do not
assume the receding-horizon behavior has been validated on the physical
rover until those have actually been run.

## Bugfix: receding-horizon deadman re-arm semantics

`run_receding_horizon_control_step()` (`scripts/run_rover_vla.py`) reset
`ExecutorState`/`EmaState` on deadman release, but then continued
submitting observations, pulling completed plans, and calling
`get_next_action()` regardless of deadman state. A plan could be adopted
or partially consumed while released, and -- because the reset only ran
on the release transition itself, not on every subsequent engaged tick --
could remain (or a newly-adopted plan computed from a submission made
before release could land) in `ExecutorState` by the time the deadman was
re-engaged, becoming executable immediately on re-arm with no fresh
inference behind it.

**Fix**: the function now branches explicitly on `deadman_enabled`.
While released: `ExecutorState`/`EmaState` are reset, any plan the worker
has already completed is drained via `worker.take_latest_plan()` and
discarded (never adopted), no new observation is ever submitted, and
`get_next_action()` is never called at all -- the raw command is forced
to exactly `(0.0, 0.0)` with `reason=REASON_NO_PLAN`. Real publication is
unaffected: `safety.publish_model_output()`/`publish_emergency_stop()`
still run every tick as before, so the existing deadman check there
independently still forces a zero Twist with `reason=deadman_released`.

A new local counter, `plan_generation` (distinct from
`InstructionHolder`'s own generation), is bumped every tick the deadman
is released, and on an instruction change. It is threaded through
`run_loop_receding_horizon`/`run_receding_horizon_control_step` exactly
like `executor_state`/`ema_state`, and is what gets passed as the
`instruction_generation=` value to `ObservationSnapshot` and
`get_next_action()` while engaged -- deliberately reusing
`vla.action_executor.get_next_action()`'s EXISTING, already-tested
"reject a plan tagged with a stale generation" logic (the module itself
is untouched) to also cover deadman re-arm: any observation submitted
before a release is tagged with the generation that was current then; once
released even once, `plan_generation` has moved on, so that observation's
eventual result -- even if the underlying inference call started before
release and only finishes during release or after re-engagement -- can
never be adopted. `run_receding_horizon_control_step`'s return tuple grew
from 6 to 7 elements (`..., instruction_generation, plan_generation`);
`first_action` mode, `SafetyWrapper`, `/cmd_vel_vla`, compile-warmup, and
all training/model code are untouched.

**Tests added** (`tests/vla/test_run_rover_vla.py`), each driving the
function directly with a real `InferenceWorker` and `process_one()` called
at the exact moments needed to simulate the race: (A) a plan already
completed before release is discarded and never adopted on re-engage; (B)
an inference that completes WHILE the deadman is released (simulating one
that started before release) is actively drained and discarded, not just
ignored; (C) re-engagement alone produces zero until a genuinely fresh,
post-reengage inference completes; (D) the first post-reengage action is
action index 0 of the NEW chunk, never a continuation of the old plan's
action index; (E) a plan's buffered-but-unconsumed actions are fully
discarded on release and never resurface across many subsequent
re-engaged ticks, even with no new inference ever completing. 1262 fast
tests total (up from 1257), zero regressions.

## Remote telemetry/dashboard (TCP/JSONL) + prompt control

Motivated by real wheels-up progress: the physical rover is now driving
around and locating targets with the receding-horizon deployment above.
This adds a REMOTE monitoring dashboard on a second computer, connected to
the Jetson over a plain TCP socket -- no new motion-command path, no
change to the learned control behavior. `first_action` mode,
`SafetyWrapper`, `/cmd_vel_vla`, compile-warmup, and all training/model
code are untouched.

**Files added**: `src/vla/telemetry_socket.py` (protocol + both sides --
`RoverTelemetryServer` for the Jetson, `RoverTelemetryClient` for the
dashboard machine, both stdlib-only: `socket`/`threading`/`queue`/`json`),
`scripts/vla_dashboard.py` (the Dash/Plotly dashboard process),
`tests/vla/test_telemetry_socket.py` (40 tests), `tests/vla/
test_vla_dashboard.py` (21 tests). **Files changed**: `scripts/
run_rover_vla.py` (`--telemetry-server`/`--telemetry-host`/
`--telemetry-port` flags, `telemetry_server.publish(log)` wired into both
`run_loop` and `run_loop_receding_horizon` at the same call site as the
existing CSV/console logging, startup banner, `validate_args`),
`tests/vla/test_run_rover_vla.py` (+9 tests), `requirements.txt` (+`dash`;
`plotly` was already present). No training/checkpoint/action-schema/sign/
deadman/command-timeout/velocity-limit/compile-warmup changes anywhere.

**Non-negotiable constraint, honored structurally, not just by
convention**: the control loop can never block on the network.
`RoverTelemetryServer.publish(log)` does ONLY an in-memory dict conversion
(`step_log_to_dict`, duck-typed off `StepLog`'s own fields -- no second,
diverging telemetry schema) plus one lock-guarded single-slot overwrite,
then sets a `threading.Event` and returns -- no `socket.send()`/`recv()`/
`accept()` of any kind happens on the calling thread, with or without a
dashboard connected. All real networking (accept loop, per-connection
writer thread, per-connection reader thread) runs on daemon background
threads `start()` spins up. Verified directly, not just asserted: a test
monkeypatches `socket.socket.send`/`sendall` to raise if called and then
calls `publish()` -- it never touches them; another times 2000 `publish()`
calls with zero clients ever connected.

**Bounded/latest-value telemetry (Part 2)**: no queue of any kind on the
server's outbound side -- one dict slot, always overwritten by the newest
sample, read and cleared by the writer thread on its own schedule. A slow
or absent dashboard can only ever cause TELEMETRY TO BE DROPPED, never
memory growth or backpressure on the control loop. The dashboard-side
rolling history is a `collections.deque` trimmed to `--history-seconds`
(default 60s) by the telemetry's own `timestamp` field; a test feeds 10,000
synthetic messages at 1.0s window and confirms the buffer stays under 500
entries, not ~10,000.

**Protocol (Part 3-4)**: one JSON object per line (`\n`-terminated), never
pickle. `TELEMETRY_PROTOCOL_VERSION = 1` on every message. `telemetry`
messages are `step_log_to_dict(log)` (every `StepLog` field, reused -- not
re-specified) plus server-added envelope fields (`type`, `protocol_version`,
`session_id`, `message_sequence`, `rover_monotonic_timestamp`). `status`
heartbeats (every `--heartbeat-interval`, default 1s, or piggybacked on a
telemetry send) carry `connected`/`active_instruction`/
`instruction_generation`. A session UUID (Part 19) is generated at server
construction and stamped on every telemetry message; the client clears its
rolling history (not merges) the instant it sees a new `session_id`,
confirmed with a test that two different session IDs in a row leave only
the second session's entries in history.

**TCP framing (Part 17)**: `split_jsonl_buffer()` is a pure function
(`bytes -> (list[bytes], bytes)`) used identically by both the server's and
client's reader loops -- tested directly for a partial message, multiple
messages in one packet, accumulation across repeated partial calls, and a
disconnect mid-message leaving a permanently unterminated remainder (never
raises, never fabricates a line). `parse_message()` is the paired pure
function for "is this line valid JSON and a JSON object" -- invalid JSON,
non-object JSON (a bare list/string/number), and empty lines all return
`None` rather than raising; a real-socket test sends literal garbage bytes
followed by a valid message on the same connection and confirms the server
is completely unaffected (the garbage is dropped, the valid message is
still processed).

**Thread architecture**: server = 1 accept thread (polls `accept()` with a
timeout so `stop()` can interrupt it cleanly) + per-connection writer/reader
thread pair (replaced wholesale on a new connection -- "at most one
dashboard connection" is enforced by `_attach()` detaching whatever was
there first). `_ClientConnection` owns its own `send()` lock so the writer
(telemetry/heartbeat) and reader (instruction acks) threads can never
interleave partial writes on the same socket. Client = 1 connect/reconnect
thread (owns the live socket, retries every `--reconnect-interval`, default
1s, on any connect failure or disconnect) + 1 sender thread draining a
`queue.Queue` of outbound commands (so `send_set_instruction()` only
enqueues and returns -- a Dash callback never touches the socket directly)
+ a reader loop run inline on the connect thread while connected. All
threads are daemon threads; `stop()` on either side closes sockets and
joins background threads with a bounded (2s) timeout -- never waits
indefinitely.

**Reconnect (Part 16)**: proven with REAL loopback sockets, not mocked --
one test disconnects a client and connects a second one to the same
server and confirms telemetry delivery resumes; another stops an entire
`RoverTelemetryServer` and starts a brand new one on the SAME port while
the original client keeps running, confirming the client's own reconnect
loop (not a new client instance) recovers and resumes receiving telemetry.
A dashboard disconnecting server-side is handled by `_detach_active()` +
the accept loop simply continuing to listen -- the rover's control loop
never sees this at all (it only ever calls `publish()`).

**Prompt command (Part 6-7, 12)**: the ONLY recognized message type is
`set_instruction`; `_handle_message` has no branch for anything else, and
`_handle_set_instruction` reads exactly one field (`instruction`) off the
incoming dict -- validated as a string, stripped, rejected if empty or over
`--max-instruction-length` (default 500), then routed through ONE call:
`instruction_holder.set(cleaned)` -- the EXISTING `InstructionHolder` from
`scripts/run_rover_vla.py`, never a second instruction-holding mechanism.
This reuses `InstructionHolder`'s existing idempotent-generation behavior
unmodified: a test confirms re-sending the SAME instruction does not bump
`instruction_generation`, and a real end-to-end test confirms a changed
instruction does -- which is exactly what the receding-horizon executor
already keys plan invalidation off of (see the bugfix section above), so a
remote prompt change invalidates old action plans through the SAME existing
path a local stdin instruction change does, with zero new invalidation
logic. Every ack echoes back the caller's `request_id`. A payload with
extra fields (`v`, `omega`, `deadman`, `max_linear_velocity`, `compile`)
alongside a valid `instruction` is accepted for the instruction only --
those other keys are never read by any code path; a dedicated test sends
exactly such a payload and confirms only the instruction took effect. A
message of type `set_velocity`/`cmd_vel`/`set_deadman`/
`set_safety_limits`/`shell` is a complete no-op (tested) -- there is no
motion-command, deadman-override, safety-limit, or shell-command surface
anywhere in this protocol, by construction (one message type recognized,
one field read off it).

**Dashboard layout/charts (Part 11, 13-15)**: `scripts/vla_dashboard.py`
is deliberately structured so every pure data/figure/CLI function
(`compute_safety_counts`, the five `build_*_chart` Plotly figure builders,
`format_connection_badge`/`format_inference_status`, `row_from_telemetry`,
`build_arg_parser`/`validate_args`) is importable with NO `dash` import at
module scope -- `dash`'s own imports are deferred into
`build_layout`/`register_callbacks`/`main()`. Header, six status badges
(connection/control-state/safety-reason/deadman/action-mode/inference-
status), a prompt text input + button + status line, 10 metric cards, a
safety rolling-count line, and 5 Plotly graphs (motion, angular, wheel
velocities, timing-in-ms, action-chunk-execution with `chunk_generation`
on its own axis so a preemption is visually obvious) are all driven by one
`dcc.Interval`-triggered callback that calls `client.get_snapshot()` once
and fans it out to every Output -- never multiple independent snapshot
reads that could observe different instants. "Current prompt" is
deliberately driven ONLY from `telemetry.instruction`/`last_ack` (both
already-confirmed values), never from the text input's own pending value
(Part 12's "do not optimistically report success").

**Backpressure / reliable acks (Part 18)**: telemetry is latest-value/
best-effort (may be dropped under a slow network, by design); instruction
acks are NOT part of that path -- they are sent directly by the reader
thread handling the inbound `set_instruction` the instant it's processed,
over the same TCP connection's own in-order, reliable delivery (no
separate queue to drop from). The dashboard's outbound queue
(`send_set_instruction`) is for commands FROM the dashboard, is unbounded
in practice but only ever receives one entry per button click, and is
best-effort if nothing is connected at send time (dropped, since there's
nothing to resume a mid-flight outbound queue onto) -- the UI's displayed
"accepted" state comes only from a real ack actually received, never from
having successfully enqueued.

**Shutdown ordering (Part 23)**: `scripts/run_rover_vla.py main()`'s
`finally` stops the telemetry server AFTER `loop_fn()` returns/raises --
and `run_loop`/`run_loop_receding_horizon`'s OWN `finally` (which publishes
the emergency stop) always runs first, strictly inside that call, before
control ever reaches the telemetry-stop line. `RoverTelemetryServer.stop()`
joins its accept thread with a bounded 2s timeout -- never waits
indefinitely for a socket thread, and emergency-stop publication can never
be delayed by networking shutdown.

**Dependencies**: Jetson (rover side) needs nothing new at all --
`src/vla/telemetry_socket.py`'s server half is stdlib-only
(`socket`/`threading`/`queue`/`json`/`uuid`). The dashboard machine needs
`dash` (newly added to `requirements.txt`) and `plotly` (already present).
`dash` does not need to be installed on the Jetson -- nothing in the
rover-side code path imports it.

**Test results**: `tests/vla/test_telemetry_socket.py` (40, including real
loopback-socket reconnect/backpressure/stale-indicator tests, not just
mocks) + `tests/vla/test_vla_dashboard.py` (21, including a real `Dash`
app-construction smoke test and a real end-to-end manual check wiring a
real `RoverTelemetryServer` + `RoverTelemetryClient` + the real registered
Dash callback together, confirming a remote `set_instruction` call reaches
the real `InstructionHolder`) + `tests/vla/test_run_rover_vla.py` (+9: CLI
defaults/acceptance, port validation, banner content, `telemetry_server
.publish()` called once per iteration in both loop modes, behavior
unaffected when `telemetry_server=None`). 1332 fast tests total (up from
1262), zero regressions; the `dash` install was followed by a full
`pytest` run per this project's own established gotcha-discipline (prior
`lerobot[smolvla]` installs have silently broken torch/CSRT before) --
confirmed clean.

**Example commands**:
```bash
# On the Jetson (rover):
python scripts/run_rover_vla.py \
    --checkpoint outputs/vla/training/<run>/checkpoint_step_17500 \
    --instruction "find the red shoe" \
    --max-linear-velocity 0.3 --max-angular-velocity 0.8 \
    --require-deadman --deadman-button-index 5 \
    --telemetry-server --telemetry-host 127.0.0.1 --telemetry-port 8765

# On the remote dashboard machine, first open a separate SSH tunnel:
# ssh -N -L 8765:127.0.0.1:8765 user@jetson
python scripts/vla_dashboard.py \
    --rover-host 127.0.0.1 --rover-port 8765 \
    --dashboard-host 127.0.0.1 --dashboard-port 8050

# Browser: http://localhost:8050
```

**Not done / explicitly out of scope per instruction**: no image/video
streaming (Part 25 -- telemetry + prompt control only), no remote-drive
capability of any kind, no change to how the dashboard's connectivity
could ever gate rover safety (it never does), and this has not yet been
exercised against the real Jetson + a real second machine on the same
network -- only real loopback (127.0.0.1) sockets so far. The exact
multi-machine wheels-up verification (confirm telemetry/dashboard over an
actual LAN, confirm a remote prompt change actually redirects the rover)
is the natural next real-hardware step, not yet run.

### Dashboard visual redesign

Followup, purely cosmetic -- no protocol/schema/callback-wiring changes
beyond what the new visuals needed. Applied this project's `dataviz`
skill's method (fixed categorical color order, status colors reserved for
real state, hairline solid grid/axes, mark specs, always-present legends
for 2+ series, hover crosshairs) rather than default Plotly styling.

**Real anti-pattern caught and fixed**: the original "Action Chunk
Execution" chart put `chunk_generation` (an unbounded, session-long
counter) on a second y-axis against `action_index`/`buffer_remaining`
(bounded 0..horizon) on the first -- a dual-axis chart, the skill's #1
flagged anti-pattern (the alignment between two arbitrary scales invents
a correlation that isn't there). Split into two single-axis charts:
`build_chunk_generation_chart` (one series, no legend box) and
`build_action_buffer_chart` (`action_index` + `buffer_remaining`, which
genuinely do share one 0..horizon scale).

**New**: `scripts/assets/vla_dashboard.css` (design tokens -- light/dark
surfaces, text-ink roles, a fixed 5-slot categorical order sized to this
dashboard's needs, status colors -- plus the badge/card/chart-card/
metric-grid component styles; Dash auto-serves anything under this
folder, wired explicitly via `assets_folder=` so it works regardless of
cwd). **Changed**: `scripts/vla_dashboard.py` -- `build_layout` now
produces an app-bar + status-badge row + prompt card + metric-grid stat
tiles + safety chips + a chart grid, all under one `#theme-root` div whose
`data-theme` attribute a toggle button flips (state persisted via
`dcc.Store(storage_type="local")`); every chart builder takes a `theme`
argument and returns an explicitly colored `go.Figure` (fixed series hues
from `THEME_COLORS`, never Plotly's own default cycling palette) so the
charts actually repaint on toggle, not just the surrounding chrome. Added
`connection_badge_variant`/`safety_badge_variant` (map state -> one of the
reserved good/warning/critical/neutral classes -- `deadman_released`/
`emergency_stop` are deliberately classified `neutral`, not alarming: both
are ordinary safe states, not problems, so red/amber stays meaningful for
when something is actually wrong) and `format_metric` (stat-tile value
formatting -- proportional figures, never `tabular-nums`, which is
reserved for columns that must align vertically).

**Verified**: 13 new tests (`test_vla_dashboard.py`, 34 total in that
file) -- both themes repaint every chart's `paper_bgcolor`, no chart
builder ever sets a second y-axis, series colors come from the fixed
palette rather than Plotly defaults, gridlines stay solid, the
single-series chunk-generation chart has no legend while the two-series
action-buffer chart does. Re-ran the real end-to-end check from the
telemetry-dashboard session (real `RoverTelemetryServer` +
`RoverTelemetryClient` + real registered Dash callback) against the new
28-output poll callback -- still round-trips a remote `set_instruction`
to the real `InstructionHolder` correctly. Also started the real Dash dev
server in the background with a synthetic telemetry feed and confirmed
over plain HTTP (`curl`) that it serves a real 200 response and the new
CSS asset loads from `/assets/vla_dashboard.css` -- this environment has
no browser-automation tool that can reach `localhost`, so an actual
rendered-pixels screenshot was not possible; a human should give it a
quick look in a real browser before calling the visual pass fully done.
1345 fast tests total (up from 1332), zero regressions.