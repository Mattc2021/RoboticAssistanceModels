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
- **`RoverAction`**: `[linear_velocity_mps, angular_velocity_radps]` --
  the *only* learned action space. PWM, per-wheel voltage, and motor duty
  cycle are explicitly disallowed from ever entering this contract.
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
