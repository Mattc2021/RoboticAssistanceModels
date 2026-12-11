# Seeing-Eye Rover: Robotic Assistance Models

[![Linux regression](https://github.com/Mattc2021/RoboticAssistanceModels/actions/workflows/public-release-regression.yml/badge.svg?branch=main)](https://github.com/Mattc2021/RoboticAssistanceModels/actions/workflows/public-release-regression.yml)
[![Security](https://github.com/Mattc2021/RoboticAssistanceModels/actions/workflows/security.yml/badge.svg?branch=main)](https://github.com/Mattc2021/RoboticAssistanceModels/actions/workflows/security.yml)
[![Windows regression](https://github.com/Mattc2021/RoboticAssistanceModels/actions/workflows/windows-regression.yml/badge.svg?branch=main)](https://github.com/Mattc2021/RoboticAssistanceModels/actions/workflows/windows-regression.yml)

[Development environment and repository maintenance](docs/maintenance.md). Public visibility is not a redistribution license; see [data rights](DATA_LICENSES.md) and the [model card](MODEL_CARD.md).

A small ground rover that finds objects from spoken-style instructions such as *"find the red
shoe"*. A fine-tuned **vision-language-action (VLA)** model looks at the rover's camera, reads
its wheel speeds and the instruction, and outputs a driving command (forward speed and turn
rate) ten times a second. It runs on an NVIDIA Jetson Orin Nano on the rover, behind a safety
layer and a hold-to-drive deadman switch.

This repository contains everything around that model: collecting driving demonstrations,
turning them into training data, training and evaluating the policy, benchmarking it on the
Jetson, running it live on the rover, and monitoring it from a laptop. It also contains the
earlier perception work it grew out of: open-vocabulary object grounding, tracking, and
classical navigation.

> **Where things live:** this README is the single place for current status, setup, and
> commands. The day-by-day history of how the project got here is in
> [docs/devlog.md](docs/devlog.md). The full Jetson bring-up procedure is in
> [docs/jetson_deployment.md](docs/jetson_deployment.md).

---

## Contents

- [Status](#status)
- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Quick start with the `bin/` scripts](#quick-start-with-the-bin-scripts)
- [CLI reference](#cli-reference)
- [Configuration files](#configuration-files)
- [Testing](#testing)
- [Safety rules](#safety-rules)
- [Documentation index](#documentation-index)

---

## Status

*Last updated: December 2026.*

| Area | State |
|---|---|
| **VLA policy** | Training Cycle 1 is done. The current best checkpoint is `outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000`: SmolVLA fine-tuned for 20k steps on 20 training episodes (1,153 frames) from 25 successful teleop demonstrations, with zero-turn loss weighting. It fits the demonstrations well, but there is a real train-to-test generalization gap. |
| **Live deployment** | Runs on the Jetson with FP16, `torch.compile`, and receding-horizon chunk execution. Steady-state inference is about 313–378 ms (FP32 eager was about 1,400 ms). The rover is driving and locating targets in supervised, deadman-held tests. **It is not an autonomous-deployment checkpoint.** |
| **Remote dashboard** | Built and tested over loopback. It has not yet been verified across a real LAN between the Jetson and a second machine. |
| **Data collection** | Physical ROS2 teleop collection, promotion to schema 3.0, validation, success-only dataset build, and stratified splits all work end to end. |
| **Grounding / tracking** | Grounding DINO plus a spatial reranker reaches Recall@0.5 of 0.580 on the full RefCOCO val split (raw DINO: 0.502), with a 1.5% regression rate. CSRT tracking with re-verification works on a live camera. Neither is in the VLA control loop. |
| **Navigation** | A hardware-free localization and navigation-decision demo plus a ROS2 adapter exist. They have not been tested on the rover. |

**Next up (Training Cycle 2):** collect supervised physical rollouts and human corrections
to grow the dataset and close the held-out generalization gap. Also verify the dashboard
over a real network.

### Open TODOs in the code

Open work is marked in the source as `TODO(<AREA>)`. Find every one with
`git grep -n "TODO("`.

| Area | What's open | Where |
|---|---|---|
| SAFETY | Record validated hardware velocity limits and tighten the dataset action bounds to match | `configs/vla.physical_rover.yaml` |
| SAFETY | No software E-stop: `estop.available: true` is rejected and the `X` key stays disabled | `src/vla/teleop/config.py`, `src/vla/teleop/terminal.py` |
| EVAL | Closed-loop evaluation protocol and metrics computed from live-run CSV logs | `src/vla/evaluation.py` |
| DATA | Physical teleop EDA still assumes schema 2.0. Make it schema-3.0-aware or retire it | `scripts/run_physical_teleop_eda.py` |
| HARDWARE | Record the camera node's published resolution | `configs/hardware.yaml` |
| HARDWARE | turns/s → m/s wheel conversion (gear ratio, wheel diameter). Not needed by schema 3.0 | `src/vla/teleop/ros2_sources.py` |
| HARDWARE | No accepted/applied motor-command feedback topic | `src/vla/teleop/sources.py` |
| TEST | ROS2 hardware test that reads a real camera frame | `tests/vla/teleop/test_hardware_webcam.py` |
| NAV-OWNED | `demo_navigation.py` imports navigation modules that don't exist | `scripts/demo_navigation.py` |

---

## How it works

```text
            ┌───────────────────────── Jetson Orin Nano (on the rover) ─────────────────────────┐
 camera ───►│ /camera/left/image_raw ─┐                                                         │
 ODrive ───►│ wheel velocities ───────┼─► SmolVLA ─► [v, ω] chunk ─► executor ─► safety ─► /cmd_vel_vla ─► twist_mux ─► /cmd_vel ─► motors
 "find the  │ instruction ────────────┘   (10 actions)  (gain/deadband/EMA)  (limits, deadman,  │        ▲
  red shoe" │                                                             staleness watchdog)│   joystick (higher priority)
            │                       telemetry (TCP/JSONL) ───────────────────────────────────►│──► laptop dashboard (view + change prompt)
            └───────────────────────────────────────────────────────────────────────────────────┘
```

- **Model input:** one front-left RGB image, two wheel velocities (turns/s), and the
  instruction text.
- **Model output:** `[linear_velocity_mps, angular_velocity_radps]`, predicted as a chunk of
  10 future actions (1 second at 10 Hz).
- **Execution:** in `receding_horizon` mode, the runner uses the first few actions of each
  chunk while the next prediction runs in the background. In `first_action` mode it uses
  action 0 only and re-infers every step.
- **Safety:** every command passes through velocity clamps, a camera/state/model-output
  freshness watchdog, a finite-value check, and, in live mode, the deadman switch. The runner
  only ever publishes `/cmd_vel_vla`. `twist_mux` gives the joystick priority over it.
- **The model is the only source of motion.** There is no hand-coded steering from bounding
  boxes. Grounding DINO is used for perception research and EDA, not control.

### The development loop

```text
collect (teleop) ─► promote ─► validate ─► build LeRobot dataset ─► split ─► train ─► evaluate
       ▲                                                                                │
       └──── supervised live runs on the rover ◄── dry run ◄── Jetson benchmark ◄───────┘
```

Each arrow has a script, and the common paths have a one-line `bin/` wrapper (see
[Quick start](#quick-start-with-the-bin-scripts)).

### Data schemas

Episodes carry a `schema_version`, and schemas are never mixed in one dataset.

| Schema | Action | State | Use |
|---|---|---|---|
| **3.0 (current)** | `[linear_velocity_mps, angular_velocity_radps]` (body-space Twist, from `/cmd_vel_joy`) | six raw ODrive fields; the model uses the two velocities | all physical rover data |
| 2.0 | left/right wheel velocity (m/s) | — | historical, test fixtures only |
| 1.0 | `[v, ω]` | simulated | historical simulation data only |

Full contract: [docs/vla.md](docs/vla.md) ("Schema 3.0") and
[configs/vla.physical_rover.yaml](configs/vla.physical_rover.yaml).

---

## Repository layout

```text
bin/                      One-line wrappers for the most common runs (bash; Git Bash on Windows)
  lib/common.sh           Shared defaults: checkpoint, recipe, dataset naming, Python detection
  rover.env.example       Copy to bin/rover.env for per-machine settings (gitignored)
configs/                  YAML configs: VLA contract, training recipe, teleop/ROS2 topics, grounding
  vla/physical_rover_continuous.yaml   Frozen training/inference recipe for the current policy
docs/                     Design docs, deployment guide, and the historical devlog
scripts/                  Python CLI entry points (see the CLI reference below)
  assets/                 Dashboard CSS
src/                      Library code (scripts add src/ to sys.path)
  vla/                    Schemas, episodes, LeRobot writer, training, evaluation, inference,
                          deployment safety, action executor, telemetry socket
  vla/teleop/             Teleop collection, ROS2 sources (camera, ODrive, Twist, joy), recorder
  vla/converters/         Raw teleop session → RoverEpisode conversion
  grounding/              Grounding DINO adapter, expression parser, spatial rerankers
  tracking/               CSRT tracker, target state machine, tracking metrics
  navigation/             Target localization, navigation goals and decisions, ROS adapter
  data/                   RefCOCO loader, dataset registry, promotion, splitting, validation
  analysis/               EDA and action-distribution helpers
  evaluation/             Grounding metrics
tests/                    pytest suite (about 1,350 fast tests; hardware tests are opt-in markers)
datasets/                 Raw and custom datasets (gitignored except READMEs)
outputs/                  Run outputs (gitignored, except the current best checkpoint via Git LFS)
```

---

## Setup

There are three kinds of machine. You only need the ones you'll use.

| Machine | Used for | Python env |
|---|---|---|
| **Workstation** (Windows, RTX GPU) | training, evaluation, EDA, tests | `.venv` with CUDA torch |
| **Jetson Orin Nano** (on the rover) | live inference, benchmarks, collection | JetPack torch and ROS2 |
| **Dashboard machine** (any laptop) | remote monitoring | anything with `dash` and `plotly` |

### Workstation (fresh clone, Windows + CUDA)

Tested with **Python 3.11.1**, torch 2.10 + CUDA 13.0, lerobot 0.4.4, and transformers 4.57,
on an RTX 3090 Ti.

```bash
# 1. Clone. The current checkpoint is stored with Git LFS (about 1.6 GB).
git lfs install
git clone https://github.com/Mattc2021/RoboticAssistanceModels.git
cd RoboticAssistanceModels
git lfs pull                       # only needed if the clone was made before `git lfs install`

# 2. Virtual environment
py -3.11 -m venv .venv
.venv\Scripts\activate             # PowerShell / cmd
# source .venv/Scripts/activate    # Git Bash
python -m pip install --upgrade pip

# 3. Dependencies
pip install -r requirements.txt
```

**Then repair the two install-order problems.** Installing `lerobot[smolvla]` silently
replaces CUDA torch with a CPU build, and pulls in `opencv-python-headless`, which breaks
`opencv-contrib-python` (CSRT tracking). Run these **after every lerobot install or
upgrade**. Match `cu130` and the versions to your driver (`nvidia-smi`) and the torch version
pip installed:

```bash
pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.10.0 torchvision --force-reinstall --no-deps
pip uninstall -y opencv-python-headless opencv-contrib-python
pip install opencv-contrib-python --force-reinstall --no-deps
```

**Verify** before trusting any result:

```bash
python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"   # CUDA: True
python -c "import cv2; cv2.TrackerCSRT_create(); print('CSRT ok')"
python -c "import lerobot, dash; print('lerobot + dash ok')"
bin/preflight.sh --no-ros          # checks torch/CUDA, lerobot, src/vla, and the checkpoint
bin/test.sh                        # fast suite, should pass with no GPU/hardware tests
```

The `bin/*.sh` scripts need bash. On Windows, run them from **Git Bash**. They find
`.venv` automatically, whether or not it is activated.

### Jetson Orin Nano

The short version is below. The full procedure is in
[docs/jetson_deployment.md](docs/jetson_deployment.md): ROS2 sourcing, topic checks,
twist_mux, deadman, wheels-up and floor tests, and troubleshooting.

```bash
git lfs install && git clone https://github.com/Mattc2021/RoboticAssistanceModels.git
cd RoboticAssistanceModels
source /opt/ros/<distro>/setup.bash          # plus your rover workspace overlay
source .venv/bin/activate                    # the env with JetPack torch + lerobot
cp bin/rover.env.example bin/rover.env       # then set limits, deadman index, PYTHON if needed
bin/preflight.sh                             # CUDA, checkpoint, rclpy, ROS2 topics, collection preflight
```

> **Do not run `pip install -r requirements.txt` on the Jetson.** Generic PyPI torch replaces
> JetPack's CUDA build. Install only what's missing, and re-check
> `torch.cuda.is_available()` afterwards. The rover side needs nothing extra for the
> dashboard (the telemetry server is stdlib-only).

### Dashboard machine

```bash
pip install dash plotly        # or the full workstation env
ssh -N -L 8765:127.0.0.1:8765 user@jetson  # in a separate terminal
bin/dashboard.sh 127.0.0.1   # then open http://localhost:8050
```

### Datasets

- **Rover data** is generated locally by collection and lives under `datasets/raw/teleop/`
  and `datasets/custom/vla/`, which are gitignored. Copy it between machines as needed.
  Training Cycle 1 used `full_episode_v1`.
- **RefCOCO / RefCOCO+ / RefCOCOg** are needed only for the grounding work, and you have to
  download them yourself. See [datasets/raw/README.md](datasets/raw/README.md) for the
  expected layout.
- **Hugging Face downloads:** `lerobot/smolvla_base` downloads on first training run.
  Grounding DINO downloads on first grounding run.

---

## Quick start with the `bin/` scripts

The `bin/` wrappers cover the runs you do most often, using the settings that actually
produced the current results. Each one:

- prints the exact Python command before running it, so you can copy and tweak it
- passes any extra flags through to the underlying script (later flags override the defaults)
- shows its own help with `--help`

### Per-machine settings: `bin/rover.env`

```bash
cp bin/rover.env.example bin/rover.env    # gitignored; edit it
```

It holds the values that differ per machine or that must be chosen deliberately: velocity
limits, deadman button index, rover IP, `PYTHON` path, checkpoint, instruction, and
precision/compile toggles. Anything set on the command line wins, for example
`COMPILE=0 bin/rover.sh dryrun`.

### The wrappers

| Script | Runs on | What it does |
|---|---|---|
| `bin/preflight.sh [--no-ros]` | Jetson, any | Read-only readiness check: torch/CUDA, lerobot, checkpoint present (not an LFS stub), rclpy, ROS2 topics, collection preflight |
| `bin/rover.sh dryrun` | Jetson | Full live pipeline with `/cmd_vel_vla` forced to zero. **Always run this first.** |
| `bin/rover.sh live [-y]` | Jetson | Supervised motion with `--require-deadman`. Asks for confirmation unless `-y` |
| `bin/dashboard.sh 127.0.0.1` | laptop | Remote telemetry dashboard plus instruction box at `http://localhost:8050` |
| `bin/benchmark.sh [short\|full]` | Jetson, workstation | Latency/memory benchmark. Picks the Jetson or desktop script automatically |
| `bin/collect.sh` | Jetson | Record teleop demonstrations into `datasets/raw/teleop/<session>/` |
| `bin/promote.sh <session_dir>...` | any | Raw sessions → schema 3.0 RoverEpisodes in `datasets/custom/vla/rover_episodes/$COLLECTION` |
| `bin/build-dataset.sh [--overwrite]` | workstation | Validate → success-only LeRobot dataset → stratified split → action-distribution report |
| `bin/train.sh <run_name>` | workstation | Fine-tune SmolVLA with the Cycle 1 recipe (20k steps, about 5 h on a 3090 Ti) |
| `bin/evaluate.sh [checkpoint]` | workstation | Offline eval on held-out episodes (fixed noise) plus the predicted-vs-expert report |
| `bin/test.sh [fast\|vla\|teleop\|jetson\|ros2\|all]` | any | pytest with the right marker selection |

`bin/rover.sh` defaults to the configuration currently used on the rover: Cycle 1 step-20000
checkpoint, FP16, `torch.compile` (about 100 s first call; output stays zero until warmup
arms), `receding_horizon` execution, fixed noise seed 42, telemetry server on port 8765,
10 Hz, 0.5 s command timeout. It writes a CSV log to
`outputs/vla/live/<mode>_<timestamp>.csv`. While it runs, type a new instruction and press
Enter to change the task.

### Common workflows

**Run the rover (on the Jetson, rover stack already up):**

```bash
bin/preflight.sh
bin/rover.sh dryrun                                   # look at predictions, latency, warmup → ARMED
bin/rover.sh live                                     # wheels up first, deadman held
bin/rover.sh live --instruction "find the blue cup"   # any run_rover_vla.py flag can be appended
```

**Watch it from a laptop:**

```bash
bin/dashboard.sh 127.0.0.1  # after establishing the SSH tunnel
```

**Collect, then retrain (Training Cycle 2):**

```bash
bin/collect.sh                                        # on the Jetson
COLLECTION=cycle2_v1 bin/promote.sh datasets/raw/teleop/<session_id> [<more sessions>]
COLLECTION=cycle2_v1 bin/build-dataset.sh             # review the action-distribution report
COLLECTION=cycle2_v1 bin/train.sh cycle2_run1
COLLECTION=cycle2_v1 bin/evaluate.sh outputs/vla/training/cycle2_run1/checkpoint_step_20000
CHECKPOINT=outputs/vla/training/cycle2_run1/checkpoint_step_20000 bin/benchmark.sh   # on the Jetson
```

`COLLECTION` sets every dataset path in one go: `rover_episodes/<C>`, `lerobot/<C>_success`
(repo id `rover/<C>_success`), and `splits/<C>_stratified.yaml`. The default is
`full_episode_v1`.

---

## CLI reference

Every script lives in `scripts/` and supports `--help`. Run them from the repo root. **★**
marks the ones wrapped by `bin/`.

### Live rover and deployment

| Script | Purpose |
|---|---|
| ★ `run_rover_vla.py` | Live closed-loop SmolVLA runner. Key flags: `--checkpoint`, `--instruction`, `--max-linear-velocity`/`--max-angular-velocity` (required), `--dry-run`, `--require-deadman --deadman-button-index N`, `--precision fp16`, `--compile`, `--action-execution-mode receding_horizon`, `--receding-horizon-actions`, `--max-plan-age`, `--action-ema-alpha`, `--*-command-deadband`, `--*-action-gain`, `--telemetry-server`, `--log-csv`, `--max-steps` |
| ★ `vla_dashboard.py` | Remote Dash dashboard. `--rover-host` (required), `--rover-port 8765`, `--dashboard-port 8050`, `--history-seconds`, `--save-csv` |
| ★ `benchmark_smolvla_jetson.py` | Jetson benchmark (tegrastats). `--mode {select_action,predict_action_chunk,both}`, `--precision`, `--compile`, `--compare-to-fp32`, `--compare-to-eager` |
| ★ `benchmark_smolvla_windows.py` | Desktop benchmark (nvidia-smi), same core flags |
| `compare_benchmark_summaries.py` | Side-by-side table from `--summary label=path/summary.json` (repeatable) |
| `validate_physical_sign_convention.py` | Log one manually run, operator-observed axis test, to confirm the software `[v, ω]` sign convention matches the rover's wiring |
| `check_ros2_rover_interfaces.py` | Read-only ROS2 graph diagnostic (topics, types, rates, camera frames). `--sign-check` |

### Data collection and dataset building

| Script | Purpose |
|---|---|
| ★ `collect_rover_dataset.py` | Teleop collection. `--config <teleop yaml>`, `--preflight-only` |
| ★ `promote_teleop_dataset.py` | Raw session → RoverEpisodes (schema 3.0 default). `--session`, `--output`, `--config`, `--schema-version`, `--include-incomplete` |
| ★ `validate_vla_dataset.py` | Validate episodes. `--path`, `--dataset`, `--teleop`, `--vla-config`, `--report` |
| ★ `build_success_only_vla_dataset.py` | LeRobot dataset from episodes with `success: true` only |
| `build_vla_dataset.py` | LeRobot dataset from all given episodes. `--episodes-dir`/`--episodes`, `--repo-id`, `--output`, `--cameras`, `--state-fields` |
| ★ `create_stratified_vla_splits.py` | Whole-episode train/val/test split balanced by action distribution |
| `create_vla_splits.py` | Simple whole-episode split for RoverEpisode directories |
| `build_teleop_manifest.py` | Training-data manifest CSV (marks bad episodes excluded, never deletes) |
| `summarize_vla_dataset.py` | Episode/frame/task counts for a RoverEpisode dataset |

### Training and evaluation

| Script | Purpose |
|---|---|
| ★ `train_rover_vla.py` | SmolVLA fine-tuning. `--recipe` supplies chunk size, lr, optimizer, and masking. Also `--steps`, `--batch-size`, `--zero-omega-weight`, `--checkpoint-steps`, `--resume-from`, `--log-action-dim-loss` |
| ★ `evaluate_rover_vla.py` | Offline eval. `--eval-split {train,validation,test}`, `--noise-mode fixed`, `--num-noise-samples N`, `--num-steps` |
| ★ `analyze_vla_predictions.py` | Predicted-vs-expert plots and confusion matrices from an evaluation dir |
| `compare_train_test_generalization.py` | Train-split vs test-split evaluation comparison (memorization vs generalization) |
| `plot_vla_history.py` | Visual history across all training/evaluation runs |
| ★ `analyze_vla_action_distribution.py` | Action-balance report (stop/straight/left/right) per split |

### Training diagnostics (one-off investigations, kept for reproducibility)

`analyze_memorization_test.py`, `analyze_memorization_convergence.py`,
`analyze_action_dim_participation.py`, `analyze_loss_weighting_ablation.py`,
`analyze_production_checkpoints.py`, `analyze_best_checkpoint.py`,
`compare_production_checkpoints.py`, `compare_optimizer_presets.py`,
`analyze_control_pipeline.py`. Each one's docstring names the investigation it belongs to,
and the findings are written up in [docs/devlog.md](docs/devlog.md).

### Grounding, tracking, and navigation

| Script | Purpose |
|---|---|
| `inspect_refcoco.py` | Print and summarize RefCOCO samples. `--dataset`, `--split`, `--num-samples`, `--save-images` |
| `run_grounding.py` | Ground one RefCOCO expression with Grounding DINO. `--dataset refcoco --split val --index 10` |
| `evaluate_grounding.py` | Batch grounding eval. `--limit`, `--reranker {none,spatial,spatial_v2}`, `--same-samples-from <predictions.csv>` |
| `live_grounding.py` | Live webcam grounding plus CSRT tracking. `--camera 0 --prompt "green water bottle"` |
| `summarize_tracking_session.py` / `summarize_live_session.py` | Metrics for a live tracking or grounding session directory |
| `promote_session.py`, `aggregate_failures.py`, `validate_data.py`, `create_splits.py` | Curate live sessions into datasets, aggregate hard negatives, validate, split |
| `demo_navigation.py` | Hardware-free localization and navigation-decision demo |

### EDA and misc

| Script | Purpose |
|---|---|
| `run_lesson6_eda.py` | Report-ready plots and tables across grounding, tracking, and VLA data |
| `run_physical_teleop_eda.py` | Physical-teleop EDA (still assumes schema 2.0 actions; not yet updated for 3.0) |
| `vla_smoke_test.py` | Original Day 6.0 SmolVLA stack smoke test |
| `_gen_vla_fixture.py`, `_gen_wheel_velocity_fixture.py` | Regenerate test fixtures |

---

## Configuration files

| File | What it controls |
|---|---|
| `configs/vla/physical_rover_continuous.yaml` | **Frozen training recipe:** chunk 10, lr 1e-4, SmolVLA optimizer preset, padded-dim masking, 10 ODE steps. Re-run the memorization diagnostic before changing it. |
| `configs/vla.physical_rover.yaml` | Schema 3.0 input/output contract: cameras, state/action fields, normalization, dataset action bounds. These are **not** hardware limits. |
| `configs/teleop_collection.ros2_rover.yaml` | ROS2 topics and message types for the camera, ODrive telemetry, and teleop commands |
| `configs/teleop_collection.yaml` | ROS-free collection config (default for tests and development) |
| `configs/hardware.yaml` | Physical rover hardware record |
| `configs/vla.yaml` | Historical schema 1.0 contract |
| `configs/grounding.yaml` | Reranker weights and tracking defaults |
| `configs/datasets.yaml` | Dataset registry (see [docs/datasets.md](docs/datasets.md)) |
| `configs/navigation.yaml` | Navigation frames, topics, and decision settings |
| `bin/rover.env` | Your per-machine wrapper settings (gitignored; template in `bin/rover.env.example`) |

---

## Testing

```bash
bin/test.sh                    # fast suite: no GPU, network, camera, or ROS2 (python -m pytest)
bin/test.sh vla                # real SmolVLA download + GPU (pytest -m vla_integration)
bin/test.sh jetson             # on a real Jetson (pytest -m jetson_hardware)
bin/test.sh ros2               # against a live ROS2 graph (pytest -m ros2_hardware)
bin/test.sh teleop             # with a real camera/teleop device (pytest -m teleop_hardware)
bin/test.sh fast -k dashboard  # extra args go straight to pytest
```

Markers are defined in `pyproject.toml`. The default run excludes all hardware markers.
After any `pip install` that touches lerobot, torch, or opencv, re-run the fast suite. Past
installs have silently broken CUDA and CSRT.

---

## Safety rules

See [SECURITY.md](SECURITY.md) for authenticated remote monitoring, checkpoint trust, and release precautions. This is supervised academic research, not a certified autonomous assistive device.

These are enforced in code where possible. The rest is procedure.

1. **Dry run first** after any change to the checkpoint, config, or code (`bin/rover.sh dryrun`).
2. **Live motion always requires the deadman.** `bin/rover.sh live` always passes
   `--require-deadman`, and compiled live runs refuse to start without it.
3. **Velocity limits have no default.** Use limits validated on the rover, not the dataset
   bounds in `configs/vla.physical_rover.yaml`.
4. **Nothing moves before the model is warmed up.** With `--compile`, output is exactly zero
   until five consecutive healthy inference calls (state `ARMED`).
5. The runner only publishes **`/cmd_vel_vla`**. `twist_mux` must give the joystick higher
   priority.
6. The dashboard can only change the instruction. It cannot drive, change limits, or
   override the deadman, and losing it never affects the rover.
7. Progress through the stages: wheels up, then a low-speed supervised floor test. See
   [docs/jetson_deployment.md §27](docs/jetson_deployment.md#27-recommended-test-progression).

---

## Documentation index

| Doc | Contents |
|---|---|
| [docs/jetson_deployment.md](docs/jetson_deployment.md) | Step-by-step Jetson bring-up, twist_mux and deadman, test progression, troubleshooting |
| [docs/vla.md](docs/vla.md) | VLA design reference: schemas, LeRobot adapter, benchmarks, FP16/compile, arming state machine, receding horizon, telemetry protocol |
| [docs/teleop_collection.md](docs/teleop_collection.md) | Collection plan, ROS2 data path, recording rules, field-day checklist, dataset stages |
| [docs/datasets.md](docs/datasets.md) | Dataset strategy and registry rationale |
| [docs/navigation.md](docs/navigation.md), [docs/navigation_fallback_addendum.md](docs/navigation_fallback_addendum.md) | Target localization and navigation-decision design |
| [docs/devlog.md](docs/devlog.md) | **Historical** day-by-day development log: grounding baselines, VLA training investigations, and the lessons learned |
| [docs/repo_cleanup_report.md](docs/repo_cleanup_report.md) | Record of an earlier repo cleanup pass |
| [datasets/raw/README.md](datasets/raw/README.md) | Where to put manually downloaded RefCOCO/COCO files |
