# Seeing-Eye Rover — Robotic Assistance Models

- **Day 1:** dataset infrastructure (RefCOCO / RefCOCO+ / RefCOCOg loading,
  bounding-box utilities, inspection tooling).
- **Day 2:** a zero-shot open-vocabulary grounding baseline (image + referring
  expression → predicted box) using a pretrained Grounding DINO, plus an
  evaluation pipeline against RefCOCO ground truth. No fine-tuning yet.

Habitat, ROS, and a full navigation stack are still out of scope. LeRobot +
SmolVLA are now used for VLA pipeline validation only (Day 6.0/6.5, see
below) -- see `docs/vla.md` for what that does and doesn't mean yet.

## Current project state

- **Grounding pipeline implemented:** Grounding DINO zero-shot baseline, deterministic spatial/ordinal reranker, and live camera grounding.
- **Tracking implemented:** persistent target tracking (CSRT) with a verification/reacquisition state machine. Real-camera verdict still pending.
- **VLA software and training pipeline proven:** LeRobot dataset writing, SmolVLA training and offline evaluation run end to end, on legacy schema 1.0 data only.
- **Simulation is historical:** the toy simulator was used for software validation and has been removed. Its episodes and results remain on disk and are described in the Day 6 and "This week" sections, marked as historical.
- **Physical teleoperation is the primary data source.** Read-only ROS2 adapters now exist for rover cameras, raw ODrive telemetry, and Twist teleop commands, with one shared ROS2 bridge and a passive no-feedback motor sentinel. The remaining collection blockers are hardware-contract details (exact scalar message types, state/action conversion, safety limits), not missing ROS2 plumbing.
- **Schema 2.0 (current):** the action is `[left_wheel_velocity_mps, right_wheel_velocity_mps]` in m/s, positive = forward on both wheels. This is the canonical learned action. The observed rover command path currently uses body-space /cmd_vel Twist, so a verified adapter is still required between the learned wheel-m/s action and the physical controller; the VLA never commands torque, PWM, current, or ODrive turns/second directly. (An earlier design used motor torque here; superseded once the rover builder confirmed the control software works in wheel velocity -- see `docs/vla.md`.) **Schema 1.0 (legacy):** `[linear_velocity_mps, angular_velocity_radps]`, used only by the historical simulation-derived data. The two are never mixed in one training dataset.
- **Not yet done:** no promoted physical schema 2.0 VLA dataset or physical closed-loop SmolVLA result exists. The LeRobot writer, training path, and offline evaluator now support schema 2.0 wheel-velocity actions, but physical promotion is still blocked on the verified action/state conversion from the rover's raw ROS2 interfaces.

Sections titled "Day N" or "This week" are historical records of what was built and measured at that time. Their commands and numbers are kept as evidence, not as current instructions. For what to run now, see **Current commands** below.

## Current commands

Status tags: **[USABLE]** runs now. **[BLOCKED: hardware adapters]** needs real rover interfaces that are not implemented yet. **[BLOCKED: no data]** the code path works but no real episodes exist yet to run it on. **[LEGACY]** runs only on schema 1.0 data.

```bash
# Tests. Default run excludes GPU and hardware tests.                                  [USABLE]
python -m pytest
python -m pytest -m vla_integration      # real SmolVLA / GPU, slow                    [USABLE, GPU]
python -m pytest -m teleop_hardware      # needs a laptop webcam                       [USABLE, dev only]

# Physical teleop collection (one entry point)
python scripts/collect_rover_dataset.py --config configs/teleop_collection.yaml --preflight-only   # [BLOCKED: hardware adapters] exits 2 until configured
python scripts/collect_rover_dataset.py --config configs/teleop_collection.yaml                    # [BLOCKED: hardware adapters]

# Promotion: raw immutable session -> RoverEpisode schema 2.0 (wheel velocity mapping is implemented).
# Always writes alignment_report.json; promotes any episode whose raw command_fields
# include left/right_wheel_velocity_mps.
python scripts/promote_teleop_dataset.py --session datasets/raw/teleop/<session_id>     --output datasets/custom/vla/rover_episodes/<collection_name>                                   # [BLOCKED: no data]

# Dataset validation (add --teleop for physical-episode checks)
python scripts/validate_vla_dataset.py --path datasets/custom/vla/rover_episodes/<collection_name> --dataset --teleop   # [USABLE on promoted data]

# Split by whole episode, build the training-data manifest, run physical-only EDA
python scripts/create_vla_splits.py --episodes-dir <rover_episodes_dir> --output <splits.yaml>      # [USABLE]
python scripts/build_teleop_manifest.py --episodes-dir <rover_episodes_dir> --splits <splits.yaml> --output <manifest.csv>   # [USABLE; filters to source=="teleop"]
python scripts/run_physical_teleop_eda.py --episodes-dir <rover_episodes_dir> --splits <splits.yaml> --output outputs/eda/physical_teleop/<run>   # [USABLE; refuses non-teleop data]

# LeRobot dataset build (schema-consistent episodes only)
python scripts/build_vla_dataset.py --episodes-dir datasets/custom/vla/rover_episodes/<collection_name>     --repo-id rover/<collection_name> --output datasets/custom/vla/lerobot/<collection_name>        # [USABLE]

# SmolVLA training and offline evaluation -- still schema 1.0 only (TODO(VLA))
python scripts/train_rover_vla.py --dataset-root <lerobot_dir> --splits <splits.yaml>     --output outputs/vla/training/<run> --steps 2000 --batch-size 8 --seed 42                      # [LEGACY: velocity only]
python scripts/evaluate_rover_vla.py --checkpoint outputs/vla/training/<run>/checkpoint     --dataset-root <lerobot_dir> --splits <splits.yaml> --eval-split test --output outputs/vla/evaluation/<run>   # [LEGACY: velocity only]

# EDA (reads whatever schema is on disk; wheel-velocity plots appear only for schema 2.0 data)
python scripts/run_lesson6_eda.py --output outputs/eda/lesson6                                     # [USABLE]

# SmolVLA hardware benchmark (CPU/RAM/GPU/VRAM/latency; separates cached select_action() calls
# from real predict_action_chunk() inference -- see docs/vla.md "SmolVLA hardware benchmark")
python scripts/benchmark_smolvla_windows.py --checkpoint <checkpoint> --mode both     --iterations 500 --warmup 25 --output outputs/vla/benchmarks/<run_name>                   # [USABLE, GPU]

# Jetson Orin Nano counterpart (tegrastats, unified memory -- see docs/vla.md "SmolVLA Jetson benchmark")
python scripts/benchmark_smolvla_jetson.py --checkpoint <checkpoint> --mode both     --iterations 500 --warmup 25 --output outputs/vla/benchmarks/<run_name>                   # [USABLE on Jetson only]
```

The schema 2.0 software pipeline (save/load, validation, LeRobot writer, reload, one real
SmolVLA forward pass) is proven end to end against 5 `synthetic_fixture` episodes -- NOT
physical data -- in `tests/vla/fixtures/wheel_velocity_fixtures/`, exercised by `pytest -m
vla_integration`. See `docs/teleop_collection.md`.

Grounding commands are in the Day 2 and Day 3 sections below and are still current.

## Environment setup

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

pip install --upgrade pip
pip install -r requirements.txt
```

## Running tests

```bash
pytest
```

All tests run against small in-memory fixtures/mocks — no dataset download
is required to run the test suite.

## Dataset setup (RefCOCO / RefCOCO+ / RefCOCOg)

These datasets are not auto-downloadable and require manual acquisition:

1. Follow the instructions at https://github.com/lichengunc/refer to obtain
   the RefCOCO/RefCOCO+/RefCOCOg annotations (`instances.json` and
   `refs(<partition>).p` per dataset).
2. Download the COCO 2014 training images from https://cocodataset.org/#download.
3. Place the files under:

   ```
   datasets/raw/
   ├── coco/
   │   └── train2014/               # COCO 2014 training images
   └── refcoco/
       ├── refcoco/{instances.json, refs(unc).p}
       ├── refcoco+/{instances.json, refs(unc).p}
       └── refcocog/{instances.json, refs(umd).p}
   ```

`src/data/refcoco.py` parses this raw refer-toolkit format directly (pure
Python — no pycocotools, no TensorFlow Datasets, no conversion step). TFDS
ships an official `ref_coco` builder, but it requires `pycocotools` to
decode instance-segmentation masks for every referring expression — a