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

Collection tooling for real rover demonstrations now includes read-only ROS2
camera/ODrive/Twist hooks and an initial physical telemetry log has been captured,
but no promoted physical schema 2.0 RoverEpisode exists yet. Entry point:
`python scripts/collect_rover_dataset.py --config configs/teleop_collection.yaml`.
Physical episodes use schema 2.0, where the action is
`[left_wheel_velocity_mps, right_wheel_velocity_mps]` in m/s (positive = forward on both wheels). This is the canonical training
action; the current physical rover exposes body-space /cmd_vel Twist, so the
control adapter between the two remains a verified-hardware step rather than
an assumed direct pass-through. Simulation and fixture episodes stay on legacy schema 1.0
(`[linear_velocity_mps, angular_velocity_radps]`) and are never reinterpreted.
The LeRobot writer, SmolVLA training loop, and offline evaluator now support
both schema 1.0 and schema 2.0 explicitly from persisted dataset metadata;
schema 2.0 is covered by a real optimizer-step integration test. No physical
wheel-velocity training run has been started. Promotion is still blocked until
the observed ROS2 command/state streams can be converted into verified
`left_wheel_velocity_mps`/`right_wheel_velocity_mps` actions and the
canonical model state without guessing hardware geometry or localization. Full pilot plan and open hardware questions:
`docs/teleop_collection.md`.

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