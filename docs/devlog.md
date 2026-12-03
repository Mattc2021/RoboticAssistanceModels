# Seeing-Eye Rover — Development Log

> **This is the historical development log.** It used to be the top-level README and is kept
> verbatim as a record of what was built, measured, and decided over time. Its "Current
> project state" and "Current commands" sections below are **out of date**. For current
> setup, commands, and project status, see the top-level [README.md](../README.md).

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
- **VLA software and training pipeline proven:** LeRobot dataset writing, SmolVLA training and offline evaluation run end to end on schema 1.0 data, and now accept schema 2.0/3.0 generically from dataset metadata (no physical run yet -- see below).
- **Simulation is historical:** the toy simulator was used for software validation and has been removed. Its episodes and results remain on disk and are described in the Day 6 and "This week" sections, marked as historical.
- **Physical teleoperation is the primary data source.** Read-only ROS2 adapters exist for rover cameras, raw ODrive telemetry, and Twist teleop commands, with one shared ROS2 bridge and a passive no-feedback motor sentinel. Promotion to schema 3.0 is unblocked in code; remaining work is bench verification (camera encoding, whether an accepted-command topic exists) rather than a missing conversion.
- **Schema 3.0 (current physical rover contract):** first hardware integration showed the rover exposes raw per-wheel ODrive telemetry and a body-space Twist command (`/cmd_vel_joy`) -- not wheel velocity in m/s or localization. The action is `[linear_velocity_mps, angular_velocity_radps]` (`LegacyVelocityAction`, reused verbatim from schema 1.0 -- the same body-space Twist quantity), and the canonical state is `PhysicalRoverState` (six raw ODrive fields); the VLA never commands torque, PWM, ODrive turns/second, or wheel velocity in m/s. **Schema 2.0 (historical/experimental):** `[left_wheel_velocity_mps, right_wheel_velocity_mps]` -- no real ROS2 session has ever produced these fields, so it's kept only for fixtures/tests. **Schema 1.0 (historical/simulation):** `[linear_velocity_mps, angular_velocity_radps]`, used only by historical simulation-derived data. None of the three schemas are ever mixed in one training dataset. Full account: `docs/vla.md`'s "Schema 3.0" section.
- **Not yet done:** no promoted physical VLA dataset from a real rover session, and no physical closed-loop SmolVLA result exists yet. `scripts/run_physical_teleop_eda.py` has not been made schema-3.0-aware (still assumes schema 2.0's wheel-velocity action shape).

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

# Promotion: raw immutable session -> RoverEpisode, schema 3.0 by default (Twist action, raw
# ODrive state). Always writes alignment_report.json. Pass --schema-version 2.0 to promote
# historical wheel-velocity fixtures/sessions instead.
python scripts/promote_teleop_dataset.py --session datasets/raw/teleop/<session_id>     --output datasets/custom/vla/rover_episodes/<collection_name>                                   # [BLOCKED: no data]

# Dataset validation (add --teleop for physical-episode checks)
python scripts/validate_vla_dataset.py --path datasets/custom/vla/rover_episodes/<collection_name> --dataset --teleop   # [USABLE on promoted data]

# Split by whole episode, build the training-data manifest, run physical-only EDA
python scripts/create_vla_splits.py --episodes-dir <rover_episodes_dir> --output <splits.yaml>      # [USABLE]
python scripts/build_teleop_manifest.py --episodes-dir <rover_episodes_dir> --splits <splits.yaml> --output <manifest.csv>   # [USABLE; filters to source=="teleop"]
python scripts/run_physical_teleop_eda.py --episodes-dir <rover_episodes_dir> --splits <splits.yaml> --output outputs/eda/physical_teleop/<run>   # [USABLE; refuses non-teleop data]

# LeRobot dataset build (schema-consistent episodes only)
python scripts/build_vla_dataset.py --episodes-dir datasets/custom/vla/rover_episodes/<collection_name>     --repo-id rover/<collection_name> --output datasets/custom/vla/lerobot/<collection_name>        # [USABLE]

# SmolVLA training and offline evaluation -- schema-generic (reads schema_version/action_fields
# from the written LeRobot dataset's own metadata; accepts schema 1.0, 2.0, or 3.0)
python scripts/train_rover_vla.py --dataset-root <lerobot_dir> --splits <splits.yaml>     --output outputs/vla/training/<run> --steps 2000 --batch-size 8 --seed 42                      # [USABLE; no physical run yet]
python scripts/evaluate_rover_vla.py --checkpoint outputs/vla/training/<run>/checkpoint     --dataset-root <lerobot_dir> --splits <splits.yaml> --eval-split test --output outputs/vla/evaluation/<run>   # [USABLE; no physical run yet]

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
vla_integration`. Schema 3.0 has no equivalent GPU-proven fixture set yet; its software path is
covered by ordinary (non-GPU) unit/integration tests instead -- see `docs/teleop_collection.md`.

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
mandatory dependency (and a build-tooling headache on Windows) for a field
`GroundingSample` doesn't use, so it isn't used here.

If any of these files are missing, `scripts/inspect_refcoco.py` and
`data.refcoco.load_refcoco` print exactly which files are missing and
where they're expected, instead of crashing with a low-level stack trace.

## Running the inspection script

```bash
python scripts/inspect_refcoco.py --dataset refcoco --split train --num-samples 5
python scripts/inspect_refcoco.py --dataset refcoco --split train --num-samples 5 --save-images
```

This prints, for each sample: dataset name, split, image id, expression,
and bounding box, followed by summary statistics (sample count, unique
image count, and min/avg/max expression length). Statistics are also
written to `outputs/refcoco_stats.json`. With `--save-images`, annotated
copies of the sampled images (box + expression drawn on top) are saved to
`outputs/refcoco_samples/`.

## Folder locations

```
configs/
├── grounding.yaml         # reranker weights (Day 3) + reranker_v2/tracking settings (Day 3.75/4.75)
└── datasets.yaml          # Day 4.75: machine-readable dataset registry (see docs/datasets.md)
docs/
└── datasets.md            # Day 4.75: dataset rationale/strategy (companion to configs/datasets.yaml)
datasets/
├── raw/                  # manually-acquired source data (gitignored, see above)
├── processed/            # derived data (gitignored)
outputs/
├── refcoco_samples/, refcoco_stats.json    # Day 1 inspection output (gitignored)
└── grounding/                              # Day 2/3/3.5/3.75 grounding runs (gitignored)
    ├── samples/<image_id>.png              # scripts/run_grounding.py output
    └── <run_name>/                         # scripts/evaluate_grounding.py output
        ├── config.json
        ├── metrics.json
        ├── predictions.csv
        ├── comparison.csv                  # --reranker spatial or spatial_v2
        ├── regressions(_v2).csv, improvements.csv   # Day 3.5+ only, sorted by IoU delta
        ├── expression_breakdown.csv                 # Day 3.5+ only
        ├── oracle_recall.json, latency.json         # Day 3.5+ only
        ├── comparison_v2.csv, fixed_regressions.csv # Day 3.75 only, needs --compare-with-run
        ├── failure_analysis.csv            # Day 2, manual, after reviewing failures
        ├── analysis.md                     # Day 3+, manual, after reviewing the run
        ├── samples/                        # Day 2 (none) or Day 3 (spatial): good/medium/fail
        │                                   # or improved/regressed/unchanged
        └── visualizations/                 # Day 3.5+: improvements/, regressions/
├── live_grounding/                     # Day 4 live-camera sessions (gitignored, pre-tracking)
│   └── session_<timestamp>/
│       ├── session_log.csv             # one row per ok/fail judgment
│       ├── live_metrics.json           # scripts/summarize_live_session.py output
│       └── screenshots/<timestamp>/    # raw.jpg, annotated.jpg, info.json (S key)
└── live_tracking/                      # Day 4.75: live_grounding.py now writes here (gitignored)
    └── tracking_<timestamp>/
        ├── config.yaml, frames.csv, events.csv, failures.csv, summary.json
        ├── screenshots/<timestamp>/    # raw.jpg, annotated.jpg, info.json (S key)
        └── videos/session.mp4
scripts/                  # CLI entry points: live_grounding.py (Day 4.75, tracking-integrated),
│                         # summarize_live_session.py (Day 4), summarize_tracking_session.py (Day 4.75)
src/
├── data/                  # schemas, box utilities, RefCOCO loader
├── common/                # shared utilities (errors, etc.)
├── grounding/              # GroundingModel interface, Grounding DINO adapter,
│                           # expression_parser.py (v1 frozen + v2 additive),
│                           # spatial_reranker.py (frozen) + spatial_reranker_v2.py,
│                           # candidate_filter.py (Day 3.75), eval/viz
├── evaluation/             # grounding metrics (IoU, recall, oracle recall, etc.)
└── tracking/               # Day 4.75: base_tracker.py, opencv_tracker.py (CSRT),
                             # target_manager.py (state machine + TargetObservation), metrics.py
tests/                    # pytest suite
```

---

## Day 2 — Open-vocabulary grounding baseline

**Model:** [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) (tiny),
via the Hugging Face `transformers` port rather than the original repo —
the original requires compiling a custom CUDA extension, which is an
unnecessary build-tooling dependency for zero-shot inference.

**Checkpoint:** `IDEA-Research/grounding-dino-tiny` (downloaded automatically
from the Hugging Face Hub on first run and cached under `~/.cache/huggingface/`).

The model is never fine-tuned or trained today; this establishes the
zero-shot baseline that later fine-tuning work will be compared against.

### Design

`src/grounding/base.py` defines the interface the rest of the app depends
on:

```python
class GroundingModel(ABC):
    def predict(self, image: PIL.Image, text: str) -> list[GroundingPrediction]: ...
```

`GroundingDINOModel` (`src/grounding/grounding_dino.py`) is the only file
that knows about Grounding DINO specifically — swapping in OWL-ViT,
Florence, or a VLM later means adding one new adapter class, with no
changes to `inference.py`, `evaluate.py`, or the evaluation scripts.

### Installation

Same venv as Day 1, plus `transformers`/`accelerate` (already in
`requirements.txt`):

```bash
pip install -r requirements.txt
```

**GPU note:** `pip install torch` from plain PyPI installs a CPU-only
build. For CUDA, install the matching CUDA build from PyTorch's own index
first (pick the `cuXXX` tag matching your driver's CUDA version —
`nvidia-smi` shows it in the top-right):

```bash
pip install --index-url https://download.pytorch.org/whl/cu130 torch torchvision
```

`GroundingDINOModel` uses CUDA automatically when `torch.cuda.is_available()`
is true, and falls back to CPU otherwise; pass `--device cpu`/`--device cuda`
to force one.

### Inference command (single sample)

```bash
python scripts/run_grounding.py --dataset refcoco --split val --index 10
```

Loads RefCOCO sample #10 from the requested split, runs Grounding DINO on
its referring expression, prints the ground-truth box, every prediction
(box/score/IoU) and the best IoU, and saves an annotated image to
`outputs/grounding/samples/<image_id>.png`.

### Evaluation command (batch)

```bash
python scripts/evaluate_grounding.py --dataset refcoco --split val --limit 100
```

Options: `--dataset {refcoco,refcoco+,refcocog}`, `--split`, `--limit`,
`--device`, `--confidence-threshold`, `--seed` (controls the random subset
when `--limit` is smaller than the split), `--save-visualizations` /
`--no-save-visualizations` (default on), `--num-visualizations` (per
good/medium/fail bucket, default 5).

### Output format

Each run writes to `outputs/grounding/<run_name>/`:

- `config.json` — exact run configuration (dataset, split, seed, checkpoint, device, threshold).
- `metrics.json` — aggregate metrics: `mean_top1_iou`, `median_top1_iou`,
  `recall_at_50`, `recall_at_75`, `target_accuracy` (defined identically to
  `recall_at_50` in this single-target setting), `mean/median/p95_latency_ms`,
  `failed_detection_count`, `average_predictions_per_image`,
  `mean_false_positives_per_image`, `gpu_info`.
- `predictions.csv` — **one row per sample, including zero-detection
  failures** (they are never dropped): GT box, top prediction's box/score,
  top-1 IoU, best IoU (best of all predictions), latency, and
  `success_50`/`success_75` flags.
- `samples/` — annotated PNGs (GT in green, top-3 predictions in
  red/orange/yellow, header with expression + score/IoU per prediction),
  auto-selected by top-1 IoU: `good` (≥0.75), `medium` (0.25–0.75), `fail` (<0.25).
- `failure_analysis.csv` (written manually after reviewing a run's `fail`
  visualizations) — `image_id, expression, iou, failure_category, notes`.

### Zero-shot baseline results (100 samples each, val split, seed 0)

| Dataset   | Recall@0.5 | Recall@0.75 | Mean top-1 IoU | Failed detections | Mean latency |
|-----------|-----------:|------------:|---------------:|-------------------:|-------------:|
| RefCOCO   | 0.47       | 0.41        | 0.49           | 2/100               | ~145 ms      |
| RefCOCO+  | 0.52       | 0.44        | 0.52           | 4/100               | ~143 ms      |
| RefCOCOg  | 0.61       | 0.55        | 0.60           | 0/100               | ~145 ms      |

RefCOCOg's longer, more descriptive expressions score highest; RefCOCO/RefCOCO+
score lower because ReferItGame-style expressions lean heavily on spatial/ordinal
language ("bottom right", "2nd from right") that a vision-language matching
model like Grounding DINO has no mechanism to resolve. These numbers aren't
directly comparable across datasets — see the failure analysis below — the
point of this experiment is only to confirm the pretrained model can do the
right *kind* of grounding at all, which it clearly can (RefCOCOg Recall@0.5
of 0.61 zero-shot, no rover-specific data).

Full run artifacts (predictions.csv, metrics.json, visualizations) live under
`outputs/grounding/` (gitignored; rerun the commands above to regenerate).

### Known limitations

- **Spatial/ordinal language.** By far the dominant failure mode (see
  `failure_analysis.csv`): expressions like "bottom right woman", "2nd duck
  from right", or "middle cat" are semantically matched to the right
  *category* of object but the wrong *instance*, because Grounding DINO
  matches text to image regions holistically and has no explicit spatial or
  counting reasoning. One case (`motorcycle on left`) shows this precisely:
  the correct box was in the prediction set (best_iou=0.98) but tied in
  confidence with the wrong one and ranked second.
- **Degenerate expressions.** A few RefCOCO annotations are non-descriptive
  ("yep", "right") with no object noun; zero detections is the *correct*
  response here, not a model failure, but it's indistinguishable from a real
  failure in the aggregate `failed_detection_count` metric.
- **Loose box extent.** Several "medium" IoU cases have the right object but
  an oversized box (e.g. including a laptop/torso along with a person).
- **No fine-tuning yet.** These are zero-shot numbers; no rover-specific or
  RefCOCO-specific training has been done, by design (Day 2 scope).
- **CPU inference is much slower** (not benchmarked here); expect this to be
  the bottleneck for any real-time on-rover use without a GPU.

---

## Day 3 — Spatial/ordinal reranker

Day 2's dominant failure mode was **wrong instance, right category**:
expressions like "bottom right woman" or "2nd duck from right" get matched
to the right kind of object, but Grounding DINO has no spatial or counting
reasoning to pick the *correct one* among several. Day 3 adds a small,
deterministic reranker on top of Grounding DINO's own candidates to address
exactly that — no fine-tuning, no LLM, no new model.

**Design:** `src/grounding/expression_parser.py` extracts spatial
(left/right/top/bottom/center) and ordinal ("2nd from right") constraints
from an expression using a fixed regex vocabulary — expressions outside it
come back `supported=False`. `src/grounding/spatial_reranker.py` scores
each of Grounding DINO's *already-detected, already-thresholded* candidates
geometrically (normalized box center vs. image size) and combines that with
the detector's own confidence:

```
final_score = confidence_weight * detector_confidence + spatial_weight * spatial_score
```

Ordinal expressions instead sort candidates left-to-right/right-to-left and
pick the Nth directly (falling back to the original ranking, and recording
`ordinal_unresolvable`, if fewer candidates exist than requested — never
crashing). Unsupported expressions, single-candidate cases, and a disabled
reranker are all no-ops that reproduce Grounding DINO's own ranking exactly
— this is regression-tested.

**Weights** live in `configs/grounding.yaml` (`confidence_weight: 0.4`,
`spatial_weight: 0.6` by default) and can be overridden per-run with
`--confidence-weight`/`--spatial-weight`.

### Running the comparison

```bash
python scripts/evaluate_grounding.py --dataset refcoco --split val \
  --reranker spatial \
  --same-samples-from outputs/grounding/refcoco_val_n100_20260909_213002/predictions.csv
```

`--same-samples-from` re-evaluates exactly the (image_id, expression) pairs
from a prior run's `predictions.csv`, so the reranker and the Day 2 baseline
are compared on identical examples, identical checkpoint, identical
threshold — the only variable is candidate selection. `--reranker none`
(the default) reproduces the Day 2 script exactly, unchanged.

A reranker run additionally writes:
- `comparison.csv` — one row per sample: baseline vs. reranked box/IoU, the
  parsed constraints, and a per-sample `result` of `IMPROVED`/`HURT`/`UNCHANGED`.
- extra `metrics.json` fields: `reranker_applied_count`,
  `spatial_/ordinal_/ambiguous_expression_count`,
  `reranker_improved_/hurt_/unchanged_count`,
  `mean_iou_improvement_when_applied`, `spatial_only_recall_at_50_*`,
  `ordinal_only_recall_at_50_*`, `baseline_/reranked_recall_at_*`,
  `baseline_/reranked_wrong_instance_failure_count`.
- `samples/` visualizations bucketed by `improved`/`regressed`/`unchanged`
  (GT in green, baseline pick in red, reranked pick in cyan) instead of Day
  2's absolute good/medium/fail buckets.
- `analysis.md` (written manually after reviewing the comparison) with the
  full interpretation.

### Result (same 100 RefCOCO val samples as the Day 2 baseline)

| Metric | Baseline | Reranker | Delta |
|---|---:|---:|---:|
| Recall@0.5 | 0.47 | 0.61 | **+0.14** |
| Recall@0.75 | 0.41 | 0.55 | **+0.14** |
| Mean top-1 IoU | 0.490 | 0.613 | **+0.123** |
| Spatial-only Recall@0.5 (n=50) | 0.34 | 0.62 | **+0.28** |
| Ordinal-only Recall@0.5 (n=2) | 0.50 | 0.50 | 0.00 |
| Wrong-instance failures | 19 | 5 | **-14** |

Reranking changed the top-1 pick on 15/100 samples — **all 15 improved,
zero regressed**. The motivating motorcycle-style case is fixed directly:
*"motorcycle on left"* went from IoU 0.00 (wrong motorcycle, tied
confidence) to IoU 0.98 (correct one, same underlying detections). Full
writeup: `outputs/grounding/refcoco_val_n100_spatial_reranker_20260911_015615/analysis.md`
(gitignored; rerun the command above to regenerate).

**Caveats:** only 100 samples and only 15 actually reranked — "zero
regressions" is encouraging, not a guarantee at scale; the full val split
should be run before relying on this in a larger pipeline. Ordinal
reasoning has only 2 samples to judge from here and remains untested at
scale. A few remaining failures are outside this feature's scope entirely
(reading text like "N177XY plane", attribute judgments like "bare legs",
or vocabulary gaps like "topmost" not being in the supported word list) —
see `analysis.md` for the full breakdown.

---

## Day 3.5 — Full RefCOCO validation benchmark

The 100-sample Day 3 result (zero regressions) was flagged as encouraging
but not a guarantee at scale. Day 3.5 validates the exact same frozen
configuration (checkpoint, threshold, `confidence_weight=0.4`,
`spatial_weight=0.6`, unmodified expression parser/reranker) against the
**entire RefCOCO val split — all 10,834 expressions**, not a subsample.

```bash
python scripts/evaluate_grounding.py --dataset refcoco --split val --reranker spatial
```

Omitting `--limit` evaluates the full split (a ~25-30 min run on a modern
GPU; a `tqdm` progress bar tracks it). This produces the same files as a
Day 3 run, plus, only for `--reranker spatial`: `regressions.csv` /
`improvements.csv` (per-sample, sorted by IoU delta), `expression_breakdown.csv`
(STANDARD/SPATIAL/ORDINAL/AMBIGUOUS/UNSUPPORTED), `oracle_recall.json`
(Recall@1/3/5 using the detector's own top-k, independent of reranking —
separates candidate-generation failures from candidate-ranking failures),
`latency.json` (model inference vs. reranking time, isolated), and
`metrics.json` gains `spatial_subset`/`ordinal_subset` breakdowns plus
`regression_rate`/`improvement_rate`. Visualizations go to
`visualizations/improvements/` (top 20) and `visualizations/regressions/`
(up to 50, worst first) instead of Day 3's flat `samples/`.

### Result — all 10,834 samples

| Metric | Baseline | Reranker | Delta |
|---|---:|---:|---:|
| Recall@0.5 | 0.502 | 0.590 | **+0.088** |
| Recall@0.75 | 0.446 | 0.528 | **+0.082** |
| Mean top-1 IoU | 0.503 | 0.580 | **+0.078** |
| Spatial-only Recall@0.5 (n≈5,700) | 0.410 | 0.574 | **+0.164** |
| Ordinal-only Recall@0.5 (n=267) | 0.180 | 0.180 | **0.000 (net wash)** |
| Wrong-instance failures | 1,631 | 682 | **-949 (-58%)** |
| Oracle Recall@1 / @3 / @5 | 0.502 / 0.649 / 0.652 | — | — |

Reranking changed the top-1 pick on 1,384/10,834 samples (12.8%): **1,199
improved, 126 hurt (9.1% regression rate), 59 unchanged**. Full writeup:
`outputs/grounding/refcoco_val_full_spatial_reranker_20260911_021347/analysis.md`
(gitignored; rerun the command above to regenerate).

**The 100-sample result held up directionally but the "zero regressions"
finding did not** — regression rate is 9.1%, above the ~5% target. Manual
review of the worst regressions (with saved visualizations) found four
concrete, fixable root causes, not a fundamental flaw:

1. **No category/attribute consistency check** — a candidate is reordered by
   geometry alone even if it's a completely wrong object. *"the goat on the
   right"*: Grounding DINO's own low-confidence dog detection wins for
   being further right (IoU 0.96 → 0.00). This also explains why ordinal
   reasoning nets to zero: *"woman in white, 2nd from right"* counts a
   person not wearing white because nothing filters candidates against the
   full expression before counting positions.
2. **Box-quality-blind geometry** — a small sub-region box (e.g. just a
   beard) can be centered further in the requested direction than the
   correct full-object box and wins purely on center position (IoU 0.99 → 0.02).
3. **"Center"/"middle" uses the photo's absolute center**, not the
   candidate cluster's center — wrong reference frame for how people
   actually use "middle X" (IoU 0.96 → 0.04 on *"middle fruit"*).
4. **Vocabulary gaps drop half a constraint silently** — "rt" isn't
   recognized as "right", so *"tan cake at upper rt"* only parses
   `vertical=top` and loses the disambiguating direction.

These line up exactly with the per-direction regression rates: **right
(5.0%) and left (7.7%)** are clean; **top (27.4%) and center (17.0%)**
concentrate causes #3/#4. Oracle Recall@5 (0.652) vs. Oracle@1 (0.502)
shows the reranker recovers ~59% of available ranking-only headroom, and
that **~85% of all remaining error is a candidate-*generation* ceiling**
(the correct box isn't in the detector's top 5 at all) rather than a
ranking problem — not fixable by any reranker, deterministic or learned.

**Recommendation:** enable for left/right/bottom/combined constraints now
(5-11% regression rate among changed samples, strongly net positive); hold
off on ordinal reasoning (net zero benefit) and reconsider center-constraint
handling until a category/attribute consistency filter and a cluster-relative
"center" are added. None of the four root causes require a heavier
model/VLM — they're cheap, deterministic fixes. Full reasoning, including
answers to all ten required analysis questions, is in `analysis.md`.

---

## Day 3.75 — Reranker robustness pass (v2)

Implements the four fixes Day 3.5 identified, without touching the frozen
Day 3/3.5 code path (`spatial_reranker.py`, `expression_parser.py`'s
`parse_expression`/`SpatialConstraints`/`classify_expression` are untouched
and stay byte-for-byte reproducible) — all v2 logic is additive, in new
files/functions.

**What's new:**
- `src/grounding/candidate_filter.py` — rejects candidates whose label
  isn't plausibly consistent with the expression's target noun (with a
  small person-synonym group), and suppresses small sub-region boxes
  heavily contained within a larger, similarly-labeled candidate. Both
  fall back to the original candidate list rather than ever return empty.
- `src/grounding/expression_parser.py` gains (additively) `parse_expression_v2`
  (adds lt/rt/lhs/rhs/topmost/lowermost/centre to the vocabulary),
  `extract_target_noun`/`extract_color_terms`/`extract_clothing_terms`,
  and `classify_parse_confidence` (FULL/PARTIAL/NONE — a safety net for
  vocabulary gaps not yet covered).
- `src/grounding/spatial_reranker_v2.py` — `rerank_v2`/`SpatialRerankerV2`:
  candidate filtering → sub-region suppression → cluster-relative "center"
  (centroid of the candidate cluster, not the image's absolute (0.5, 0.5))
  → a minimum override margin (0.05 default) before replacing the
  detector's own top-1 → ordinal reranking gated off by default (still
  parsed, for analysis, just not acted on).
- Confidence/spatial weights (0.4/0.6) are unchanged from Day 3 — this is a
  decision-logic change, not a weight-tuning change.

```bash
python scripts/evaluate_grounding.py --dataset refcoco --split val --reranker spatial_v2 \
  --compare-with-run outputs/grounding/refcoco_val_full_spatial_reranker_20260911_021347
```

`--reranker spatial_v2` produces the same files as `spatial` (Day 3), plus
(only when `--compare-with-run <prior run dir>` is given) `comparison_v2.csv`
(baseline/prior-run/this-run three-way per-sample comparison) and
`fixed_regressions.csv` (prior-run regressions no longer regressing here,
with a best-guess `fix_category`). v2-specific knobs: `--min-override-margin`,
`--ordinal-reranking-enabled`, `--center-mode {cluster_2d,horizontal_cluster}`,
`--enable-candidate-filter`/`--enable-subregion-suppression` (all
`--no-*` negatable), defaulting from `configs/grounding.yaml`'s
`grounding.reranker_v2` section.

### Result — all 10,834 samples, vs. the Day 3.5 baseline

| Metric | A: Baseline | B: Day 3.5 | C: Day 3.75 |
|---|---:|---:|---:|
| Recall@0.5 | 0.502 | 0.590 | 0.580 |
| Recall@0.75 | 0.446 | 0.528 | 0.519 |
| Wrong-instance failures | 1,631 | 682 | 785 |
| Reranker hurt count | — | 126 | **15** |
| **Regression rate** | — | **9.1%** | **1.5%** |
| Improvement rate | — | 86.6% | 95.0% |

**Regression rate fell 83% in relative terms (9.1% → 1.5%), clearing the
<5% target, while keeping ~90% of the Recall@0.5 gain** (0.078 of 0.088
points over raw Grounding DINO). Of Day 3.5's 126 regressions, 113 (89.7%)
are no longer regressions. Best-guess attribution of those fixes: semantic
filtering (50), override margin (34), sub-region suppression (20),
cluster-relative center (9). Full writeup:
`outputs/grounding/refcoco_val_full_spatial_reranker_v2_20260911_032810/analysis.md`
(gitignored; rerun the command above to regenerate).

**Two things worth knowing before trusting this further:**
- **Semantic filtering only works when Grounding DINO's phrase grounding
  actually produces distinguishable per-candidate labels** — true for
  compound expressions ("girl in middle with blonde hair") but not for
  bare-noun single-phrase expressions, where every returned candidate
  echoes the same single input span as its label (verified directly:
  three candidates for *"the goat on the right"* all come back labeled
  `"the goat"`, including the actual dog). That case is unchanged from
  Day 3.5 (still -0.964 IoU) and needs a decomposed-prompt query
  (`"goat. dog."`) to fix properly, not filtering on the label text alone.
- **Cluster-relative center introduced 2 new regressions** (both "center"
  expressions, 0 in Day 3.5): the cluster centroid is a plain mean over all
  candidates, so when wrong candidates outnumber the correct one on one
  side, the mean gets pulled toward them (verified on *"middle long black
  controller"* among 6 remotes — 2 wrong candidates on the left pull the
  centroid away from the correct 4th remote). A median-based centroid
  would likely be more robust; net effect for center expressions is still
  strongly positive (28 improved vs. 2 regressed, down from 18 regressed
  in Day 3.5).

**Recommendation:** ship this configuration (ordinal off; filtering,
suppression, cluster-center, margin all on) — it's safe enough for the live
demo per the decision rule (regression rate near/below 5%, accuracy close
to Day 3.5, every remaining failure mode understood with a specific next
fix, reranker compute still negligible ~0.09ms). Next most valuable
information is the real camera distribution, not further offline RefCOCO
tuning.

---

## Day 4 — Live camera grounding

Moves the exact same Day 3.75 pipeline (Grounding DINO + `SpatialRerankerV2`,
imported and called directly — not reimplemented) onto a live webcam feed.
Type a prompt, see the target highlighted continuously; change the prompt
without restarting or reloading the model.

```bash
python scripts/live_grounding.py --camera 0
python scripts/live_grounding.py --camera 0 --prompt "red backpack"
```

**Controls** — typed text goes to the terminal (so it doesn't fight the
video window for keyboard focus), single-key toggles go to the video window:

| Terminal (type + Enter) | | Video window (key) | |
|---|---|---|---|
| *(any other text)* | sets the new prompt | `s` | save a screenshot (raw + annotated + JSON) |
| `ok [n]` | log the current target as correct (`n` = optional competing-object count) | `d` | toggle the all-candidates debug overlay |
| `fail <category> [n]` | log it wrong — category one of `NO_DETECTION`, `WRONG_CATEGORY`, `WRONG_INSTANCE`, `BAD_BOX`, `SPATIAL_FAILURE`, `ATTRIBUTE_FAILURE`, `FLICKER`, `OTHER` | `q` / `ESC` | quit |
| `quit` / `exit` | stop | | |

Every `ok`/`fail` judgment (not every frame — a "command," matching the
spec) is appended to `outputs/live_grounding/session_<timestamp>/session_log.csv`;
summarize a session with:

```bash
python scripts/summarize_live_session.py outputs/live_grounding/session_<timestamp>
```

which computes and writes `live_metrics.json`: overall/single-object/multi-
instance/spatial-command success rates, failed-detection rate, wrong-
instance rate, median/P95 latency, effective FPS, and a failure-category
breakdown.

**Frame strategy**: a background thread continuously reads the camera into
a single latest-frame slot (no queue) — the main loop always processes
whatever is newest, so a 30 FPS camera feeding a ~7 FPS model never
backs up a growing queue of stale frames, per the live/robotics
frame-freshness requirement.

**Defaults match the frozen Day 3.75 configuration** exactly: `grounding-dino-tiny`,
confidence threshold 0.3, `confidence_weight=0.4`, `spatial_weight=0.6`,
`min_override_margin=0.05`, ordinal reranking off, candidate filtering +
sub-region suppression + cluster-relative center all on. All are CLI-overridable
(`--confidence-weight`, `--min-override-margin`, `--ordinal-reranking-enabled`,
`--center-mode`, etc.) — see `python scripts/live_grounding.py --help`.

**Other flags**: `--width`/`--height`/`--fps` (requested, not hard-coded —
actual achieved values are printed at startup since they're camera-dependent),
`--debug-candidates` (start with the debug overlay on), `--no-display`
(headless — no cv2 window; for a machine with no GUI, e.g. eventually the
rover itself), `--max-frames N` (auto-exit after N inference cycles —
used for automated testing; also useful for a scripted/headless run).

### Day 4 questions

Answerable only after that real session (see `outputs/live_grounding/session_<timestamp>/live_metrics.json`
plus a look at the saved screenshots and failure log):
does Grounding DINO generalize from RefCOCO to your physical environment;
does the reranker still help on real images; is latency acceptable for
search/navigation; which real objects are consistently difficult; do
detections flicker frame-to-frame (and is tracking needed); are color
attributes reliable; is the model ready for the rover camera; and what's
a detector failure vs. a reranker failure. Record the answers here or in
a session-specific `analysis.md` once you've run it.

**Update:** a real 5-command session now exists
(`outputs/live_grounding/session_20260914_001821/`, not committed) —
"silver coin", "blue scissors" (correctly picked over a second, white pair
of scissors in the same frame), "water bottle", "green water bottle",
"plaque", all marked SUCCESS. Latency (148-183ms inference) matched the
RefCOCO benchmark closely, color-attribute discrimination worked on a real
multi-instance case, and object categories well outside COCO's 80 classes
(a coin, a plaque) were still found. This is a genuinely encouraging early
signal, not the full 50-100 command evaluation the spec calls for — n=5,
one room, informal. Still open: the full test matrix, flicker/tracking
need, and systematic failure characterization.

---

## Day 4.75 — Persistent target tracking + dataset registry

Extends the live pipeline so a selected target can be acquired once,
tracked across frames without rerunning Grounding DINO every frame,
detected as lost, and reacquired — instead of Day 4's independent
per-frame inference. Also adds a project-wide dataset registry.

### Tracking architecture

```
prompt → Grounding DINO → Day 3.75 reranker → tracker (CSRT) → target
                ↑                                    │
                └──────── periodic verification ──────┘
                              (every ~500ms)
```

- `src/tracking/base_tracker.py` — a `TargetTracker` interface
  (`initialize`/`update`/`reset`/`active`) so the app never depends on one
  tracker implementation.
- `src/tracking/opencv_tracker.py` — `OpenCVCSRTTracker`, the spec's
  preferred starting point (accuracy/robustness over raw FPS; tracker
  comparison is explicitly out of scope for this pass). Requires
  `opencv-contrib-python`, not plain `opencv-python` — CSRT/KCF live in the
  contrib module.
- `src/tracking/target_manager.py` — the state machine: `NO_TARGET →
  ACQUIRING → TRACKING ⇄ VERIFYING → LOST → REACQUIRING`. Grounding DINO
  only runs on acquisition, periodic verification (re-seeding the tracker
  with a fresh box to correct drift when a candidate is IoU-consistent with
  where the tracker thinks the target is), and reacquisition after loss —
  not every frame. A new prompt always resets the tracker and starts a
  fresh `target_id`; reacquisition after temporary loss keeps the *same*
  `target_id`. `TargetObservation` is the stable perception→navigation
  contract (with `depth_m`/`position_*_xyz` fields reserved, unused, for
  the future RGB-D stage); `StepInfo` carries the extra per-frame
  diagnostics (latencies, verification/reacquisition flags, jitter,
  identity-switch) for logging without bloating that contract.
- `src/tracking/metrics.py` — frame-to-frame bbox jitter (normalized center
  displacement) and identity-switch detection (a discontinuous jump: low
  IoU *and* large displacement between consecutive observations of the
  same `target_id`).

**Verified without physical hardware**: 21 tests directly exercise the
state machine with a scripted fake detector and fake tracker (acquisition
success/failure, tracking continuing without DINO within the verification
interval, verification confirming and re-seeding the tracker, verification
mismatches falling back to the tracker then eventually declaring the
target lost, repeated tracker failure → LOST, reacquisition preserving
`target_id`, prompt changes resetting everything, degenerate/tiny boxes
correctly rejected) plus 5 tests against the real CSRT tracker (init,
follow a moving synthetic object, reset). This class of logic is exactly
what's hardest to debug live, so it's covered here rather than only in
front of a camera. One real bug this caught: CSRT's `init()` requires
integer pixel coordinates, not floats — would have crashed the instant
tracking was actually exercised.

### Running it

```bash
python scripts/live_grounding.py --camera 0 --prompt "green water bottle"
python scripts/summarize_tracking_session.py outputs/live_tracking/tracking_<timestamp>
```

Same terminal/window controls as Day 4 (type a new prompt or `ok`/`fail
<category>` in the terminal; `s`/`d`/`q` in the video window). Tracking
config (`--tracking-enabled`, `--semantic-verification-interval-ms`,
`--max-failed-updates`, `--verification-iou-threshold`,
`--min-valid-box-size`) defaults from `configs/grounding.yaml`'s new
`tracking:` section (500ms verification interval, 3 failed updates before
declaring loss — matching the spec's defaults, not tuned).

Each session now writes a richer directory:

```
outputs/live_tracking/tracking_<timestamp>/
├── config.yaml          # exact run configuration
├── frames.csv           # one row per frame: state, bbox, source, latencies,
│                         # verification/reacquisition flags, jitter, identity_switch
├── events.csv           # state transitions, identity switches, prompt changes
├── failures.csv         # manual ok/fail judgments (same convention as Day 4)
├── summary.json          # scripts/summarize_tracking_session.py output
├── screenshots/<ts>/     # raw.jpg, annotated.jpg, info.json (S key)
└── videos/session.mp4    # annotated video of the whole session
```

`summarize_tracking_session.py` computes: acquisition success/latency/
failed-detection rate, target retention rate, lost-target rate (per
acquisition), identity-switch rate, mean track duration, tracker FPS/
latency, reacquisition success rate/timing/DINO-calls-required, bbox
jitter (mean/P95), center-coordinate variance, and DINO/tracker/
effective-update compute figures (calls-per-sec, P50/P95 latency, FPS) —
14 tests verify each computation against constructed data.

### What's real vs. what still needs a physical session

Same limitation as Day 4: no physical camera scene exists in this
environment (blank feed). Verified: model loads, camera opens, the full
acquire→track→verify→reacquire pipeline runs against the real (blank) feed
via `--max-frames`/`--no-display`, `frames.csv`/`events.csv`/`config.yaml`/
video all write correctly, and the summarizer produces plausible output
end-to-end. **What hasn't happened**: the spec's 100-200 sequence
real-world test matrix (single/multi-object, same-category duplicates,
spatial/attribute language, camera movement, occlusion, target movement) —
that needs your camera, your objects, and a person running the session,
same as Day 4. Unlike Day 4, though, there's now a real (if small) data
point in hand: the 5-command session found in `outputs/live_grounding/`
(see the Day 4 section above) — informal and pre-tracking, but genuine
real-world evidence the underlying grounding pipeline works before the
tracker was even added.

### Dataset registry

`configs/datasets.yaml` (machine-readable: name/status/license/paths/tasks
per dataset) and `docs/datasets.md` (the rationale — why each exists, how
they relate, known gaps) now track every dataset planned or in use across
the whole project, not just what's been touched so far: RefCOCO family,
the two custom live-session datasets, COCO 2014, and the not-yet-started
REVERIE/HM3D/Habitat/LeRobot/physical-rover-demonstration datasets for
later phases. Two gaps worth knowing about, documented in `docs/datasets.md`
rather than silently glossed over: there's no promotion pipeline from a raw
session directory into a curated `datasets/custom/` set yet, and no
aggregation pipeline pulling failures from Day 2/3.5/3.75/live-session logs
into the planned hard-negative dataset.

### Explicitly not done (per spec)

Depth, 3D localization, ROS, Nav2, speech recognition, motor control,
SLAM, VLA, TensorRT/Jetson optimization, multi-object tracking. Those are
separate milestones; Day 4.75's only job was proving persistent
single-target tracking works without requiring semantic inference on every
frame.

## Day 5 — Dataset promotion, hard-negative aggregation, and validation

Builds the data infrastructure layer that turns Day 2–4.75's raw experiment
outputs into curated, versioned datasets — **without touching any of the
Day 4/4.75 perception code that produces those outputs.** `src/tracking/`,
`src/grounding/`, and `scripts/live_grounding.py`'s core pipeline are
untouched; Day 5 only reads their output files (`frames.csv`, `events.csv`,
`session_log.csv`, `failures.csv`, `config.yaml`) and may import their
already-stable functions read-only (e.g. `extract_target_noun`). This is
purely the data foundation layer — no new model, no fine-tuning.

### Promotion

```bash
python scripts/promote_session.py --session outputs/live_grounding/session_<ts> \
    --dataset grounding --output datasets/custom/grounding [--dry-run] [--media-mode reference|copy]
python scripts/promote_session.py --session outputs/live_tracking/tracking_<ts> \
    --dataset tracking --output datasets/custom/tracking
```

- `src/data/schemas.py` gains `DATASET_SCHEMA_VERSION` and three new
  record types (`GroundingSampleRecord`, `TrackingSequenceRecord`,
  `TrackingFrameRecord`) — added alongside the existing Day 1
  `GroundingSample`, which is untouched.
- `src/data/promotion.py` does the actual conversion. Raw `outputs/`
  session directories are treated as **immutable** — promotion only reads
  from them, never writes into them. Every ID is **deterministic**
  (`make_stable_id`: a truncated SHA256 of the record's identifying
  fields), not a random UUID — re-running promotion on the same session
  produces the exact same IDs, which is what makes promotion **idempotent**:
  run it twice on the same session and the second run reports 0 new
  records, not duplicates.
- **Never silently repairs invalid data.** A malformed bounding box (e.g.
  `x2 < x1`) is reported as a warning and written with that field empty —
  never coordinate-swapped, clamped, or guessed. Missing required source
  files (`frames.csv` for tracking, `session_log.csv` for grounding) fail
  promotion outright.
- `--dry-run` reports exactly what would be written without writing
  anything. `--media-mode reference` (default) stores a cheap
  `path#frame_index=N` pointer into the source video; `--media-mode copy`
  extracts the actual frame via OpenCV, falling back to a warning (not a
  crash) if extraction fails.

### Hard-negative aggregation

```bash
python scripts/aggregate_failures.py --outputs outputs/ --output datasets/custom/hard_negatives
```

`src/data/hard_negatives.py` scans every known failure-log format across
every stage (Day 2's `failure_analysis.csv`, Day 3.5/3.75's
`regressions(_v2).csv`, Day 4's `session_log.csv` FAILURE rows, Day 4.75's
`failures.csv`) and canonicalizes each stage's own failure vocabulary into
one shared taxonomy (`NO_DETECTION`, `WRONG_INSTANCE`, `WRONG_CATEGORY`,
`SPATIAL_FAILURE`, `ATTRIBUTE_FAILURE`, `ORDINAL_FAILURE`, `BAD_BOX`,
`PARTIAL_PARSE`, `TRACKING_LOSS`, `IDENTITY_SWITCH`,
`REACQUISITION_FAILURE`, `UNKNOWN`) while preserving the original label.
The same underlying failure independently observed by more than one stage
merges into **one** canonical record with a multi-stage `observed_in`
provenance tuple, instead of double-counting.

**Real bug found while validating this against real data**: the first
implementation matched failure labels by exact string only, which
classified 100% of real records as `UNKNOWN` — Day 2's `failure_category`
column holds short lowercase phrases ("spatial-relation confusion") while
Day 3.5/3.75's `failure_reason` holds full sentences ("incorrect category
filtering: a spurious off-category detection..."), and neither matched an
exact-match dict. Fixed with a two-tier matcher: an exact-match fast path
for already-canonical short labels, plus an ordered substring/keyword match
against lowercased free text for everything else.

**Real run against this repo's actual `outputs/`**: 145 hard negatives, 13
of them merged from more than one stage (including the exact "the goat on
the right" / image 391229 case from the Day 3.5 analysis, now one record
with `observed_in=[day_3_5, day_3_75]`). 118/145 canonicalize to `UNKNOWN`
— confirmed correct, not a bug: most of Day 3.5's 126 regression rows were
never manually root-caused with a `failure_reason` in the first place.

### Validation

```bash
python scripts/validate_data.py --path datasets/custom/grounding --type grounding [--summary]
python scripts/validate_data.py --status   # registry-wide status table
```

`src/data/validation.py` checks: malformed bounding boxes, missing media
files, duplicate IDs (WARNING if the duplicate rows are identical, ERROR if
they conflict), and tracking-sequence continuity — a target temporarily
going out of view mid-sequence is allowed, but a `target_id` change, a
prompt change, or a non-monotonic timestamp within one sequence is an
ERROR. **The registry's `status` field is never hand-edited to
`VALIDATED`** — only a clean `validate_data.py` run determines that.

### Splitting

`src/data/splitting.py` assigns whole **group-key values**
(`sequence_id`/`session_id`/`environment_id`/`object_instance_id`/
`sample_id`) to a split via a deterministic SHA256-based hash fraction —
never a per-record coin flip. Every record sharing a group key lands in
the same split, so frames from one tracking sequence can never be split
across train/val/test.

### Verification

Everything was exercised end-to-end against a synthetic fixture
(`tests/fixtures/live_tracking/nominal/` — acquisition, tracking, temporary
loss, reacquisition, an identity switch; fixtures are for software
verification only, never fabricated experimental results) and, separately,
against this repo's own real `outputs/` data for the grounding and
hard-negative pipelines. The one real grounding session
(`outputs/live_grounding/session_20260914_001821/`) is now promoted into
`datasets/custom/grounding/` and passes validation with 0 errors/warnings.
52 new tests (`tests/data/test_stable_ids.py`, `test_promotion.py`,
`test_validation.py`, `test_hard_negatives.py`, `test_splitting.py`) — 232
total, zero regressions to the existing 180.

`datasets/custom/` is gitignored, same as `outputs/` — it's a generated,
reproducible artifact of running the promotion/aggregation scripts against
`outputs/`, not something to check in.

### Explicitly not done (per spec)

Fine-tuning, Habitat, HM3D, LeRobot, SmolVLA, ROS, Nav2, depth/3D
localization, Jetson optimization, multi-object tracking. Day 5's only job
was the data foundation — real training work starts Day 6.

### Remaining gap

Zero real tracking sequences exist to promote, since the Day 4.75 physical
test scene still hasn't been run (see the Day 4.75 section above) — the
tracking promotion/validation path is verified in software only, against
the synthetic fixture, until that session happens.

## Day 6.0 + 6.5 — VLA pipeline validation and the rover data contract

Two things built together, deliberately kept independent: does the
external LeRobot + SmolVLA stack actually work in this environment (Day
6.0), and what does our own rover-specific data contract look like,
independent of that stack (Day 6.5). Full writeup: `docs/vla.md`.
`src/grounding/`, `src/tracking/`, and `scripts/live_grounding.py` are
untouched — Day 6 code lives entirely under `src/vla/`.

### Day 6.0: proving the external stack

```bash
python scripts/vla_smoke_test.py --preflight
python scripts/vla_smoke_test.py --run
python scripts/vla_smoke_test.py --checkpoint outputs/vla/smoke_tests/<run>/checkpoint --inference-only
```

`lerobot==0.4.4` with the `smolvla` extra, pinned in `requirements.txt`.
Real run against `lerobot/smolvla_base` (450,046,176 params, 99,880,992
trainable) and the reference dataset `lerobot/svla_so100_pickplace` (50
episodes, 19,631 frames — **pipeline validation only, not rover-representative,
see `configs/datasets.yaml`'s `smolvla_reference` entry**): dataset loads
and inspects correctly, model loads on CUDA (1,153.8MB, 35.5s), forward
pass (loss 817.30, finite), backward pass (10 steps, nonzero gradients),
a 100-step mini-training run (loss 866.19→492.73, informational only),
checkpoint save, and — critically — **reload and inference from a genuinely
separate process** (not just the same Python session), producing a finite
`[1, 6]` action. Every stage passed; see `docs/vla.md` for the full report
and `outputs/vla/smoke_tests/<run>/summary.json`.

**Two real environment-breaking bugs found and fixed, worth repeating for
any future `pip install`**: installing `lerobot[smolvla]` silently
downgrades `torch`/`torchvision` to CPU-only builds (a transitive
dependency pulls plain PyPI `torch`) and pulls in `opencv-python-headless`,
which corrupts this project's `opencv-contrib-python` install (both ship a
top-level `cv2` module) and silently drops the CSRT tracker Day 4.75
depends on. Caught immediately by re-running the full test suite right
after installing — 3 tracking tests failed with `AttributeError: module
'cv2' has no attribute 'TrackerCSRT_create'`. Fixed by reinstalling the
CUDA torch build and reinstalling `opencv-contrib-python` cleanly; both
fixes are now documented directly in `requirements.txt` so a future
install doesn't rediscover this the hard way. **Lesson: any fresh `pip
install` in this project needs a full `pytest` run immediately after, not
just an import check** — both breakages imported fine and only failed
tests that actually exercised CUDA/CSRT caught them.

**A third real bug, inside the model itself**: using this checkpoint on
this dataset without configuring `delta_timestamps` (action chunking)
crashes deep inside `SmolVLAPolicy.forward()`'s attention-mask construction
with a confusing shape-mismatch error, not an obviously-relevant one.
SmolVLA trains on a *chunk* of 50 future actions per sample (flow
matching), not a single timestep — `lerobot_train.py` resolves this via
`resolve_delta_timestamps(cfg, ds_meta)` before building the dataset,
which `src/vla/policy.py`'s `build_dataset()` now mirrors. Root-caused by
monkeypatching the failing mask-construction function to print both
tensors' shapes and noticing the 48-token difference exactly matched the
tokenizer's max length — full account in `docs/vla.md`.

### Day 6.5 (revised): the rover's own contract, matched to real hardware

Revised once the actual rover hardware was documented
(`configs/hardware.yaml`, new): two Waveshare IMX219 cameras (`front_left`
primary, `front_right` auxiliary) and no depth sensor — so depth was
**removed from the schema entirely**, not kept as a nullable field. The
RPLIDAR C1 and IMU are real rover components but are
navigation/hardware-owned and never appear in this schema.

**Critical architecture rule, honored throughout**: our canonical schema
must not depend on LeRobot. `src/vla/schemas.py` never imports `lerobot`;
`src/vla/lerobot_adapter.py` is the only module that knows LeRobot's data
conventions, so a future training-framework swap only touches that one
file.

- `configs/hardware.yaml` + `src/vla/hardware.py`: a descriptive record of
  the physical rover (compute platform, camera model/roles/baseline, IMU,
  LiDAR) — not driver code. `sensor_id` stays `null` for both cameras until
  the real Jetson Orin bring-up determines the CSI mapping. `HardwareConfig`
  **raises at load time** if `hardware.yaml` ever sets
  `lidar.vla_input`/`imu.vla_input` to true or points `vla.primary_camera`
  anywhere but `front_left` — the architecture boundary is enforced, not
  just documented. `tests/vla/test_hardware_config.py` statically confirms
  no file under `src/vla/` imports `rplidar`.
- `src/vla/schemas.py`: `RoverTask` (instruction, stored verbatim),
  `RoverState` (`[x_m, y_m, yaw_rad, linear_velocity_mps,
  angular_velocity_radps]`), `RoverAction` (`[linear_velocity_mps,
  angular_velocity_radps]` — the *only* learned action space; PWM/per-wheel
  voltage/duty-cycle explicitly disallowed), `CameraObservation`
  (`image_path` + its own `timestamp_s`), `RoverObservation` (required
  `front_left` + optional `front_right` `CameraObservation`s, treated as
  **independent observations, never assumed synchronized** — no depth, no
  LiDAR, no SLAM pose, no Grounding DINO bbox), `RoverStep` (observation +
  action only, no separate top-level timestamp), `RoverEpisodeMetadata`
  (provenance + generalization fields), and `RoverEpisode`. Values validate
  at construction (NaN/Inf, empty instruction) — the same fail-fast
  philosophy as Day 5's schemas. `ROVER_EPISODE_SCHEMA_VERSION = "1.0"`,
  versioned separately from Day 5's perception-dataset schema.
- Units/signs are frozen and tested (`tests/vla/test_conventions.py`):
  positive linear velocity = forward, positive angular velocity =
  counterclockwise/left. A sign mismatch here would silently invert an
  entire imitation dataset.
- `src/vla/episode.py`: `save_episode`/`load_episode` (one directory per
  episode: `metadata.yaml` + `steps.csv` + `front_left/`/`front_right/`
  media folders — Day 5's CSV-manifest convention) and
  `RoverEpisodeConverter`, the abstract interface every future data source
  (Habitat, teleop, classical-navigation) will implement — none of the
  three concrete converters exist yet, only the interface.
- `src/vla/validation.py` + `scripts/validate_vla_dataset.py`: instruction
  present and consistent across every step (not just assumed constant),
  ≥1 step, primary-camera (`front_left`) media exists on disk (`front_right`
  optional unless `--require-front-right`), state/action finite, action
  within `configs/vla.yaml`'s `safety.action_bounds`, timestamp
  monotonicity, episode-ID uniqueness across a dataset.
- `src/vla/lerobot_adapter.py` (V1, single camera): maps a `RoverEpisode`
  to LeRobot-shaped frame dicts and back using `front_left` only, as plain
  dicts (no dependency on the `lerobot` package for this mapping) —
  verified with a full round-trip test. `front_right` survives the round
  trip but isn't a V1 model input; passing `cameras=("front_left",
  "front_right")` opts it in as a second real camera key — **two-camera
  support is a config switch, not a new schema**.
- `tests/vla/fixtures/simple_rover_episode/`: a synthetic 4-frame episode
  (real tiny rendered PNGs for both cameras, with independently offset
  timestamps) — target left → turn left (`[0.0,+0.4]`), less left →
  smaller correction (`[0.0,+0.25]`), centered → drive forward
  (`[+0.3,0.0]`), centered+close → stop (`[0.0,0.0]`). Software
  verification only, never training data, never reported as an
  experimental result.

99 new tests (`tests/vla/`) — 335 total (plus 5 real-GPU/network
integration tests marked `vla_integration`, run explicitly with `pytest -m
vla_integration`, excluded from the default `pytest` run), zero
regressions.

### Explicitly not done (per spec)

Habitat/teleop/classical-navigation converter implementations, real
episode collection, training on the synthetic fixture, navigation logic,
LiDAR/IMU integration (navigation/hardware team's scope), actual two-camera
training runs (the config switch exists; unused so far), physical Jetson
Orin / IMX219 driver bring-up.

### Incidental fix

`src/navigation/__init__.py` imported a nonexistent `navigation.geometry`
module (leftover from a merged branch's incomplete "Stage 4 target
localization" PR), which broke test collection for the *entire* suite.
Fixed the import to point at the real module (`navigation.target_localization`)
so `pytest` could run at all. `scripts/demo_navigation.py` still references
genuinely missing modules (`navigation.grid`, `navigation.validation`) from
that same incomplete merge — left as-is, since building those out would
mean implementing navigation, explicitly out of scope here.

## Trainable rover dataset pipeline and first training run

Full narrative: `docs/vla.md`. Four things, in order — a real LeRobot
dataset writer, freezing V1's model-facing state + the first real
converter, the first rover-relevant demonstration dataset, and the first
actual SmolVLA training + offline evaluation run on rover-shaped data.
Everything here is **simulated demonstration data**, not physical rover
data — see `docs/vla.md`'s "Four kinds of provenance" table.

Commands for this stage are listed under [Current commands](#current-commands). The `approach_v1` commands that used the removed simulator are no longer runnable.

**`src/vla/lerobot_writer.py`** validates every input episode (rejecting,
never repairing, anything with an ERROR-severity issue) then uses
LeRobot's own `LeRobotDataset.create`/`add_frame`/`save_episode` API to
write a real dataset LeRobot can reload. Real API constraint discovered:
`add_frame()` rejects an explicit `"timestamp"` key as an "extra feature"
even though its own code pops `"timestamp"` *after* validating — so a
RoverEpisode's recorded per-step timestamps aren't literally preserved;
LeRobot always recomputes `frame_index / fps` (fine here since our
generator runs at a fixed 10Hz). Real bug found and fixed in our own code:
the first version silently wrote a *partial* episode when `front_right`
was requested but missing on some steps — fixed to reject the whole
episode up front rather than ever write a silently-truncated one.

**V1's model-facing state is now frozen to `[linear_velocity_mps,
angular_velocity_radps]`** (`configs/vla.yaml`) — deliberately excluding
`x_m`/`y_m`/`yaw_rad` so the first learned policy can't depend on
localization or memorize an absolute target position instead of reacting
to what it sees. The canonical `RoverState` is unchanged and still records
all 5 fields in every episode. `src/vla/converters/simulation.py`'s
`SimulationConverter` is the first real `RoverEpisodeConverter` — it
enforces the privileged/observable boundary at the type level (only state
+ images reach the canonical observation; a `privileged` dict, e.g. exact
target position, never does — kept only as an optional
`privileged_metadata.json` sidecar).

> **Removed.** The toy simulator, `SimulationConverter`, and the demonstration generator were deleted once the physical rover became the data source. The synthetic `approach_v1` episodes already on disk (gitignored) and the schema 1.0 velocity pipeline that uses them remain. This section describes what was built and is no longer runnable.

**The first demonstration dataset** (seed=42): `src/vla/sim/toy_rover_sim.py`
is a minimal, deterministic simulator for exactly one task scope — target
visible at episode start → approach → stop near target. 2D unicycle
kinematics, a synthetic colored-patch renderer, a proportional expert
controller using privileged bearing/distance. Real generated result: **80
episodes, 3333 frames, 100% reached the stop condition** (zero timeouts),
4 object/color categories, 5 phrasing templates each. Split by whole
episode (never frame, mandatory) via Day 5's proven group-hash splitter;
default grouping is per-episode since grouping by object leaves a split
empty at only 4 distinct objects (verified directly, reported by the
script rather than silently producing a degenerate split) — 55/12/13
train/validation/test at seed=42, zero leakage.

**Training**: initializes from `lerobot/smolvla_base`, trains on our own
`rover/approach_v1` dataset (never the arm reference dataset), inputs
`front_left` RGB + `[v, omega]` state + language, outputs commanded
`[v, omega]`. Seeded end-to-end (`random`/`numpy`/`torch`/DataLoader
generator) for reproducibility. Real run (RTX 3090 Ti, 2000 steps, batch
8, 55 train episodes / 2,258 frames, ~11.6 min, peak 2.88GB GPU): loss
0.0626→0.0023 (**informational only**), checkpoint saved and reloaded
fresh for evaluation. **Offline evaluation** (test split, 13 episodes /
524 frames) via `predict_action_chunk` against recorded expert actions:
MAE v=0.061, MAE ω=0.042, turn-direction agreement=70.8%, motion-category
agreement=85.1%, **stop accuracy=0.0%** — a real, honest first result, not
a converged policy: it has learned rough forward/reverse/stop
discrimination but not precise turning or stopping yet (stop frames are
only ~2.5% of data). See `docs/vla.md` for the full metric table and
failure-category breakdown. No closed-loop rollout evaluation yet (would
need the policy's own actions driving the simulator, a different code path
from offline comparison) — flagged as a next step, not silently skipped.

### Explicitly not done

Habitat/teleop/classical-navigation converters (still interface-only),
rollout/closed-loop evaluation, hyperparameter tuning, multi-task or
active-search scope, physical rover data, any claim of a converged or
deployable policy.

## Teleoperation collection

`python scripts/collect_rover_dataset.py --config configs/teleop_collection.yaml --preflight-only`
checks the hardware. Collection stays blocked until the motor, telemetry,
camera, and teleop-input interfaces are confirmed in `configs/teleop_collection.yaml`.
See `docs/teleop_collection.md`.

Real ROS2 adapters now exist (`src/vla/teleop/ros2_sources.py`, read-only) for camera, raw
ODrive telemetry, and Twist commands, with `configs/teleop_collection.ros2_rover.yaml` as the
real-rover config template (the default `teleop_collection.yaml` stays ROS-free on purpose).
`python scripts/check_ros2_rover_interfaces.py` is a read-only diagnostic over the observed
ROS2 graph. This moves preflight closer to READY, and promotion to schema 3.0 (the current
physical rover contract) is unblocked in code -- see `docs/teleop_collection.md`'s "Physical
ROS2 data path" section for the confirmed vs. still-worth-verifying topic list, and
`configs/vla.physical_rover.yaml` for schema 3.0's VLA input/output contract.



----------------------------------------------------------------------------

## VLA Logs
# Seeing-Eye Rover — VLA Development Log

## 1. Transition from GroundingDINO-Centered Control to VLA

### Background

The original perception pipeline centered on GroundingDINO Tiny for natural-language object grounding. The project had already established:

- RefCOCO-based evaluation.
- Spatial reranking for phrases such as “left backpack” or “right shoe.”
- A tracking state machine:
  - `NO_TARGET`
  - `ACQUIRING`
  - `TRACKING`
  - `VERIFYING`
  - `LOST`
  - `REACQUIRING`
- Periodic GroundingDINO reverification rather than running the detector on every frame.
- A dataset/promotion pipeline for hard negatives, failures, and successful detections.

This architecture worked well for answering:

> “Which object is the target?”

However, it still required a separate hand-designed control stack to answer:

> “How should the rover move toward the target?”

The project therefore moved toward a Vision-Language-Action model so that camera observations, rover state, and natural-language instructions could feed a learned motion policy.

---

## 2. Selection of SmolVLA

### Decision

SmolVLA was selected as the VLA architecture rather than building a custom policy or using a substantially larger VLA such as OpenVLA.

### Rationale

SmolVLA offered several advantages for the project:

- Approximately 450M parameters.
- Integration with the LeRobot ecosystem.
- Feasible training on the RTX 3090 Ti workstation.
- Potential deployment on the Jetson Orin Nano.
- Language, vision, state, and action support in one policy.
- Existing pretrained weights that could be fine-tuned rather than training a VLA from scratch.

The project retained its own `RoverEpisode` representation as the canonical data format and used LeRobot primarily as a training/inference integration layer.

### Hardware strategy

Training remained on:

- Windows workstation
- NVIDIA RTX 3090 Ti

Deployment target:

- Jetson Orin Nano

The Jetson was treated as an inference platform rather than a training platform.

---

# 3. Initial VLA Action Contract

The initial physical-rover VLA contract was defined as:

### Inputs

- Front-left RGB camera
- Left wheel velocity
- Right wheel velocity
- Natural-language instruction

### State

```text
left_velocity_turns_s
right_velocity_turns_s
```

### Actions

```text
linear_velocity_mps
angular_velocity_radps
```

This became Schema 3.0.

The design intentionally avoided feeding fabricated pose information such as:

```text
x
y
yaw
```

because those quantities were not directly available from the physical rover.

The goal was:

```text
camera + wheel state + language
                ↓
             SmolVLA
                ↓
           [v, omega]
```

---

# 4. Physical Rover Data Collection

A ROS-based teleoperation recorder was developed.

### Relevant inputs

Camera:

```text
/camera/left/image_raw
/camera/right/image_raw
```

Operator command:

```text
/cmd_vel_joy
```

Wheel telemetry:

```text
/odrive/left/velocity
/odrive/right/velocity
```

plus encoder count and position telemetry.

The first physical collection effort produced successful and unsuccessful episodes involving tasks such as locating and approaching a shoe.

---

# 5. Command/Camera Alignment Problem

### Problem

Early dataset generation discarded a large number of camera frames because joystick commands and camera observations did not have identical timestamps.

The original matching strategy was too strict.

### Decision

Command alignment was changed to bounded sample-and-hold behavior.

For each camera frame:

```text
use the most recent command
whose timestamp <= frame timestamp
```

with a maximum age of:

```text
150 ms
```

Important constraints:

- Never use a future command.
- Never hold a command indefinitely.
- Never fabricate a zero command when no valid command exists.

### Result

The alignment change recovered a substantial number of usable training frames.

The first shoe collection contained:

```text
13 episodes
7 successes
5 failures
1 abort
```

The successful demonstrations became the initial behavior-cloning dataset.

---

# 6. Success-Only Behavior Cloning Dataset

For the first SmolVLA imitation-learning experiments, only successful demonstrations were used for training.

Failures were retained for:

- analysis
- future hard-negative work
- debugging

but were not treated as expert actions.

A dedicated success-only builder was created.

The resulting Schema 3.0 dataset contained:

```text
camera:
    front_left

state:
    left_velocity_turns_s
    right_velocity_turns_s

action:
    linear_velocity_mps
    angular_velocity_radps

fps:
    10
```

---

# 7. First Train / Validation / Test Split

The first dataset contained seven successful episodes.

It was split:

```text
5 train
1 validation
1 test
```

The objective at this stage was not to build a deployable checkpoint.

The objective was to prove the complete lifecycle:

```text
RoverEpisode
    ↓
LeRobot dataset
    ↓
SmolVLA
    ↓
training
    ↓
checkpoint
    ↓
reload
    ↓
offline evaluation
```

---

# 8. First 100-Step SmolVLA Smoke Test

The first real rover SmolVLA run used:

```text
100 steps
batch size 2
learning rate 1e-5
```

### Result

Training completed successfully.

Approximate evaluation:

```text
linear MAE:          1.23
angular MAE:         1.25
turn agreement:      0.29
motion agreement:    0.65
stop accuracy:       0
```

### Interpretation

This checkpoint was not useful for rover control.

However, the experiment successfully proved that:

- the custom dataset could be loaded
- the model could train
- the checkpoint could be saved
- the checkpoint could be reloaded
- offline evaluation could be executed

This was an infrastructure milestone.

---

# 9. 800-Step Training Experiment

The next experiment increased training to:

```text
800 steps
batch size 4
```

### Improvements

The checkpoint improved substantially on:

- linear velocity MAE
- overall action magnitude
- smoothness

Approximate results:

```text
linear MAE:       0.42
angular MAE:      1.01
turn agreement:   0.27
stop accuracy:    0
```

### Observation

Linear motion was improving, but angular control and stopping were not.

The model appeared increasingly competent at reproducing speed magnitude while still failing at:

```text
left vs right
straight vs turning
moving vs stopping
```

---

# 10. Larger Physical Dataset

Additional demonstrations were collected.

The successful dataset increased from:

```text
7 episodes
```

to:

```text
25 successful episodes
```

A larger dataset was generated:

```text
full_episode_v1_success
```

The initial split used:

```text
20 train
2 validation
3 test
```

---

# 11. First 25-Episode Training Result

An 800-step run was performed on the larger dataset.

### Important discovery

Although there was more data, the new model did not clearly outperform the smaller-dataset model.

A major reason was identified:

The old model had seen the equivalent of roughly:

```text
~15 dataset passes
```

while the new larger dataset had only received approximately:

```text
~3 dataset passes
```

Therefore a fixed number of training steps was not an equivalent comparison.

A longer training run was planned.

---

# 12. Action Distribution Investigation

Failure analysis showed severe steering problems.

A diagnostic was created to examine:

```text
reverse
stop
forward

right
straight
left
```

distributions.

### Important finding

The training set itself was reasonably balanced angularly.

Training angular distribution was approximately:

```text
right:     29%
straight:  39%
left:      32%
```

The test split, however, was significantly skewed:

```text
right:     52%
straight:  35%
left:      14%
```

It was also much more stop-heavy than the training set.

### Decision

The poor angular result could not fairly be evaluated using this test split.

A stratified episode-level split generator was created.

---

# 13. Stratified Episode Split

The new split optimized episode assignment so train, validation, and test had similar action distributions.

Final split:

```text
20 train
2 validation
3 test
```

The new train distribution differed from the overall dataset by approximately one percentage point or less for most categories.

The test distribution also became much more representative.

This removed test-distribution bias as a major confounding factor.

---

# 14. 2500-Step Stratified Training

A longer run was then performed:

```text
2500 steps
batch size 4
learning rate 1e-5
```

### Result

Despite the improved split and longer training:

```text
wrong-turn failures remained high
stop performance remained very poor
```

This demonstrated that the steering problem was not explained solely by:

- too little training
- a bad train/test split
- simple left/right class imbalance

---

# 15. Predicted-vs-Expert Diagnostic

A new diagnostic compared expert and predicted actions directly.

### Results

The model showed:

```text
angular correlation ≈ 0.03
linear correlation  ≈ 0.42
```

Angular classification was poor.

The model almost never predicted straight motion.

Stop behavior had effectively collapsed.

Typical result:

```text
expert stop -> predicted stop:   0
expert stop -> predicted moving: 42
```

Predictions were heavily biased toward positive angular velocity.

---

# 16. Normalization Bug Investigation

The checkpoint contained normalization metadata with names such as:

```text
so100
so100-blue
so100-red
```

while the rover dataset was:

```text
rover/full_episode_v1_success
```

This triggered a detailed investigation.

### Root cause

The LeRobot processor factory behaved differently when a pretrained path was supplied.

Although rover dataset statistics were passed into:

```text
make_pre_post_processors(...)
```

the pretrained processor-loading path ignored those statistics unless explicit processor overrides were supplied.

The SO100 statistics were keyed using source dataset names, while the rover pipeline looked for:

```text
action
observation.state
```

### Actual behavior

The rover actions were not normalized using SO100 statistics.

Instead, normalization silently became an identity transformation.

Example:

```text
raw:
[-0.3, 1.0]

normalized before fix:
[-0.3, 1.0]
```

### Rover statistics

Approximate rover action statistics:

```text
mean:
[-0.269, 0.011]

std:
[0.287, 0.962]
```

These were dramatically different from SmolVLA's original manipulation-action statistics.

### Fix

Explicit preprocessor and postprocessor overrides were added so rover-specific statistics became active.

A round-trip test was added:

```text
raw
 ↓
normalize
 ↓
unnormalize
 ↓
raw
```

All representative rover actions round-tripped correctly.

### Decision

All checkpoints trained before this fix were considered unreliable for judging final policy quality.

---

# 17. Normalization-Fixed 2500-Step Run

A new 2500-step checkpoint was trained with correct rover normalization.

### Result

Linear performance improved:

```text
linear MAE ≈ 0.17
```

and overshoot errors decreased.

However:

```text
turn agreement ≈ 0.32
stop accuracy ≈ 0.10
```

Angular control remained poor.

### Conclusion

Normalization was a real bug, but it was not the only problem.

---

# 18. Action Chunk Investigation

SmolVLA's default action configuration was examined.

Default:

```text
chunk_size = 50
n_action_steps = 50
```

At:

```text
10 Hz
```

this meant the model was learning:

```text
5 seconds of future actions
```

from a single current observation.

This was considered excessive for the rover.

---

# 19. Action Padding Bug

The LeRobot dataset produced the padding mask:

```text
action_is_pad
```

SmolVLA 0.4.4 expected:

```text
actions_id_pad
```

As a result, padding was never masked.

### Dataset statistics with chunk size 50

Approximate:

```text
mean valid actions:       28.9 / 50
full valid chunks:        20.5%
samples with <10 valid:   15.8%
```

Therefore a large amount of padded/clamped end-of-episode data was receiving full training loss.

### Fix

A compatibility alias was inserted immediately before `policy.forward()`:

```python
if "action_is_pad" in batch and "actions_id_pad" not in batch:
    batch["actions_id_pad"] = batch["action_is_pad"]
```

The original key remained intact.

Unit tests verified that padded timesteps contributed zero effective loss.

---

# 20. Shorter Action Horizon

The action horizon was reduced from:

```text
50 actions / 5 seconds
```

to:

```text
10 actions / 1 second
```

Configuration:

```text
chunk_size = 10
n_action_steps = 10
```

### Dataset statistics

This significantly reduced padding:

```text
mean valid:        9.2 / 10
median valid:      10
full valid chunks: 84.4%
>=5 valid:         93.1%
<5 valid:           6.9%
```

This was considered a much more appropriate control horizon for the rover.

---

# 21. Inference Stochasticity Investigation

SmolVLA uses flow matching.

`predict_action_chunk()` begins from random Gaussian noise unless explicit noise is supplied.

Repeated evaluation of identical observations revealed substantial variability.

Initial measurements showed approximately:

```text
std(v):      0.33
std(omega):  0.93
```

Repeated draws could cross:

```text
left / right
stop / move
```

boundaries.

### Fixed-noise experiment

Providing identical explicit noise produced deterministic predictions.

Therefore:

- the model itself was deterministic for fixed noise
- much of repeated inference variability came from the intended flow-matching sampling process

Evaluation was extended to support:

```text
--noise-mode fixed
--noise-seed
--num-noise-samples
```

---

# 22. Chunk-10 2500-Step Production Experiment

Training:

```text
2500 steps
chunk_size 10
n_action_steps 10
correct normalization
correct time-padding mask
```

### Fixed-noise results

Approximate:

```text
linear MAE:          0.155
angular MAE:         0.898
turn agreement:      0.324
motion agreement:    0.694
stop accuracy:       0.048
reverse accuracy:    0.951
```

### 30-sample averaged result

Approximate:

```text
linear MAE:          0.115
angular MAE:         0.798
turn agreement:      0.306
motion agreement:    0.728
stop accuracy:       0.048
```

Averaging multiple stochastic predictions improved smoothness and linear accuracy but did not solve steering or stopping.

### Conclusion

The long action horizon and padding bug were genuine issues but were not the primary reason the policy could not reproduce angular behavior.

---

# 23. Train-vs-Test Evaluation

The chunk-10 checkpoint was evaluated on both its training episodes and held-out test episodes.

### Results

Training:

```text
linear MAE:          0.157
angular MAE:         0.767
turn agreement:      0.417
stop accuracy:       0.027
corr(v):             0.708
corr(omega):         0.267
```

Test:

```text
linear MAE:          0.155
angular MAE:         0.898
turn agreement:      0.324
stop accuracy:       0.048
corr(v):             0.680
corr(omega):        -0.003
```

### Decision

The model performed poorly even on the training data.

Therefore the primary issue was classified as:

```text
TRAIN BAD + TEST BAD
```

rather than:

```text
TRAIN GOOD + TEST BAD
```

This strongly suggested:

- fitting
- training configuration
- action representation
- inference reconstruction

rather than simply insufficient generalization.

---

# 24. Two-Episode Memorization Test

To isolate the training pipeline, two relatively balanced episodes were selected:

```text
session_20261025_153222_ep006
session_20261025_153222_ep012
```

The model was deliberately trained and evaluated on the same data.

This was not intended as a usable checkpoint.

Its purpose was:

> Can SmolVLA memorize 94 frames?

### Initial result

3000 steps:

```text
linear MAE:          0.107
angular MAE:         0.660
turn agreement:      0.511
stop accuracy:       0.135
corr(omega):         0.600
```

The strict memorization test failed.

This showed that adding more demonstrations alone was unlikely to fix the current problem.

---

# 25. Stop Failure Investigation

The memorization checkpoint's stop frames were analyzed separately.

On expert-stop frames:

```text
predicted |v| median ≈ 0.043
predicted |omega| median ≈ 0.251
```

### Finding

Linear velocity was already close to stopping.

The main reason the action failed the stop condition was residual angular velocity.

Therefore the remaining failure was increasingly localized to:

```text
angular velocity near zero
```

rather than the entire action vector.

---

# 26. Padded Action Dimension Investigation

A second form of padding was then discovered.

The rover action is:

```text
[v, omega]
```

with dimension:

```text
2
```

SmolVLA internally pads actions to:

```text
max_action_dim = 32
```

A real batch showed:

```text
input action:       [4, 10, 2]
prepared action:    [4, 10, 32]
raw loss:           [4, 10, 32]
```

### Finding

Dimensions:

```text
2–31
```

were still contributing to the training objective.

They represented artificial zero-padding rather than real rover actions.

Measured contribution:

```text
real dimensions 0–1:   95.25%
padded dimensions:       4.75%
```

Gradient testing confirmed those fake dimensions propagated gradients into:

```text
action_out_proj
```

### Interpretation

This was a real training defect, although not large enough to explain the entire failure.

---

# 27. Action-Dimension Mask Fix

A local loss path was added that masked both:

1. invalid future timesteps
2. invalid padded action dimensions

The effective loss now trains only the actual rover action width.

For Schema 3.0:

```text
dimension 0 = linear_velocity_mps
dimension 1 = angular_velocity_radps
```

No SmolVLA fork was created.

---

# 28. ODE Integration-Step Investigation

Another hypothesis was that the flow-matching model was learning correctly but inference integration was too coarse.

The memorization checkpoint was evaluated with:

```text
num_steps = 10
20
50
100
```

### Results

Increasing integration steps did not improve reconstruction.

Angular MAE slightly worsened:

```text
10 steps:   ~0.660
20 steps:   ~0.675
50 steps:   ~0.684
100 steps:  ~0.688
```

Latency increased roughly linearly.

### Decision

The standard:

```text
num_steps = 10
```

was retained.

Sampling resolution was ruled out as the primary problem.

---

# 29. Optimizer Mismatch Investigation

The custom rover training loop had been using:

```python
torch.optim.AdamW(...)
```

with mostly default PyTorch settings.

This differed significantly from SmolVLA's own fine-tuning preset.

### Previous rover configuration

```text
betas:          (0.9, 0.999)
weight decay:   0.01
grad clipping:  none
scheduler:      none
learning rate:  1e-5
```

### SmolVLA preset

```text
betas:          (0.9, 0.95)
weight decay:   1e-10
grad clipping:  10
learning rate:  1e-4
warmup:         1000 steps
cosine decay
```

The rover training loop had therefore been applying approximately eight orders of magnitude more weight decay than SmolVLA's intended configuration.

---

# 30. Memorization v2 — Action-Dimension Mask Only

The two-episode memorization experiment was repeated with:

```text
correct normalization
correct timestep mask
correct action-dimension mask
legacy optimizer
lr = 1e-5
```

### Result

Moderate improvement:

```text
angular MAE:       0.619
turn agreement:    0.606
stop accuracy:     0.162
corr(omega):       0.648
```

### Conclusion

Action-dimension masking helped, but was not sufficient.

---

# 31. Memorization v3 — SmolVLA Optimizer Recipe

The memorization test was run again with:

```text
correct normalization
correct timestep mask
correct action-dimension mask
SmolVLA optimizer configuration
learning rate 1e-4
```

### Result

This produced the largest improvement of any training change so far.

```text
linear MAE:          0.0419
angular MAE:         0.2159
corr(omega):         0.971
wrong-turn count:    3
```

Compared with the original memorization experiment:

```text
angular MAE:
0.660 → 0.216

corr(omega):
0.600 → 0.971
```

### Interpretation

This changed the working hypothesis significantly.

The model was capable of learning the continuous angular relationship.

The problem was not simply:

> “SmolVLA cannot represent rover steering.”

Instead, a large portion of the failure came from the custom fine-tuning pipeline not matching SmolVLA's intended training configuration.

---

# 32. Remaining Memorization Limitation

Despite major improvements, the strict memorization targets were not fully met.

At 3000 steps:

```text
turn agreement:   0.649
stop accuracy:    0.189
```

However, the angular correlation was:

```text
0.971
```

and angular MAE was:

```text
0.216
```

### Stop-frame analysis

Predicted linear velocity on stop frames had become very accurate:

```text
median |v| ≈ 0.019
mean |v|   ≈ 0.036
```

Residual angular velocity remained:

```text
median |omega| ≈ 0.127
mean |omega|   ≈ 0.205
```

### Current interpretation

The remaining failure is now much narrower:

> The policy learns the correct continuous steering relationship but has difficulty settling angular velocity sufficiently close to exactly zero.

This affects both:

- stop classification
- straight-motion classification

because the evaluation deadband is:

```text
|omega| <= 0.05 rad/s
```

---

# 33. Current Experiment — Extended Memorization

The current experiment is extending the same successful v3 configuration to determine whether the remaining near-zero angular error is simply an optimization/convergence issue.

Configuration remains unchanged:

```text
2 memorization episodes
chunk_size = 10
n_action_steps = 10
rover normalization
time-padding mask
action-dimension mask
SmolVLA optimizer
lr = 1e-4
num_steps = 10
fixed-noise evaluation
```

The experiment is being extended toward:

```text
10,000 training steps
```

with checkpoints around:

```text
3000
5000
7500
10000
```

The primary monitored quantity is:

```text
median |predicted omega|
when expert omega ≈ 0
```

### Decision rule

If this value continues falling with training:

```text
continuous control formulation is considered viable
```

and the corrected training recipe will be applied to the complete training dataset.

If angular correlation and MAE remain good but near-zero omega plateaus:

```text
continuous magnitude-calibration plateau
```

will be declared.

The next step would remain within the continuous-action architecture, likely targeting near-zero angular calibration through loss design or weighting rather than changing to discrete actions.

---

# 34. Separate Open Issue — Linear Direction Convention

A separate investigation found that the physical dataset contains far more negative linear commands than expected:

Across approximately 9,000 collected commands:

```text
~69.5% negative
~26.1% stop
~4.4% positive
```

Many “find X” episodes are more than 90% negative.

However, the recorder stores `/cmd_vel_joy` directly and no software sign inversion exists in the current repository.

Wheel telemetry also shows the left and right motors typically have opposite encoder signs, which is expected for mirror-mounted differential-drive motors.

Because the ODrive wiring and physical motor sign convention have not been independently confirmed, the project currently treats:

```text
physical forward direction
```

as unresolved.

### Decision

No linear or angular sign flipping has been applied to the dataset.

This issue remains intentionally separate from VLA fitting work so that an unverified physical convention does not contaminate the training pipeline.

---

# 35. Major Engineering Lessons So Far

## Data quality must include temporal semantics

Correct timestamps alone were insufficient. Commands required bounded sample-and-hold semantics to align with asynchronous camera observations.

## A successful training loss does not prove a useful policy

Several checkpoints showed decreasing flow-matching loss while producing poor reconstructed actions.

Offline action-space evaluation therefore became a mandatory gate.

## Train/test distribution matters

The original test split exaggerated steering failures because it contained many more right-turn and stop frames than the training distribution.

Episode-level stratification produced much more meaningful evaluation.

## Pretrained preprocessing cannot be assumed to adapt automatically

Passing custom dataset statistics to a processor factory did not guarantee those statistics were active.

Normalization had to be verified numerically with explicit round-trip tests.

## Upstream library behavior must be validated against actual tensors

Two LeRobot/SmolVLA integration issues were discovered:

```text
action_is_pad vs actions_id_pad
```

and:

```text
2-D rover action vs 32-D SmolVLA padded loss
```

Both required numerical verification rather than relying on comments or intended behavior.

## Architecture defaults are not necessarily appropriate for the rover

A 50-action horizon corresponded to five seconds at 10 Hz and caused heavy episode padding.

A 10-action / one-second horizon is much more appropriate for reactive rover control.

## Inference stochasticity matters

SmolVLA's flow-matching output changes with the initial noise sample.

Fixed-noise evaluation was therefore added to establish reproducible comparisons.

Multi-sample evaluation remains useful for measuring robustness.

## Optimizer configuration matters substantially

Matching SmolVLA's intended fine-tuning recipe produced one of the largest performance improvements observed during the project.

The optimizer was not merely a tuning detail; it materially changed whether the model could fit angular actions.

---

# 36. Current State

The project is still pursuing the original continuous-action objective:

```text
RGB + wheel velocities + language
              ↓
           SmolVLA
              ↓
[v, omega]
```

The project has intentionally not pivoted to discrete motion primitives.

The most recent experiments show that the continuous formulation is substantially more viable than earlier results suggested.

Current strongest evidence:

```text
linear MAE:      0.042
angular MAE:     0.216
corr(omega):     0.971
wrong turns:     3
```

on the two-episode memorization experiment using the corrected training pipeline.

The remaining problem is primarily:

```text
residual angular velocity around zero
```

rather than an inability to learn steering direction.

---

# 37. Current Next Decision

The extended memorization run will determine the next branch.

### If near-zero angular error continues improving

Proceed to:

```text
full 20-episode stratified training
```

using:

```text
chunk_size = 10
correct rover normalization
correct timestep padding mask
correct action-dimension mask
SmolVLA optimizer preset
lr = 1e-4
```

Then evaluate with:

```text
fixed-noise deterministic evaluation
multi-sample stochastic robustness evaluation
```

### If near-zero angular error plateaus

Remain on continuous actions but investigate:

- angular near-zero loss weighting
- calibration-specific auxiliary loss
- balancing straight/stop angular examples
- potentially a small zero-angular regularization term

The project would still retain:

```text
continuous [v, omega] output
```

rather than switching to discrete control.

---

# Summary of the VLA Development Path

```text
GroundingDINO + tracking
        ↓
Need learned motion policy
        ↓
SmolVLA selected
        ↓
Physical RoverEpisode collection
        ↓
Timestamp/command alignment fixed
        ↓
Success-only imitation dataset
        ↓
Initial SmolVLA smoke training
        ↓
Poor steering/stopping
        ↓
More demonstrations
        ↓
Action-distribution analysis
        ↓
Stratified episode split
        ↓
Longer training
        ↓
Normalization bug discovered + fixed
        ↓
Steering still poor
        ↓
5-second action horizon identified
        ↓
LeRobot timestep padding bug discovered + fixed
        ↓
1-second action horizon
        ↓
Inference stochasticity quantified
        ↓
Train-vs-test diagnosis
        ↓
Two-episode memorization test
        ↓
Training itself shown to be weak
        ↓
32-D action padding loss discovered
        ↓
Action-dimension masking added
        ↓
ODE integration ruled out
        ↓
Optimizer mismatch discovered
        ↓
SmolVLA optimizer recipe restored
        ↓
Angular correlation reaches ~0.97
        ↓
Remaining issue isolated to omega≈0 settling
        ↓
Current extended memorization/convergence experiment
```

## Overall Engineering Conclusion

The VLA effort has evolved from a basic attempt to fine-tune SmolVLA on rover demonstrations into a systematically validated continuous-control training pipeline.

Several apparently “model quality” failures were ultimately traced to integration and training issues:

- inactive rover normalization
- invalid timestep-padding loss
- overly long prediction horizon
- padded action dimensions participating in loss
- stochastic evaluation
- incorrect optimizer/fine-tuning configuration

Correcting these issues progressively transformed the result from essentially unusable steering behavior to a model capable of strongly fitting the continuous angular relationship.

The remaining work is therefore no longer centered on proving that SmolVLA can learn rover steering. The current engineering question is whether the policy can achieve sufficient precision around zero angular velocity to support reliable straight motion and stopping before the corrected training recipe is scaled back up to the full rover dataset.


Jetson dry-run command

python scripts/run_rover_vla.py \
    --checkpoint outputs/vla/training/<run>/checkpoint_step_17500 \
    --instruction "find the red shoe" \
    --max-linear-velocity 0.3 --max-angular-velocity 0.8 \
    --dry-run

supervised-live command

python scripts/run_rover_vla.py \
    --checkpoint outputs/vla/training/<run>/checkpoint_step_17500 \
    --instruction "find the red shoe" \
    --max-linear-velocity 0.3 --max-angular-velocity 0.8 \
    --require-deadman --deadman-button-index 5