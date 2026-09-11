# Seeing-Eye Rover — Robotic Assistance Models

- **Day 1:** dataset infrastructure (RefCOCO / RefCOCO+ / RefCOCOg loading,
  bounding-box utilities, inspection tooling).
- **Day 2:** a zero-shot open-vocabulary grounding baseline (image + referring
  expression → predicted box) using a pretrained Grounding DINO, plus an
  evaluation pipeline against RefCOCO ground truth. No fine-tuning yet.

Habitat, LeRobot, SmolVLA, ROS, and navigation are out of scope for now.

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
└── grounding.yaml         # Day 3 reranker weights (confidence_weight, spatial_weight)
datasets/
├── raw/                  # manually-acquired source data (gitignored, see above)
├── processed/            # derived data (gitignored)
outputs/
├── refcoco_samples/, refcoco_stats.json    # Day 1 inspection output (gitignored)
└── grounding/                              # Day 2/3/3.5 grounding runs (gitignored)
    ├── samples/<image_id>.png              # scripts/run_grounding.py output
    └── <run_name>/                         # scripts/evaluate_grounding.py output
        ├── config.json
        ├── metrics.json
        ├── predictions.csv
        ├── comparison.csv                  # --reranker spatial only
        ├── regressions.csv, improvements.csv        # Day 3.5 only, sorted by IoU delta
        ├── expression_breakdown.csv                 # Day 3.5 only
        ├── oracle_recall.json, latency.json         # Day 3.5 only
        ├── failure_analysis.csv            # Day 2, manual, after reviewing failures
        ├── analysis.md                     # Day 3+, manual, after reviewing the run
        ├── samples/                        # Day 2 (none) or Day 3 (spatial): good/medium/fail
        │                                   # or improved/regressed/unchanged
        └── visualizations/                 # Day 3.5 (spatial): improvements/, regressions/
scripts/                  # CLI entry points
src/
├── data/                  # schemas, box utilities, RefCOCO loader
├── common/                # shared utilities (errors, etc.)
├── grounding/              # GroundingModel interface, Grounding DINO adapter,
│                           # expression_parser.py + spatial_reranker.py (Day 3), eval/viz
└── evaluation/             # grounding metrics (IoU, recall, etc.)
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
