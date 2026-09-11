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
└── live_grounding/                     # Day 4 live-camera sessions (gitignored)
    └── session_<timestamp>/
        ├── session_log.csv             # one row per ok/fail judgment
        ├── live_metrics.json           # scripts/summarize_live_session.py output
        └── screenshots/<timestamp>/    # raw.jpg, annotated.jpg, info.json (S key)
scripts/                  # CLI entry points, incl. live_grounding.py (Day 4)
│                         # and summarize_live_session.py
src/
├── data/                  # schemas, box utilities, RefCOCO loader
├── common/                # shared utilities (errors, etc.)
├── grounding/              # GroundingModel interface, Grounding DINO adapter,
│                           # expression_parser.py (v1 frozen + v2 additive),
│                           # spatial_reranker.py (frozen) + spatial_reranker_v2.py,
│                           # candidate_filter.py (Day 3.75), eval/viz
└── evaluation/             # grounding metrics (IoU, recall, oracle recall, etc.)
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

### What I could verify myself, and what needs you

I don't have a physical camera pointed at a real scene in this environment
(a camera device is enumerable and returns frames, but they're solid black —
no lighting/objects set up here) or hands to arrange a physical test scene.
What I verified directly:
- the app loads the model once, opens the camera, runs the full
  detect→filter→suppress→rerank pipeline, renders both overlay modes, saves
  screenshots with correct JSON sidecars, and exits cleanly, using
  `--max-frames`/`--no-display` for bounded automated runs (including
  against the real, if blank, camera feed)
- `summarize_live_session.py`'s metrics computation, against synthetic
  session data
- 26 unit tests covering terminal-command parsing, overlay rendering,
  screenshot saving, and the summarizer's metrics math (150 tests total)

**What still needs a real run on your machine**: sections 10-13 and 17 of
the Day 4 spec — building an actual physical test scene (backpack, water
bottle, shoe, chair, book, cup, person, with duplicates for instance
disambiguation), running the spatial/attribute/known-failure test commands
against it, and the ~50-100 command live evaluation. Run
`python scripts/live_grounding.py --camera 0`, work through those prompts,
type `ok`/`fail <category>` after each, then run the summarizer. I can't
fabricate that data — it requires your camera, your room, and your
judgment call on each result.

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
