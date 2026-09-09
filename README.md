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
configs/                  # run/dataset configuration
datasets/
├── raw/                  # manually-acquired source data (gitignored, see above)
├── processed/            # derived data (gitignored)
outputs/
├── refcoco_samples/, refcoco_stats.json    # Day 1 inspection output (gitignored)
└── grounding/                              # Day 2 grounding runs (gitignored)
    ├── samples/<image_id>.png              # scripts/run_grounding.py output
    └── <run_name>/                         # scripts/evaluate_grounding.py output
        ├── config.json
        ├── metrics.json
        ├── predictions.csv
        ├── failure_analysis.csv            # manual, written after reviewing failures
        └── samples/                        # good/medium/fail visualizations
scripts/                  # CLI entry points
src/
├── data/                 # schemas, box utilities, RefCOCO loader
├── common/                # shared utilities (errors, etc.)
├── grounding/             # GroundingModel interface, Grounding DINO adapter, eval/viz
└── evaluation/            # grounding metrics (IoU, recall, etc.)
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
