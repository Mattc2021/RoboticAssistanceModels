# Seeing-Eye Rover — Robotic Assistance Models

Day 1 scope: dataset infrastructure only (RefCOCO / RefCOCO+ / RefCOCOg loading,
bounding-box utilities, and inspection tooling). Grounding DINO, Habitat,
LeRobot, VLA training, and ROS integration are out of scope for now.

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
├── processed/            # TFDS cache / derived data (gitignored)
outputs/                  # generated stats and sample visualizations (gitignored)
scripts/                  # CLI entry points (e.g. inspect_refcoco.py)
src/
├── data/                 # schemas, box utilities, dataset loaders
├── common/               # shared utilities (errors, etc.)
tests/                    # pytest suite
```
