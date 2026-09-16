# Dataset strategy

This is the narrative companion to `configs/datasets.yaml` (the
machine-readable registry — name/status/license/paths/etc. for every
dataset). This file explains *why* each one exists and how they relate;
check the YAML for current status and exact paths, since that's the file
meant to stay authoritative as things change.

## Four kinds of data, kept separate on purpose

The project accumulates four distinct types of data, answering four
different questions. They should not be mixed indiscriminately during
training or evaluation, because a model that looks good on one can be
answering the wrong question entirely:

1. **Language grounding data** — *what object does the user mean?*
   (RefCOCO family, Custom Rover Grounding Dataset)
2. **Temporal tracking data** — *can we maintain that object's identity
   between semantic checks?* (Custom Rover Tracking Dataset)
3. **Navigation demonstration data** — *how do we reach the object?*
   (Habitat/HM3D-generated episodes, classical-expert episodes)
4. **End-to-end VLA data** — *can a learned policy map vision + language +
   state directly to actions?* (LeRobot reference data, physical rover
   demonstrations)

## Priority order

**Now:** RefCOCO (in use since Day 1), the Custom Rover Grounding Dataset
(collecting since Day 4), the Custom Rover Tracking Dataset (collecting as
of Day 4.75), and the Failure/Hard-Negative Dataset (planned — no
aggregation pipeline yet, see below).

**Next:** RefCOCO+ and RefCOCOg (already used for the Day 2 100-sample
baseline; a full-split run like RefCOCO's Day 3.5 benchmark hasn't been
done for these two yet), and the LeRobot reference dataset (pipeline
validation only, once LeRobot work starts).

**When simulation starts:** HM3D Semantics, Habitat ObjectNav, and
Generated Habitat Rover Demonstrations — these three are a dependency
chain (HM3D provides the environments, Habitat ObjectNav the navigation
episodes within them, and the generated demonstrations are produced by
running an expert planner through those episodes).

**When the robot is operational:** Custom Physical Rover Demonstrations
(expected to become the single most important VLA dataset once it exists)
and Modular Navigation Demonstrations (a second, non-human expert source
once the classical perception + Nav2 stack works).

**Optional / later:** REVERIE (task-structure reference only — do not adopt
its simulator stack as a dependency without a specific need) and LeRobot
community datasets (add individually, only after identifying a clear
benefit — do not bulk-download).

## Why RefCOCO / RefCOCO+ / RefCOCOg are three separate entries, not one

Each stresses a different kind of language on purpose:

- **RefCOCO** is the general case — the dataset every Day 2/3/3.5/3.75
  benchmark number in this repo is from.
- **RefCOCO+** intentionally restricts spatial-location words during
  collection, so it isolates whether the model understands *appearance*
  (color, clothing, object description) rather than leaning on left/right.
- **RefCOCOg** has longer, more natural expressions ("the man wearing the
  dark shirt standing beside the table") — closest of the three to
  realistic user commands, and it scored highest in the Day 2 zero-shot
  baseline (Recall@0.5 0.61 vs. 0.47/0.52), consistent with that framing.

Only RefCOCO has had the full-split (10,834-sample) validation treatment
that Day 3.5/3.75 gave it. RefCOCO+/RefCOCOg still only have the original
100-sample Day 2 numbers — a real gap if either becomes load-bearing for a
future decision.

## The custom datasets are real but small — don't overstate them

As of this writing:

- **Custom Rover Grounding Dataset**: one real 5-command session exists
  (`outputs/live_grounding/session_20260914_001821/`) — "silver coin",
  "blue scissors" (correctly picked over a second, white pair of scissors
  in the same frame — a real color-attribute discrimination success),
  "water bottle", "green water bottle", "plaque", all marked SUCCESS. This
  is a genuinely encouraging signal (real object categories outside COCO's
  80 classes, real color discrimination, real background clutter), but
  it's 5 informal commands in one room, not the 200-500-image validated
  benchmark this dataset is meant to become.
- **Custom Rover Tracking Dataset**: the collection infrastructure
  (`src/tracking/`, `scripts/live_grounding.py`, `summarize_tracking_session.py`)
  is built and unit-tested, but zero real sequences have been recorded —
  the Day 4.75 spec's 100-200 sequence test matrix requires a physical
  camera, physical objects, and a human running the session, none of which
  exist in the dev environment this was built in.

Neither of these should be cited as "the rover works" evidence yet. They're
early, real, promising data points — not a validated result.

## Known gaps in the pipeline itself (not just missing data)

- **No promotion path** from a raw `outputs/live_grounding/session_*/` or
  `outputs/live_tracking/tracking_*/` directory into a curated
  `datasets/custom/{grounding,tracking}/` set. Today these are experiment
  run artifacts, not a maintained dataset — someone (or something) still
  needs to review sessions and promote the good ones.
- **No aggregation pipeline** for the Failure/Hard-Negative Dataset. Every
  stage already logs its own failures in its own format (Day 2's
  `failure_analysis.csv`, Day 3.5/3.75's `regressions.csv`,
  `live_grounding.py`'s `failures.csv`) but nothing pulls the interesting
  ones into one place yet.
- **`datasets/splits/` is an empty placeholder** (`__init__.py` only, from
  initial scaffolding). When real splitting logic is built, the rule that
  matters most: split by episode / physical object instance / environment
  / scene configuration — never by randomly shuffling frames from the same
  sequence across train/test, since that leaks the answer.

## A note on the on-disk layout vs. the "clean" recommended layout

The recommended repository layout (raw/custom/generated/processed/splits,
with `refcoco_plus` as a folder name) is a good target for datasets not yet
started. It is **not** what's actually on disk for RefCOCO+ today — the
real, working, tested folder name is `datasets/raw/refcoco/refcoco+/`
(matching the upstream refer-toolkit's own naming), because
`src/data/refcoco.py`'s Day 1 loader depends on that exact path. Don't
rename it to match the clean layout without updating the loader and its
tests to match — the registry documents reality, not aspiration, precisely
so this kind of mismatch doesn't get lost.
