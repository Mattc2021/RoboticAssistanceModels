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
of Day 4.75), and the Failure/Hard-Negative Dataset (collecting as of Day
5, once the aggregation pipeline was built — see below).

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
  benchmark this dataset is meant to become. It has been promoted (Day 5)
  into `datasets/custom/grounding/` and passes `validate_data.py` with 0
  errors/0 warnings.
- **Custom Rover Tracking Dataset**: the collection infrastructure
  (`src/tracking/`, `scripts/live_grounding.py`, `summarize_tracking_session.py`)
  is built and unit-tested, but zero real sequences have been recorded —
  the Day 4.75 spec's 100-200 sequence test matrix requires a physical
  camera, physical objects, and a human running the session, none of which
  exist in the dev environment this was built in. The Day 5 promotion path
  (`promote_tracking_session`) exists and is verified against a synthetic
  fixture, but has not promoted any real sequences because none exist yet.

Neither of these should be cited as "the rover works" evidence yet. They're
early, real, promising data points — not a validated result.

## Day 5: promotion, hard-negative aggregation, and validation

Day 5 built the data infrastructure layer that turns the raw experiment
outputs above into curated, versioned datasets — **without touching any of
the Day 4/4.75 perception code that produces those outputs.**
`src/tracking/`, `src/grounding/`, and `scripts/live_grounding.py`'s core
pipeline stayed untouched; Day 5 code only reads their output files
(`frames.csv`, `events.csv`, `session_log.csv`, `failures.csv`,
`config.yaml`) and may import their already-stable functions read-only
(e.g. `extract_target_noun`).

**Promotion** (`scripts/promote_session.py`, backed by `src/data/promotion.py`)
turns one raw session directory into rows in a persistent dataset:
- Raw `outputs/` directories are treated as **immutable** — promotion only
  ever reads from a session directory, never writes into it.
- IDs are **deterministic**, not random (`make_stable_id`, a truncated
  SHA256 of the record's identifying fields) — re-running promotion on the
  same session produces the exact same IDs, which is what makes promotion
  **idempotent**: running it twice on the same session yields the same
  record count, not duplicates.
- Malformed data is **never silently repaired**. A bad bounding box (e.g.
  `x2 < x1`) is reported as a warning and the record is written with that
  field empty — never coordinate-swapped, clamped, or guessed.
- `--dry-run` reports what would be written without writing anything;
  `--media-mode reference` (default) stores a cheap `path#frame_index=N`
  pointer into the source video rather than copying frames, `--media-mode
  copy` extracts the actual frame via OpenCV, falling back to a warning if
  extraction fails rather than crashing the whole promotion.

**Hard-negative aggregation** (`scripts/aggregate_failures.py`, backed by
`src/data/hard_negatives.py`) scans every known failure-log format across
every project stage (Day 2's `failure_analysis.csv`, Day 3.5/3.75's
`regressions(_v2).csv`, Day 4's `session_log.csv` FAILURE rows, Day 4.75's
`failures.csv`) and normalizes each stage's own vocabulary into one shared
canonical taxonomy (`NO_DETECTION`, `WRONG_INSTANCE`, `WRONG_CATEGORY`,
`SPATIAL_FAILURE`, `ATTRIBUTE_FAILURE`, `ORDINAL_FAILURE`, `BAD_BOX`,
`PARTIAL_PARSE`, `TRACKING_LOSS`, `IDENTITY_SWITCH`,
`REACQUISITION_FAILURE`, `UNKNOWN`) while preserving each record's
original label. The same underlying failure independently observed by more
than one stage (e.g. RefCOCO image 391229, "the goat on the right", showed
up in both the Day 3.5 and Day 3.75 regression runs) is merged into **one**
canonical record carrying both stages in `observed_in`, instead of being
counted twice.

Real run against this repo's actual `outputs/`: **145 hard negatives**, 13
of them merged from more than one stage. 118/145 canonicalize to `UNKNOWN`
— that's correct, not a bug: most of Day 3.5's 126 regression rows were
never manually root-caused with a `failure_reason` in the first place (only
~7-13 were, during the original Day 3.5/3.75 analysis work).

**Validation** (`scripts/validate_data.py`, backed by `src/data/validation.py`)
checks a promoted dataset for: malformed bounding boxes, missing media
files, duplicate IDs (a WARNING if the duplicate rows are identical,
an ERROR if they conflict), and tracking-sequence continuity — a target
temporarily going out of view mid-sequence is allowed, but a `target_id`
change, a prompt change, or a non-monotonic timestamp within what's
supposed to be one continuous sequence is an ERROR. `--summary` prints
per-dataset-type statistics (sequence/frame/sample counts, category
diversity, occlusion/reacquisition/identity-switch rates for tracking).
**The registry's `status` field is never hand-edited to `VALIDATED`** —
only a clean `validate_data.py` run determines that.

**Splitting** (`scripts/create_splits.py`, backed by `src/data/splitting.py`)
assigns whole **group-key values** (`sequence_id`, `session_id`,
`environment_id`, `object_instance_id`, or `sample_id`) to a split via a
deterministic SHA256-based hash fraction — never a per-record coin flip.
Every record sharing a group key is guaranteed to land in the same split,
so frames from one tracking sequence can never be split across
train/val/test (the failure mode that would otherwise leak the answer,
since adjacent frames of the same sequence are nearly identical).

Everything above was exercised end-to-end against a synthetic fixture
(`tests/fixtures/live_tracking/nominal/`, covering acquisition, tracking,
temporary loss, reacquisition, and an identity switch — fixtures are for
software verification only, not fabricated experimental results) and
separately against this repo's real `outputs/` data for the grounding and
hard-negative pipelines specifically. 52 new tests
(`tests/data/test_stable_ids.py`, `test_promotion.py`, `test_validation.py`,
`test_hard_negatives.py`, `test_splitting.py`); 232 total with zero
regressions to the existing 180.

**Remaining gap, unchanged by Day 5**: zero real tracking sequences exist
to promote, since the Day 4.75 physical test scene still hasn't been run
(see the Day 4.75 section above) — the tracking promotion/validation path
is verified in software only until that happens.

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
