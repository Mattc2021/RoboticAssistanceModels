#!/usr/bin/env bash
# Offline evaluation of a checkpoint on held-out episodes, plus the predicted-vs-expert report.
#
# Usage:
#   bin/evaluate.sh [CHECKPOINT_DIR] [extra evaluate_rover_vla.py flags...]
#
# CHECKPOINT_DIR defaults to $CHECKPOINT (the current best). SPLIT selects the episodes
# (test | validation | train; default test). Uses fixed noise (seed 42) for repeatable numbers.
#
# Output: outputs/vla/evaluation/<run>_<checkpoint>_<split>/
#   summary.json, failure_analysis.csv, prediction_analysis/ (HTML plots + confusion matrices)
#
# Examples:
#   bin/evaluate.sh
#   bin/evaluate.sh outputs/vla/training/cycle2_run1/checkpoint_step_20000
#   SPLIT=train bin/evaluate.sh     # fit-vs-generalize check on the training episodes
#   bin/evaluate.sh "$CHECKPOINT" --num-noise-samples 30    # stochastic robustness
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

case "${1:-}" in -h|--help) usage_from_header "$0"; exit 0 ;; esac
if [[ -n "${1:-}" && "${1:-}" != --* ]]; then CHECKPOINT="$1"; shift; fi
SPLIT="${SPLIT:-test}"

[[ -d "$CHECKPOINT" ]] || die "checkpoint not found: $CHECKPOINT"
[[ -d "$LEROBOT_DIR" ]] || die "dataset not found: $LEROBOT_DIR (set COLLECTION)"

ckpt_name="$(basename "$CHECKPOINT")"
run_name="$(basename "$(dirname "$CHECKPOINT")")"
output="outputs/vla/evaluation/${run_name}_${ckpt_name}_${SPLIT}"

run "$PY" scripts/evaluate_rover_vla.py \
    --recipe "$RECIPE" \
    --checkpoint "$CHECKPOINT" \
    --dataset-root "$LEROBOT_DIR" --repo-id "$REPO_ID" --splits "$SPLITS" \
    --eval-split "$SPLIT" \
    --noise-mode fixed --noise-seed 42 \
    --output "$output" \
    "$@"

run "$PY" scripts/analyze_vla_predictions.py --evaluation-dir "$output"
note "results: $output"
