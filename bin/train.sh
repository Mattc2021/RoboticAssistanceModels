#!/usr/bin/env bash
# Fine-tune SmolVLA on a rover LeRobot dataset (scripts/train_rover_vla.py).
#
# Usage:
#   bin/train.sh <run_name> [extra train_rover_vla.py flags...]
#
# Defaults reproduce the Training Cycle 1 best run (full_episode_v1_loss_weighted_run1):
#   --recipe configs/vla/physical_rover_continuous.yaml   (chunk 10, lr 1e-4, smolvla optimizer,
#                                                          padded action dims masked)
#   --steps 20000 --batch-size 4 --seed 42 --zero-omega-weight 3.0 --log-action-dim-loss
#   --checkpoint-steps 5000,10000,15000,17500,20000
#
# Dataset paths come from COLLECTION (default full_episode_v1); see bin/build-dataset.sh.
# Output goes to outputs/vla/training/<run_name>/.
#
# Examples:
#   bin/train.sh cycle2_run1
#   STEPS=2500 bin/train.sh quick_check --checkpoint-steps 2500
#   bin/train.sh cycle2_run1 --resume-from outputs/vla/training/cycle2_run1/checkpoint_step_10000
#
# A 20k-step run takes about 5 hours on an RTX 3090 Ti.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

case "${1:-}" in -h|--help|"") usage_from_header "$0"; exit 0 ;; esac
run_name="$1"; shift
[[ "$run_name" != --* ]] || die "first argument must be a run name, got '$run_name'"

STEPS="${STEPS:-20000}"
BATCH_SIZE="${BATCH_SIZE:-4}"
CHECKPOINT_STEPS="${CHECKPOINT_STEPS:-5000,10000,15000,17500,20000}"
output="outputs/vla/training/$run_name"

[[ -d "$LEROBOT_DIR" ]] || die "dataset not found: $LEROBOT_DIR (run bin/build-dataset.sh, or set COLLECTION)"
[[ -f "$SPLITS" ]] || die "split manifest not found: $SPLITS"
if [[ -e "$output" && " $* " != *" --resume-from "* ]]; then
    die "$output already exists; pick a new run name or pass --resume-from <checkpoint_dir>"
fi

run "$PY" scripts/train_rover_vla.py \
    --recipe "$RECIPE" \
    --dataset-root "$LEROBOT_DIR" --repo-id "$REPO_ID" --splits "$SPLITS" \
    --output "$output" \
    --steps "$STEPS" --batch-size "$BATCH_SIZE" --seed 42 \
    --zero-omega-weight 3.0 --log-action-dim-loss \
    --checkpoint-steps "$CHECKPOINT_STEPS" \
    "$@"

note "next: bin/evaluate.sh $output/checkpoint_step_${STEPS}"
