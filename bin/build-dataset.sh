#!/usr/bin/env bash
# Turn promoted RoverEpisodes into a trainable LeRobot dataset plus a stratified split.
#
# Usage:
#   bin/build-dataset.sh [--overwrite]
#
# Uses COLLECTION (default full_episode_v1) to derive every path:
#   input   datasets/custom/vla/rover_episodes/<COLLECTION>
#   output  datasets/custom/vla/lerobot/<COLLECTION>_success      repo id rover/<COLLECTION>_success
#   splits  datasets/custom/vla/splits/<COLLECTION>_stratified.yaml
#
# Steps:
#   1. validate_vla_dataset.py --dataset --teleop     (stops here if any episode is invalid)
#   2. build_success_only_vla_dataset.py              (keeps episodes with success: true only)
#   3. create_stratified_vla_splits.py                (whole-episode train/val/test split)
#   4. analyze_vla_action_distribution.py             (action-balance report, for review)
#
# Next step: bin/train.sh <run_name>
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

case "${1:-}" in -h|--help) usage_from_header "$0"; exit 0 ;; esac
overwrite=()
[[ "${1:-}" == "--overwrite" ]] && overwrite=(--overwrite)

[[ -d "$EPISODES_DIR" ]] || die "no promoted episodes at $EPISODES_DIR (run bin/promote.sh first)"
[[ -e "$LEROBOT_DIR" && ${#overwrite[@]} -eq 0 ]] && die "$LEROBOT_DIR already exists (pass --overwrite to rebuild)"

note "1/4 validate $EPISODES_DIR"
run "$PY" scripts/validate_vla_dataset.py --path "$EPISODES_DIR" --dataset --teleop \
    --teleop-config "$TELEOP_CONFIG" --vla-config configs/vla.physical_rover.yaml

note "2/4 build success-only LeRobot dataset -> $LEROBOT_DIR"
run "$PY" scripts/build_success_only_vla_dataset.py \
    --episodes-dir "$EPISODES_DIR" --repo-id "$REPO_ID" --output "$LEROBOT_DIR" "${overwrite[@]}"

note "3/4 stratified split -> $SPLITS"
mkdir -p "$(dirname "$SPLITS")"
run "$PY" scripts/create_stratified_vla_splits.py \
    --dataset-root "$LEROBOT_DIR" --repo-id "$REPO_ID" --output "$SPLITS"

note "4/4 action distribution report"
run "$PY" scripts/analyze_vla_action_distribution.py \
    --dataset-root "$LEROBOT_DIR" --repo-id "$REPO_ID" --splits "$SPLITS" \
    --output "outputs/vla/analysis/action_distribution/${COLLECTION}_success"

note "done. next: COLLECTION=$COLLECTION bin/train.sh <run_name>"
