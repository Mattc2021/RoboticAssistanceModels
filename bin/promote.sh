#!/usr/bin/env bash
# Promote one or more raw teleop sessions into canonical RoverEpisodes (schema 3.0).
#
# Usage:
#   bin/promote.sh <raw_session_dir> [<raw_session_dir> ...]
#
# Episodes are added to datasets/custom/vla/rover_episodes/$COLLECTION
# (COLLECTION defaults to full_episode_v1; set COLLECTION=my_new_set to start a new one).
# Each session gets an alignment_report.json. Raw sessions are never modified.
# Promoting several sessions into the same COLLECTION accumulates their episodes.
#
# Example:
#   COLLECTION=shoes_v2 bin/promote.sh datasets/raw/teleop/session_20261201_*
#
# Next step: bin/build-dataset.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

case "${1:-}" in -h|--help|"") usage_from_header "$0"; exit 0 ;; esac

note "collection: $COLLECTION -> $EPISODES_DIR"
status=0
for session in "$@"; do
    [[ -d "$session" ]] || die "not a directory: $session"
    # promote_teleop_dataset.py exits 1 if some episodes were rejected (with reasons) and 2 if none
    # were promoted. Keep going through the remaining sessions and report at the end.
    run "$PY" scripts/promote_teleop_dataset.py \
        --session "$session" --output "$EPISODES_DIR" --config "$TELEOP_CONFIG" || status=$?
done

[[ "$status" -eq 0 ]] || note "some episodes were rejected; check each session's alignment_report.json"
note "next: COLLECTION=$COLLECTION bin/build-dataset.sh"
exit "$status"
