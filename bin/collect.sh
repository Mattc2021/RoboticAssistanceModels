#!/usr/bin/env bash
# Record teleoperation demonstrations from the physical rover (scripts/collect_rover_dataset.py).
#
# Usage:
#   bin/collect.sh                 # collect with $TELEOP_CONFIG (default: the ROS2 rover config)
#   bin/collect.sh --preflight-only
#
# Raw sessions are written to datasets/raw/teleop/<session_id>/ and never modified afterwards.
# Next step: bin/promote.sh datasets/raw/teleop/<session_id>
# Recording rules and the field-day checklist are in docs/teleop_collection.md.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

case "${1:-}" in -h|--help) usage_from_header "$0"; exit 0 ;; esac

run "$PY" scripts/collect_rover_dataset.py --config "$TELEOP_CONFIG" "$@"
