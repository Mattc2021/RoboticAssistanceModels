#!/usr/bin/env bash
# Start the remote monitoring dashboard on a second machine (scripts/vla_dashboard.py).
#
# Usage:
#   bin/dashboard.sh [ROVER_HOST] [extra vla_dashboard.py flags...]
#
# ROVER_HOST is the telemetry endpoint (localhost through an SSH tunnel is recommended).
# It can also come from bin/rover.env. See SECURITY.md.
# The rover side must be running with telemetry on (bin/rover.sh does this by default).
# Then open http://localhost:${DASHBOARD_PORT:-8050} in a browser.
#
# The dashboard shows telemetry and lets you change the instruction. It cannot drive
# the rover, and it never gates rover safety.
#
# Examples:
#   bin/dashboard.sh 127.0.0.1
#   bin/dashboard.sh 127.0.0.1 --save-csv outputs/vla/live/dashboard.csv
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

case "${1:-}" in -h|--help) usage_from_header "$0"; exit 0 ;; esac
if [[ -n "${1:-}" && "${1:-}" != --* ]]; then ROVER_HOST="$1"; shift; fi

require_var ROVER_HOST "Pass the Jetson's IP as the first argument or set ROVER_HOST in bin/rover.env."
DASHBOARD_PORT="${DASHBOARD_PORT:-8050}"
DASHBOARD_HOST="${DASHBOARD_HOST:-127.0.0.1}"
TELEMETRY_PORT="${TELEMETRY_PORT:-8765}"

note "dashboard: http://localhost:$DASHBOARD_PORT  (rover: $ROVER_HOST:$TELEMETRY_PORT)"
run "$PY" scripts/vla_dashboard.py \
    --rover-host "$ROVER_HOST" --rover-port "$TELEMETRY_PORT" \
    --dashboard-host "$DASHBOARD_HOST" --dashboard-port "$DASHBOARD_PORT" \
    "$@"
