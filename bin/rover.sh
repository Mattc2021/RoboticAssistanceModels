#!/usr/bin/env bash
# Run the live SmolVLA closed-loop controller on the Jetson (scripts/run_rover_vla.py).
#
# Usage:
#   bin/rover.sh dryrun [extra run_rover_vla.py flags...]
#   bin/rover.sh live   [-y] [extra run_rover_vla.py flags...]
#
#   dryrun  Full pipeline (camera -> model -> safety), but /cmd_vel_vla is always zero.
#           Always start here after any change to the checkpoint, config, or code.
#   live    Supervised motion. Always passes --require-deadman, so the rover only moves
#           while the deadman button is held. Asks for confirmation unless -y is given.
#
# Required settings (bin/rover.env or the environment):
#   MAX_LINEAR_VELOCITY, MAX_ANGULAR_VELOCITY   validated limits (no default on purpose)
#   DEADMAN_BUTTON_INDEX                        live mode only
#
# Defaults (override in bin/rover.env or inline, e.g. COMPILE=0 bin/rover.sh dryrun):
#   CHECKPOINT=<Training Cycle 1 step 20000>  INSTRUCTION="find the red shoe"
#   PRECISION=fp16  COMPILE=1  ACTION_MODE=receding_horizon  TELEMETRY=1 (port 8765)
#
# Extra flags are appended last, so they override the defaults above, e.g.
#   bin/rover.sh dryrun --instruction "find the blue cup" --max-steps 200
#
# Every run writes a CSV log to outputs/vla/live/<mode>_<timestamp>.csv.
# At runtime, type a new instruction + Enter in the terminal to change the task.
# Ctrl-C publishes an emergency stop and exits.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

mode="${1:-}"
case "$mode" in
    dryrun|live) shift ;;
    -h|--help|"") usage_from_header "$0"; exit 0 ;;
    *) die "unknown mode '$mode' (expected: dryrun | live). See bin/rover.sh --help" ;;
esac

assume_yes=0
if [[ "${1:-}" == "-y" ]]; then assume_yes=1; shift; fi

INSTRUCTION="${INSTRUCTION:-find the red shoe}"
CAMERA_TOPIC="${CAMERA_TOPIC:-/camera/left/image_raw}"
PRECISION="${PRECISION:-fp16}"
COMPILE="${COMPILE:-1}"
ACTION_MODE="${ACTION_MODE:-receding_horizon}"
TELEMETRY="${TELEMETRY:-1}"
TELEMETRY_PORT="${TELEMETRY_PORT:-8765}"
TELEMETRY_HOST="${TELEMETRY_HOST:-127.0.0.1}"

require_var MAX_LINEAR_VELOCITY  "Use a limit validated on your rover (see bin/rover.env.example)."
require_var MAX_ANGULAR_VELOCITY "Use a limit validated on your rover (see bin/rover.env.example)."
[[ -d "$CHECKPOINT" ]] || die "checkpoint not found: $CHECKPOINT (copy it over, or run 'git lfs pull')"

mkdir -p outputs/vla/live
log_csv="outputs/vla/live/${mode}_$(timestamp).csv"

args=(
    --checkpoint "$CHECKPOINT"
    --recipe "$RECIPE"
    --teleop-config "$TELEOP_CONFIG"
    --instruction "$INSTRUCTION"
    --camera-topic "$CAMERA_TOPIC"
    --max-linear-velocity "$MAX_LINEAR_VELOCITY"
    --max-angular-velocity "$MAX_ANGULAR_VELOCITY"
    --command-timeout 0.5
    --rate-hz 10
    --device cuda
    --precision "$PRECISION"
    --action-execution-mode "$ACTION_MODE"
    --noise-mode fixed
    --noise-seed 42
    --log-csv "$log_csv"
)
[[ "$COMPILE" == "1" ]] && args+=(--compile --compile-mode reduce-overhead --compile-warmup-calls 5)
[[ "$TELEMETRY" == "1" ]] && args+=(--telemetry-server --telemetry-host "$TELEMETRY_HOST" --telemetry-port "$TELEMETRY_PORT")

if [[ "$mode" == "dryrun" ]]; then
    args+=(--dry-run)
else
    require_var DEADMAN_BUTTON_INDEX "Find it with 'ros2 topic echo /joy' while holding the button."
    args+=(--require-deadman --deadman-button-index "$DEADMAN_BUTTON_INDEX")
    if [[ "$assume_yes" != "1" ]]; then
        cat >&2 <<EOF

  LIVE MOTION. Limits: ${MAX_LINEAR_VELOCITY} m/s, ${MAX_ANGULAR_VELOCITY} rad/s, deadman button ${DEADMAN_BUTTON_INDEX}.
  Before continuing, check that:
    - a dry run with this checkpoint and config looked sane
    - wheels are up, or the floor area is clear
    - joystick override through twist_mux works, and someone is holding the deadman
EOF
        read -r -p "  Continue? [y/N] " reply
        [[ "$reply" =~ ^[Yy]$ ]] || die "aborted"
    fi
fi

[[ "$COMPILE" == "1" ]] && note "torch.compile is on: the first inference call takes ~100 s; output stays zero until ARMED."
[[ "$TELEMETRY" == "1" ]] && note "telemetry at $TELEMETRY_HOST:$TELEMETRY_PORT; use an SSH tunnel for remote monitoring (SECURITY.md)"
note "logging to $log_csv"

run "$PY" scripts/run_rover_vla.py "${args[@]}" "$@"
