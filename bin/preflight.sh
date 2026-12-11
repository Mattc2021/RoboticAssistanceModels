#!/usr/bin/env bash
# Check that this machine is ready to run the rover: Python env, checkpoint, and ROS2 graph.
#
# Usage:
#   bin/preflight.sh            # everything (run on the Jetson with the rover stack up)
#   bin/preflight.sh --no-ros   # Python, CUDA, and checkpoint only (any machine)
#
# Checks, in order:
#   1. torch imports and CUDA is available
#   2. lerobot and the project's vla package import
#   3. the checkpoint directory exists and is not an un-pulled Git LFS pointer
#   4. rclpy imports                                  (skipped with --no-ros)
#   5. scripts/check_ros2_rover_interfaces.py         (skipped with --no-ros)
#   6. scripts/collect_rover_dataset.py --preflight-only against $TELEOP_CONFIG
#
# Read-only: it never publishes a command or changes any configuration.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

case "${1:-}" in -h|--help) usage_from_header "$0"; exit 0 ;; esac
with_ros=1
[[ "${1:-}" == "--no-ros" ]] && with_ros=0

failures=0
check_log="$(mktemp)"
trap 'rm -f "$check_log"' EXIT
check() {
    local label="$1"; shift
    if "$@" >"$check_log" 2>&1; then
        echo "  [ OK ] $label"
    else
        echo "  [FAIL] $label"
        tail -n 5 "$check_log" | sed 's/^/         /'
        failures=$((failures + 1))
    fi
}

note "python: $PY"
check "torch imports, CUDA available" \
    "$PY" -c "import torch, sys; print(torch.__version__); sys.exit(0 if torch.cuda.is_available() else 1)"
check "lerobot imports" "$PY" -c "import lerobot"
check "project vla package imports" "$PY" -c "import sys; sys.path.insert(0, 'src'); import vla"

checkpoint_ok() {
    [[ -f "$CHECKPOINT/config.json" && -f "$CHECKPOINT/model.safetensors" ]] || return 1
    # An LFS pointer file is ~130 bytes; the real weights are hundreds of MB.
    local size; size=$(wc -c <"$CHECKPOINT/model.safetensors")
    [[ "$size" -gt 1000000 ]] || { echo "model.safetensors is ${size} bytes; run 'git lfs pull'"; return 1; }
}
check "checkpoint present: $CHECKPOINT" checkpoint_ok

if [[ "$with_ros" == "1" ]]; then
    check "rclpy imports (source /opt/ros/<distro>/setup.bash first)" "$PY" -c "import rclpy"
    note "ROS2 interface diagnostic"
    run "$PY" scripts/check_ros2_rover_interfaces.py || failures=$((failures + 1))
    note "collection preflight ($TELEOP_CONFIG)"
    run "$PY" scripts/collect_rover_dataset.py --config "$TELEOP_CONFIG" --preflight-only || failures=$((failures + 1))
fi

echo
if [[ "$failures" -eq 0 ]]; then note "preflight passed"; else die "preflight: $failures check(s) failed"; fi
