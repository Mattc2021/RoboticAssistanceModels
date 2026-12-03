#!/usr/bin/env bash
# Run the pytest suite.
#
# Usage:
#   bin/test.sh [fast|vla|teleop|jetson|ros2|all] [extra pytest args...]
#
#   fast    default; no GPU, network, camera, or ROS2 needed (about 1,350 tests)
#   vla     real SmolVLA download + GPU forward passes (slow)
#   teleop  needs a real camera / teleop device
#   jetson  needs a real Jetson (tegrastats, JetPack CUDA)
#   ros2    needs a live ROS2 graph with the rover's nodes
#   all     every test, no marker filter
#
# Examples:
#   bin/test.sh
#   bin/test.sh fast tests/vla/test_run_rover_vla.py -q
#   bin/test.sh fast -k dashboard
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

suite="fast"
case "${1:-}" in
    -h|--help) usage_from_header "$0"; exit 0 ;;
    fast|vla|teleop|jetson|ros2|all) suite="$1"; shift ;;
esac

case "$suite" in
    fast)   marker=() ;;  # pyproject.toml's addopts already excludes the hardware markers
    vla)    marker=(-m vla_integration) ;;
    teleop) marker=(-m teleop_hardware) ;;
    jetson) marker=(-m jetson_hardware) ;;
    ros2)   marker=(-m ros2_hardware) ;;
    all)    marker=(-m "") ;;
esac

run "$PY" -m pytest "${marker[@]}" "$@"
