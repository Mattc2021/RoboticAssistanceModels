#!/usr/bin/env bash
# Shared wrapper helpers. Keep tracked even though Python's root lib/ is ignored.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
if [[ -f bin/rover.env ]]; then
    source bin/rover.env
fi
if [[ -n "${PYTHON:-}" ]]; then
    PY="$PYTHON"
elif [[ -n "${VIRTUAL_ENV:-}" ]] && [[ -x "$VIRTUAL_ENV/bin/python" ]]; then
    PY="$VIRTUAL_ENV/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}" ]] && [[ -x "$VIRTUAL_ENV/Scripts/python.exe" ]]; then
    PY="$VIRTUAL_ENV/Scripts/python.exe"
elif [[ -x .venv/bin/python ]]; then
    PY="$ROOT/.venv/bin/python"
elif [[ -x .venv/Scripts/python.exe ]]; then
    PY="$ROOT/.venv/Scripts/python.exe"
elif command -v python3 >/dev/null 2>&1; then
    PY=python3
else
    PY=python
fi
COLLECTION="${COLLECTION:-full_episode_v1}"
CHECKPOINT="${CHECKPOINT:-outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000}"
RECIPE="${RECIPE:-configs/vla/physical_rover_continuous.yaml}"
TELEOP_CONFIG="${TELEOP_CONFIG:-configs/teleop_collection.ros2_rover.yaml}"
EPISODES_DIR="${EPISODES_DIR:-datasets/custom/vla/rover_episodes/$COLLECTION}"
LEROBOT_DIR="${LEROBOT_DIR:-datasets/custom/vla/lerobot/${COLLECTION}_success}"
REPO_ID="${REPO_ID:-rover/${COLLECTION}_success}"
SPLITS="${SPLITS:-datasets/custom/vla/splits/${COLLECTION}_stratified.yaml}"
note() { printf '%s\n' "$*" >&2; }
die() { note "error: $*"; exit 1; }
require_var() { local name="$1"; shift; [[ -n "${!name:-}" ]] || die "$name is required. $*"; }
timestamp() { date +%Y%m%d_%H%M%S; }
is_jetson() { [[ -f /etc/nv_tegra_release ]] || command -v tegrastats >/dev/null 2>&1; }
run() { printf '+ ' >&2; printf '%q ' "$@" >&2; printf '\n' >&2; "$@"; }
usage_from_header() { local file="$1"; [[ -f "$file" ]] || file="$ROOT/bin/$(basename "$file")"; awk 'NR==1 {next} /^#/ {sub(/^# ?/, ""); print; next} {exit}' "$file"; }
