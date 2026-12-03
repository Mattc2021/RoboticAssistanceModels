#!/usr/bin/env bash
# Benchmark SmolVLA inference latency and memory for a checkpoint.
#
# Usage:
#   bin/benchmark.sh [short|full] [extra benchmark flags...]
#
# Detects the platform: on a Jetson it runs scripts/benchmark_smolvla_jetson.py (tegrastats,
# unified memory), anywhere else it runs scripts/benchmark_smolvla_windows.py (nvidia-smi).
#
#   short  50 iterations, 5 warmup (default; a couple of minutes)
#   full   500 iterations, 25 warmup
#
# Uses a sample from the rover's own LeRobot dataset ($COLLECTION), because the scripts'
# default dataset is a 6-DOF arm that the rover checkpoint correctly refuses.
#
# Jetson only, settings from bin/rover.env or inline:
#   PRECISION=fp16|fp32 (default fp16)   COMPILE=1 adds torch.compile + an eager comparison
#
# Output: outputs/vla/benchmarks/<label>/summary.json
# Compare runs with:
#   python scripts/compare_benchmark_summaries.py --summary a=<dir_a>/summary.json --summary b=<dir_b>/summary.json
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

size="short"
case "${1:-}" in
    -h|--help) usage_from_header "$0"; exit 0 ;;
    short|full) size="$1"; shift ;;
esac
if [[ "$size" == "full" ]]; then iters=500; warmup=25; else iters=50; warmup=5; fi

[[ -d "$CHECKPOINT" ]] || die "checkpoint not found: $CHECKPOINT"
ckpt_tag="$(basename "$(dirname "$CHECKPOINT")")_$(basename "$CHECKPOINT")"

dataset_args=()
if [[ -d "$LEROBOT_DIR" ]]; then
    dataset_args=(--repo-id "$REPO_ID" --dataset-root "$LEROBOT_DIR")
else
    note "warning: $LEROBOT_DIR not found; the benchmark's default dataset will not match a rover checkpoint"
fi

if is_jetson; then
    PRECISION="${PRECISION:-fp16}"
    COMPILE="${COMPILE:-0}"
    extra=(--precision "$PRECISION" --monitor-interval-ms 500)
    label="${ckpt_tag}_orin_${PRECISION}"
    if [[ "$COMPILE" == "1" ]]; then
        extra+=(--compile --compile-mode reduce-overhead --compare-to-eager --compare-iterations 10 --noise-seed 42)
        label+="_compile"
        warmup=10
    fi
    label+="_${size}"
    run "$PY" scripts/benchmark_smolvla_jetson.py \
        --checkpoint "$CHECKPOINT" "${dataset_args[@]}" \
        --mode both --iterations "$iters" --warmup "$warmup" \
        "${extra[@]}" \
        --label "$label" --output "outputs/vla/benchmarks/$label" \
        "$@"
else
    label="${ckpt_tag}_desktop_${size}"
    run "$PY" scripts/benchmark_smolvla_windows.py \
        --checkpoint "$CHECKPOINT" "${dataset_args[@]}" \
        --mode both --iterations "$iters" --warmup "$warmup" \
        --label "$label" --output "outputs/vla/benchmarks/$label" \
        "$@"
fi
note "results: outputs/vla/benchmarks/$label/summary.json"
