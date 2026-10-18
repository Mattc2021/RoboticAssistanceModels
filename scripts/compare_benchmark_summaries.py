"""Compare two or more SmolVLA benchmark summary.json files (Windows/RTX
and/or Jetson) side by side, using only the metrics that genuinely mean the
same thing on both platforms (latency, finite-output rate, process/total
CPU, GPU utilization, power in watts, peak process RAM). Platform-specific
memory concepts (RTX VRAM vs. Jetson's unified RAM) are never compared --
see src/vla/benchmark.py:extract_comparable_metrics and docs/vla.md.

    python scripts/compare_benchmark_summaries.py \\
        --summary rtx_3090ti=outputs/vla/benchmarks/smolvla_3090ti/summary.json \\
        --summary orin_nano=outputs/vla/benchmarks/smolvla_orin_nano/summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla.benchmark import compare_benchmark_summaries


def _parse_summary_arg(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(f"--summary must be label=path, got {raw!r}")
    label, path = raw.split("=", 1)
    return label, Path(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", action="append", type=_parse_summary_arg, required=True,
                       dest="summaries", metavar="LABEL=PATH", help="repeatable; e.g. --summary rtx_3090ti=path/to/summary.json")
    parser.add_argument("--output", type=Path, default=None, help="optional path to also write the comparison as JSON")
    args = parser.parse_args()

    loaded: dict[str, dict] = {}
    for label, path in args.summaries:
        if not path.is_file():
            print(f"Summary not found for {label!r}: {path}")
            return 2
        loaded[label] = json.loads(path.read_text(encoding="utf-8"))

    comparison = compare_benchmark_summaries(loaded)

    labels = list(loaded)
    header = f"{'metric':<40}" + "".join(f"{label:>18}" for label in labels)
    print(header)
    print("-" * len(header))
    for metric, by_label in comparison.items():
        row = f"{metric:<40}"
        for label in labels:
            value = by_label.get(label)
            text = "N/A" if value is None else (f"{value:.3f}" if isinstance(value, float) else str(value))
            row += f"{text:>18}"
        print(row)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(comparison, indent=2, default=str), encoding="utf-8")
        print(f"\nWrote {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
