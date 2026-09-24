"""Day 6.0 VLA smoke-test CLI.

    python scripts/vla_smoke_test.py --preflight
    python scripts/vla_smoke_test.py --run
    python scripts/vla_smoke_test.py --checkpoint outputs/vla/smoke_tests/<run>/checkpoint --inference-only
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla.config import load_vla_config
from vla.environment import print_preflight_report, run_preflight
from vla.smoke_test import run_inference_only, run_smoke_test, write_summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--inference-only", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    config = load_vla_config()

    if args.preflight:
        report = run_preflight(config)
        print_preflight_report(report)
        return 0 if report.ready else 1

    if args.inference_only:
        if args.checkpoint is None:
            parser.error("--inference-only requires --checkpoint")
        result = run_inference_only(args.checkpoint, config.reference_dataset_repo_id, config)
        print(f"Action shape: {result['action_shape']}")
        print(f"Action dtype: {result['action_dtype']}")
        print(f"Example action: {result['example_action']}")
        print(f"Inference latency: {result['latency_ms']:.1f}ms")
        print(f"Checkpoint load time: {result['load_time_s']:.2f}s")
        return 0

    if args.run:
        run_name = args.output or (ROOT / "outputs" / "vla" / "smoke_tests" / f"smoke_test_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}")
        summary = run_smoke_test(config, run_name)
        write_summary(summary, run_name / "summary.json")
        print(f"\nSummary written: {run_name / 'summary.json'}")
        if summary.errors:
            print("\nErrors:")
            for e in summary.errors:
                print(f"  - {e}")
        return 0 if summary.ok else 1

    parser.error("one of --preflight, --run, or --inference-only is required")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
