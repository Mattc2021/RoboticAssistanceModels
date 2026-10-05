"""Single development-laptop entry point for rover teleoperation collection.

    python scripts/collect_rover_dataset.py --config configs/teleop_collection.yaml

Runs preflight first. Collection does not start unless every REQUIRED source
passes. Raw data is written immutably under datasets/raw/teleop/<session_id>/
and is NOT converted to RoverEpisode here -- run scripts/promote_teleop_dataset.py
afterwards.

Exit codes: 0 session completed, 2 blocked by preflight or configuration.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla.teleop.config import DEFAULT_TELEOP_CONFIG, TeleopConfigError, load_teleop_config
from vla.teleop.session import CollectionSession, run_preflight, write_session_summary
from vla.teleop.terminal import TerminalController, status_line


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_TELEOP_CONFIG)
    parser.add_argument("--preflight-only", action="store_true", help="run preflight and exit")
    args = parser.parse_args()

    try:
        loaded = load_teleop_config(args.config)
    except TeleopConfigError as exc:
        print(f"CONFIGURATION ERROR: {exc}")
        return 2

    report = run_preflight(loaded.collection, loaded.sources, config_errors=tuple(loaded.config_errors))
    print(report.render())
    if not report.ready:
        print("\nCollection blocked. Fix every FAIL row above, then run again.")
        return 2
    if args.preflight_only:
        return 0

    session = CollectionSession(loaded.collection, loaded.sources)
    print(f"\nSession {session.session_id} started. Raw data: {session.session_dir}")
    print("Keys: N new episode | S start | E end | K success | F failure | A abort | Q quit | X (ESTOP not available)\n")

    running = True
    last_status_print = 0.0

    def pump_loop() -> None:
        nonlocal last_status_print
        while running:
            status = session.pump() if session.episode_state == "RECORDING" else {}
            now = time.monotonic()
            if status and now - last_status_print >= 2.0:
                print(status_line(session, status))
                last_status_print = now
            time.sleep(0.005)

    pump_thread = threading.Thread(target=pump_loop, name="pump", daemon=True)
    pump_thread.start()

    controller = TerminalController(session, ask=input)
    try:
        while True:
            try:
                key = input("> ")
            except EOFError:
                key = "Q"
            result = controller.handle(key)
            print(result.message)
            if not result.keep_running:
                break
    except KeyboardInterrupt:
        print("\nInterrupted. Closing the session safely (partial episode kept, labelled unlabeled).")
        session.quit()
    finally:
        running = False
        pump_thread.join(timeout=5)
        if session.episode_state != "NONE":
            session.quit()
        summary = write_session_summary(session.session_dir)
        print(f"\nSession summary written to {session.session_dir / 'session_summary.json'}")
        print(f"Episodes: {summary['total_episodes']}  success={summary['successful_episodes']} "
              f"failure={summary['failed_episodes']} abort={summary['aborted_episodes']} "
              f"unlabeled={summary['unlabeled_episodes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
