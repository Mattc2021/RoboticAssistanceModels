"""Terminal episode control for field collection.

Key map (the spec's keys, plus one addition noted below):

    N  new episode (prompts for instruction, category, instance, environment, notes)
    S  start recording
    E  end episode (stops recording; outcome still needs a label)
    K  mark SUCCESS         <- addition: the spec lists no key for success
    F  mark FAILURE + reason
    A  abort episode (keeps partial raw data, labelled ABORT)
    X  emergency stop -- DISABLED: no software ESTOP exists in this repository
    Q  quit session safely

Input and output are injected so every transition can be tested without a
terminal.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from vla.teleop.schemas import EventType
from vla.teleop.session import CollectionSession


@dataclass
class KeyResult:
    message: str
    keep_running: bool = True


class TerminalController:
    def __init__(self, session: CollectionSession, *, ask: Callable[[str], str], say: Callable[[str], None] = print):
        self.session = session
        self.ask = ask
        self.say = say

    def handle(self, key: str) -> KeyResult:
        key = (key or "").strip().upper()[:1]
        try:
            if key == "N":
                return self._new_episode()
            if key == "S":
                self.session.start_recording()
                return KeyResult(f"recording {self.session.recorder.metadata.episode_id}")
            if key == "E":
                self.session.end_episode()
                return KeyResult("recording stopped. Mark the outcome: K (success), F (failure), or A (abort)")
            if key == "K":
                self.session.annotate_outcome(EventType.EPISODE_SUCCESS)
                return KeyResult("episode marked SUCCESS")
            if key == "F":
                reason = self.ask("Failure reason > ").strip()
                if not reason:
                    return KeyResult("a failure reason is required; episode left open")
                self.session.annotate_outcome(EventType.EPISODE_FAILURE, reason)
                return KeyResult(f"episode marked FAILURE: {reason}")
            if key == "A":
                reason = self.ask("Abort reason (optional) > ").strip()
                self.session.abort_episode(reason)
                return KeyResult("episode ABORTED (partial raw data kept, nothing deleted)")
            # TODO(SAFETY): No software ESTOP exists, so X stays disabled. Unblocked only by a
            # hardware/safety decision on an emergency-stop interface, reviewed before any use.
            if key == "X":
                return KeyResult(
                    "ESTOP is not available in this configuration. There is no software emergency stop. "
                    "Use the team's physical E-stop process."
                )
            if key == "Q":
                summary = self.session.quit()
                return KeyResult(f"session closed: {summary['total_episodes']} episode(s)", keep_running=False)
            return KeyResult("unknown key. Use N, S, E, K, F, A, Q (X is disabled)")
        except RuntimeError as exc:
            return KeyResult(f"not allowed right now: {exc}")

    def _new_episode(self) -> KeyResult:
        if self.session.episode_state in ("RECORDING", "STOPPED_PENDING_OUTCOME"):
            return KeyResult("finish the current episode first (E, then K/F/A)")
        instruction = self.ask("Instruction > ").strip()
        category = self.ask("Object category > ").strip()
        instance = self.ask("Object instance id (optional) > ").strip() or None
        environment = self.ask("Environment / location > ").strip()
        notes = self.ask("Notes (optional) > ").strip()
        try:
            episode_id = self.session.define_episode(
                instruction=instruction, object_category=category, environment_id=environment,
                object_instance_id=instance, notes=notes,
            )
        except ValueError as exc:
            return KeyResult(f"episode not created: {exc}")
        return KeyResult(f"episode {episode_id} defined. Press S to start recording")


def status_line(session: CollectionSession, status: dict) -> str:
    if not status:
        return ""
    dropped = status.get("dropped", {})
    dropped_total = sum(dropped.values()) if dropped else 0
    cmd = status.get("latest_command")
    cmd_text = ", ".join(f"{k}={v:.3f}" for k, v in cmd.items()) if cmd else "none yet"
    state_ts = status.get("latest_state_ts")
    state_text = f"{state_ts:.2f}" if state_ts is not None else "none yet"
    return (
        f"[REC {status.get('episode_id')}] frames L={status.get('offered_frames_front_left', 0)} "
        f"R={status.get('offered_frames_front_right', 0)} dropped={dropped_total} "
        f"| latest command: {cmd_text} | latest state ts: {state_text}"
    )
