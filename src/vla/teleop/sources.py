"""Hardware/data-source boundaries for teleop collection.

Collection code depends only on the abstract classes below. Concrete
transports are added per interface, and only where the repository already
defines the protocol. Today that is:

    * WebcamDevCameraSource -- the laptop webcam path already used by
      scripts/live_grounding.py (cv2.VideoCapture). DEV ONLY: it is not the
      rover's IMX219 CSI camera and is labelled as such everywhere.

Everything else is either a deliberately unconfigured placeholder (which
fails preflight, so collection cannot start against real hardware that was
never wired) or an in-memory replay/mock used by tests and dry runs.

Unknown interfaces (rover telemetry transport, teleop input API, motor
command interface and its units, IMX219 sensor mapping) are NOT invented
here. See docs/teleop_collection.md for the questions that must be answered
before the corresponding placeholder can be replaced.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Mapping, Optional

import numpy as np

# TODO(HARDWARE): Replace the Unconfigured* placeholders below with real adapters for the
# front-left camera (IMX219 CSI transport and sensor mapping), robot telemetry, teleop input,
# and the motor command interface. Blocked until hardware open questions 1-6 in
# docs/teleop_collection.md are answered. Unblocked by written answers to those questions and
# a bench check that one camera frame and one telemetry sample pass through the adapter.
UNCONFIGURED_HINT = "no adapter configured -- see docs/teleop_collection.md (open hardware questions)"


@dataclass(frozen=True)
class SourceStatus:
    name: str
    ok: bool
    detail: str
    optional: bool = False


@dataclass(frozen=True)
class CameraFrame:
    camera_name: str
    timestamp_s: float
    device_id: Optional[str]
    image: np.ndarray  # H x W x 3, uint8, RGB


@dataclass(frozen=True)
class StateSample:
    timestamp_s: float
    fields: Mapping[str, float]


@dataclass(frozen=True)
class CommandSample:
    timestamp_s: float
    fields: Mapping[str, float]
    kind: str  # "operator_requested" | "controller_accepted"


class CameraSource(ABC):
    name: str
    optional: bool = False
    clock_source: str = "unconfirmed"

    @abstractmethod
    def preflight(self) -> SourceStatus: ...

    @abstractmethod
    def read(self) -> Optional[CameraFrame]:
        """Next frame, or None if none is available right now. Never blocks
        indefinitely; a None return is not an error by itself."""

    def reset_for_new_episode(self) -> None:
        """Called once when recording starts, before the first read() of the
        new episode. No-op by default; sources that cache the latest sample
        from a long-lived background subscription (e.g. ROS2 adapters)
        override this to discard whatever is already cached, so a sample
        received before this episode started can never become its first
        recorded frame merely because it was still sitting in the cache
        (see src/vla/teleop/ros2_sources.py)."""
        return None

    def close(self) -> None:
        return None


class RobotStateSource(ABC):
    name: str
    clock_source: str = "unconfirmed"
    declared_fields: tuple[str, ...] = ()

    @abstractmethod
    def preflight(self) -> SourceStatus: ...

    @abstractmethod
    def read(self) -> Optional[StateSample]: ...

    def reset_for_new_episode(self) -> None:
        """See CameraSource.reset_for_new_episode."""
        return None

    def close(self) -> None:
        return None


class TeleopCommandSource(ABC):
    name: str
    clock_source: str = "unconfirmed"

    @abstractmethod
    def preflight(self) -> SourceStatus: ...

    @abstractmethod
    def read(self) -> Optional[CommandSample]:
        """The operator's requested command, as the input device reports it."""

    def reset_for_new_episode(self) -> None:
        """See CameraSource.reset_for_new_episode."""
        return None

    def close(self) -> None:
        return None


class MotorCommandSink(ABC):
    name: str

    @abstractmethod
    def preflight(self) -> SourceStatus: ...

    @abstractmethod
    def send(self, command: Mapping[str, float]) -> None: ...

    @abstractmethod
    def read_accepted(self) -> Optional[CommandSample]:
        """The command the motor controller actually accepted/applied after
        its own safety limiting, if the controller reports it. Returning None
        means the controller reports nothing -- the recorder then logs only
        the requested command and documents that limitation."""

    def reset_for_new_episode(self) -> None:
        """See CameraSource.reset_for_new_episode."""
        return None

    def close(self) -> None:
        return None


# --- unconfigured placeholders (fail preflight by design) -------------------


class UnconfiguredCameraSource(CameraSource):
    def __init__(self, name: str, optional: bool = False):
        self.name = name
        self.optional = optional

    def preflight(self) -> SourceStatus:
        if self.optional:
            return SourceStatus(self.name, ok=False, detail="not configured (optional)", optional=True)
        return SourceStatus(self.name, ok=False, detail=UNCONFIGURED_HINT)

    def read(self) -> Optional[CameraFrame]:
        return None


class UnconfiguredRobotStateSource(RobotStateSource):
    def __init__(self, name: str = "robot_telemetry"):
        self.name = name

    def preflight(self) -> SourceStatus:
        return SourceStatus(self.name, ok=False, detail=UNCONFIGURED_HINT)

    def read(self) -> Optional[StateSample]:
        return None


class UnconfiguredTeleopCommandSource(TeleopCommandSource):
    def __init__(self, name: str = "teleop_input"):
        self.name = name

    def preflight(self) -> SourceStatus:
        return SourceStatus(self.name, ok=False, detail=UNCONFIGURED_HINT)

    def read(self) -> Optional[CommandSample]:
        return None


class UnconfiguredMotorSink(MotorCommandSink):
    def __init__(self, name: str = "motor_controller"):
        self.name = name

    def preflight(self) -> SourceStatus:
        return SourceStatus(self.name, ok=False, detail=UNCONFIGURED_HINT)

    def send(self, command: Mapping[str, float]) -> None:
        raise RuntimeError("motor sink is not configured; refusing to send commands")

    def read_accepted(self) -> Optional[CommandSample]:
        return None


class NoFeedbackMotorSink(MotorCommandSink):
    """Physical-collection sentinel for a rover that exposes no accepted/applied
    command feedback topic.

    This is intentionally NOT a command transport: preflight passes because
    collection is read-only and may legitimately fall back to the
    operator-requested command stream, while send() always raises so this
    repository cannot accidentally move the rover through this object.
    """

    def __init__(self, name: str = "motor_controller"):
        self.name = name

    def preflight(self) -> SourceStatus:
        return SourceStatus(
            self.name,
            ok=True,
            detail="no accepted-command feedback configured; recording operator-requested commands only",
        )

    def send(self, command: Mapping[str, float]) -> None:
        raise RuntimeError("NoFeedbackMotorSink is read-only; refusing to send motor commands")

    def read_accepted(self) -> Optional[CommandSample]:
        return None


# --- replay / mock sources (tests and dry runs; no hardware) ----------------


@dataclass
class ReplayCameraSource(CameraSource):
    name: str
    frames: list[CameraFrame] = field(default_factory=list)
    optional: bool = False
    clock_source: str = "replay_declared"

    def __post_init__(self) -> None:
        self._index = 0

    def preflight(self) -> SourceStatus:
        return SourceStatus(self.name, ok=True, detail=f"replay source, {len(self.frames)} frames")

    def read(self) -> Optional[CameraFrame]:
        if self._index >= len(self.frames):
            return None
        frame = self.frames[self._index]
        self._index += 1
        return frame


@dataclass
class ReplayStateSource(RobotStateSource):
    name: str = "robot_telemetry"
    samples: list[StateSample] = field(default_factory=list)
    declared_fields: tuple[str, ...] = ()
    clock_source: str = "replay_declared"

    def __post_init__(self) -> None:
        self._index = 0

    def preflight(self) -> SourceStatus:
        return SourceStatus(self.name, ok=True, detail=f"replay source, {len(self.samples)} samples")

    def read(self) -> Optional[StateSample]:
        if self._index >= len(self.samples):
            return None
        sample = self.samples[self._index]
        self._index += 1
        return sample


@dataclass
class ReplayCommandSource(TeleopCommandSource):
    name: str = "teleop_input"
    samples: list[CommandSample] = field(default_factory=list)
    clock_source: str = "replay_declared"

    def __post_init__(self) -> None:
        self._index = 0

    def preflight(self) -> SourceStatus:
        return SourceStatus(self.name, ok=True, detail=f"replay source, {len(self.samples)} samples")

    def read(self) -> Optional[CommandSample]:
        if self._index >= len(self.samples):
            return None
        sample = self.samples[self._index]
        self._index += 1
        return sample


class MockMotorSink(MotorCommandSink):
    """Records every command sent. Its `accepted` feedback simply echoes the
    last sent command, which is a MOCK behaviour and is labelled as such in
    the session record. It is not evidence about any real controller's
    safety limiting."""

    def __init__(self, name: str = "motor_controller_mock"):
        self.name = name
        self.sent: list[Mapping[str, float]] = []
        self._last: Optional[Mapping[str, float]] = None
        self._clock = 0.0

    def preflight(self) -> SourceStatus:
        return SourceStatus(self.name, ok=True, detail="MOCK sink (echoes commands; not a real controller)")

    def send(self, command: Mapping[str, float]) -> None:
        self.sent.append(dict(command))
        self._last = dict(command)

    def read_accepted(self) -> Optional[CommandSample]:
        if self._last is None:
            return None
        self._clock += 0.1
        return CommandSample(timestamp_s=self._clock, fields=dict(self._last), kind="controller_accepted")


# --- dev-only real adapter already defined by the repository ----------------


class WebcamDevCameraSource(CameraSource):
    """The laptop webcam path already used by scripts/live_grounding.py.

    DEV ONLY. This is NOT the rover's Waveshare IMX219 CSI camera and must
    never be used to produce rover training data. Its device_id is recorded
    as laptop_webcam_dev so any frame it produced is identifiable later.
    """

    clock_source = "host_monotonic"

    def __init__(self, name: str, index: int = 0):
        import time

        self.name = name
        self.index = index
        self._time = time
        self._cap = None

    def preflight(self) -> SourceStatus:
        import cv2

        cap = cv2.VideoCapture(self.index)
        opened = cap.isOpened()
        cap.release()
        if not opened:
            return SourceStatus(self.name, ok=False, detail=f"webcam index {self.index} did not open (DEV ONLY)")
        return SourceStatus(self.name, ok=True, detail=f"DEV ONLY laptop webcam index {self.index} (not the rover camera)")

    def _ensure_open(self) -> None:
        if self._cap is None:
            import cv2

            self._cap = cv2.VideoCapture(self.index)

    def read(self) -> Optional[CameraFrame]:
        import cv2

        self._ensure_open()
        ok, frame_bgr = self._cap.read()
        if not ok or frame_bgr is None:
            return None
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return CameraFrame(camera_name=self.name, timestamp_s=self._time.monotonic(),
                           device_id="laptop_webcam_dev", image=rgb)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None