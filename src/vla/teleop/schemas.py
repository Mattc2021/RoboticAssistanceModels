"""Raw teleop recording format -- the immutable layer below RoverEpisode.

Live collection never writes a RoverEpisode directly. It writes these raw
records (format version RAW_FORMAT_VERSION, deliberately distinct from the
canonical ROVER_EPISODE_SCHEMA_VERSION), and src/vla/converters/teleop.py
turns them into RoverEpisodes later, offline, with explicit alignment
reporting.

Nothing in this module interprets a motor command's units. Command and
state payloads are plain name -> float mappings exactly as the source
reported them; the field names are recorded verbatim so a later converter
can decide what they mean once the hardware interface is confirmed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

RAW_FORMAT_VERSION = "1.0-raw"

TELEMETRY_FILENAME = "telemetry.csv"
COMMANDS_FILENAME = "commands.csv"
EVENTS_FILENAME = "events.csv"
EPISODE_METADATA_FILENAME = "metadata.yaml"
SESSION_FILENAME = "session.yaml"
COLLECTION_LOG_FILENAME = "collection_log.txt"

CAMERA_DIR_NAMES = ("front_left", "front_right")


class EventType(str, Enum):
    SESSION_START = "SESSION_START"
    EPISODE_START = "EPISODE_START"
    EPISODE_STOP = "EPISODE_STOP"
    EPISODE_SUCCESS = "EPISODE_SUCCESS"
    EPISODE_FAILURE = "EPISODE_FAILURE"
    EPISODE_ABORT = "EPISODE_ABORT"
    ESTOP = "ESTOP"
    CONNECTION_LOSS = "CONNECTION_LOSS"
    DROPPED_FRAME = "DROPPED_FRAME"
    SOURCE_TIMEOUT = "SOURCE_TIMEOUT"


OUTCOME_EVENTS = (EventType.EPISODE_SUCCESS, EventType.EPISODE_FAILURE, EventType.EPISODE_ABORT)


@dataclass(frozen=True)
class EpisodeMetadata:
    episode_id: str
    session_id: str
    instruction: str
    object_category: str
    environment_id: str
    operator: str
    object_instance_id: str | None = None
    notes: str = ""
    raw_format_version: str = RAW_FORMAT_VERSION

    def __post_init__(self) -> None:
        if not self.episode_id:
            raise ValueError("EpisodeMetadata.episode_id must be non-empty")
        if not self.instruction or not self.instruction.strip():
            raise ValueError("EpisodeMetadata.instruction must be non-empty")
        for name in ("object_category", "environment_id", "operator"):
            if not getattr(self, name) or not str(getattr(self, name)).strip():
                raise ValueError(f"EpisodeMetadata.{name} must be non-empty")


@dataclass(frozen=True)
class SourceDeclaration:
    """What a source says about itself. Written into session.yaml so the
    raw data never has to guess a clock or a rate later."""

    name: str
    source_type: str
    clock_source: str  # declared by the source; "unconfirmed" if the adapter doesn't say
    fields: tuple[str, ...] = ()


@dataclass
class SessionRecord:
    session_id: str
    operator: str
    sources: list[SourceDeclaration] = field(default_factory=list)
    raw_format_version: str = RAW_FORMAT_VERSION
