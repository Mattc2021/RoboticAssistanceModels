"""Navigation goal representation and target-pose conversion."""
from __future__ import annotations

from dataclasses import dataclass
import math

from tracking.target_manager import TargetObservation


@dataclass(frozen=True)
class NavigationGoal:
    """A navigation target expressed in the map frame."""
    x: float
    y: float
    yaw: float = 0.0
    frame_id: str = "map"
    source: str = "localization"
    target_id: int | None = None

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.x, self.y, self.yaw)):
            raise ValueError("navigation goal values must be finite")
        if not self.frame_id:
            raise ValueError("frame_id cannot be empty")


def target_to_navigation_goal(
    observation: TargetObservation,
    *,
    frame_id: str = "map",
) -> NavigationGoal:
    """Convert a localized TargetObservation into a NavigationGoal."""
    if not observation.tracking_success:
        raise ValueError("target must be successfully tracked")
    if observation.position_map_xyz is None:
        raise ValueError("target does not contain a map-frame position")

    x, y, _ = observation.position_map_xyz
    if not all(math.isfinite(v) for v in (x, y)):
        raise ValueError("target map position must be finite")

    return NavigationGoal(
        x=float(x),
        y=float(y),
        frame_id=frame_id,
        source=observation.source,
        target_id=observation.target_id,
    )
