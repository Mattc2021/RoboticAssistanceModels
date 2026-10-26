"""Validation and stand-off handling for navigation goals."""
from __future__ import annotations

from dataclasses import dataclass
import math

from navigation.navigation_goal import NavigationGoal


@dataclass(frozen=True)
class GoalValidationConfig:
    max_goal_distance_m: float = 25.0
    stop_distance_m: float = 0.75

    def __post_init__(self) -> None:
        if self.max_goal_distance_m <= 0:
            raise ValueError("max_goal_distance_m must be positive")
        if self.stop_distance_m < 0:
            raise ValueError("stop_distance_m cannot be negative")
        if self.stop_distance_m >= self.max_goal_distance_m:
            raise ValueError("stop_distance_m must be smaller than max_goal_distance_m")


@dataclass(frozen=True)
class GoalValidationResult:
    valid: bool
    reason: str
    goal: NavigationGoal | None


def validate_goal(
    goal: NavigationGoal | None,
    *,
    robot_x: float = 0.0,
    robot_y: float = 0.0,
    config: GoalValidationConfig | None = None,
) -> GoalValidationResult:
    """Validate a navigation goal relative to the robot."""
    config = config or GoalValidationConfig()

    if goal is None:
        return GoalValidationResult(False, "missing_goal", None)

    values = (goal.x, goal.y, goal.yaw, robot_x, robot_y)
    if not all(math.isfinite(v) for v in values):
        return GoalValidationResult(False, "non_finite_coordinate", None)

    distance = math.hypot(goal.x - robot_x, goal.y - robot_y)

    if distance > config.max_goal_distance_m:
        return GoalValidationResult(False, "goal_exceeds_max_distance", None)

    if distance <= config.stop_distance_m:
        return GoalValidationResult(False, "already_within_stop_distance", None)

    return GoalValidationResult(True, "valid", goal)


def apply_standoff(
    goal: NavigationGoal,
    *,
    robot_x: float = 0.0,
    robot_y: float = 0.0,
    stop_distance_m: float = 0.75,
) -> NavigationGoal:
    """Move the requested goal toward the robot by stop_distance_m."""
    if stop_distance_m < 0:
        raise ValueError("stop_distance_m cannot be negative")

    dx = goal.x - robot_x
    dy = goal.y - robot_y
    distance = math.hypot(dx, dy)

    if distance == 0 or distance <= stop_distance_m:
        return goal

    scale = (distance - stop_distance_m) / distance
    return NavigationGoal(
        x=robot_x + dx * scale,
        y=robot_y + dy * scale,
        yaw=math.atan2(dy, dx),
        frame_id=goal.frame_id,
        source=goal.source,
        target_id=goal.target_id,
    )
