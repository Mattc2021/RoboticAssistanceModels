"""Decision layer for selecting VLA or localization-based navigation."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from navigation.goal_validation import GoalValidationConfig, GoalValidationResult, validate_goal
from navigation.navigation_goal import NavigationGoal


class NavigationSource(str, Enum):
    VLA = "vla"
    GROUNDING_FALLBACK = "grounding_fallback"
    NONE = "none"


@dataclass(frozen=True)
class NavigationDecision:
    source: NavigationSource
    goal: NavigationGoal | None
    should_stop: bool
    reason: str


class NavigationDecisionLayer:
    """Select one valid navigation source, preferring VLA over grounding fallback."""

    def __init__(self, validation_config: GoalValidationConfig | None = None) -> None:
        self.validation_config = validation_config or GoalValidationConfig()

    def _validate(
        self,
        goal: NavigationGoal | None,
        robot_x: float,
        robot_y: float,
    ) -> GoalValidationResult:
        return validate_goal(
            goal,
            robot_x=robot_x,
            robot_y=robot_y,
            config=self.validation_config,
        )

    def choose(
        self,
        *,
        vla_goal: NavigationGoal | None,
        grounding_goal: NavigationGoal | None,
        robot_x: float = 0.0,
        robot_y: float = 0.0,
    ) -> NavigationDecision:
        vla_result = self._validate(vla_goal, robot_x, robot_y)

        if vla_result.valid:
            return NavigationDecision(
                NavigationSource.VLA, vla_result.goal, False, "valid_vla_goal"
            )

        grounding_result = self._validate(grounding_goal, robot_x, robot_y)

        if grounding_result.valid:
            return NavigationDecision(
                NavigationSource.GROUNDING_FALLBACK,
                grounding_result.goal,
                False,
                f"vla_invalid:{vla_result.reason}",
            )

        return NavigationDecision(
            NavigationSource.NONE,
            None,
            True,
            f"no_valid_goal:vla={vla_result.reason},grounding={grounding_result.reason}",
        )
