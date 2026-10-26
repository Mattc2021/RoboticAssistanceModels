import math
import pytest

from navigation.goal_validation import GoalValidationConfig, apply_standoff, validate_goal
from navigation.navigation_goal import NavigationGoal


def test_valid_goal():
    result = validate_goal(NavigationGoal(x=3.0, y=4.0))
    assert result.valid
    assert result.reason == "valid"


def test_missing_goal():
    result = validate_goal(None)
    assert not result.valid
    assert result.reason == "missing_goal"


def test_goal_too_far():
    config = GoalValidationConfig(max_goal_distance_m=5.0, stop_distance_m=0.75)
    result = validate_goal(NavigationGoal(x=10.0, y=0.0), config=config)
    assert not result.valid
    assert result.reason == "goal_exceeds_max_distance"


def test_goal_inside_stop_distance():
    result = validate_goal(NavigationGoal(x=0.25, y=0.0))
    assert not result.valid
    assert result.reason == "already_within_stop_distance"


def test_apply_standoff():
    adjusted = apply_standoff(NavigationGoal(x=5.0, y=0.0), stop_distance_m=0.75)
    assert adjusted.x == pytest.approx(4.25)
    assert adjusted.y == pytest.approx(0.0)


def test_standoff_sets_heading():
    adjusted = apply_standoff(NavigationGoal(x=0.0, y=5.0))
    assert adjusted.y == pytest.approx(4.25)
    assert adjusted.yaw == pytest.approx(math.pi / 2)
