import pytest

from navigation.navigation_goal import NavigationGoal, target_to_navigation_goal
from tracking.target_manager import TargetObservation, TargetState


def make_observation(*, success=True, map_position=(2.0, 3.0, 0.0)):
    return TargetObservation(
        timestamp=1.0,
        prompt="shoe",
        bbox_xyxy=(10, 10, 50, 50),
        source="grounding",
        detector_confidence=0.9,
        reranker_score=0.8,
        tracking_active=True,
        tracking_success=success,
        target_id=1,
        frame_width=640,
        frame_height=480,
        state=TargetState.TRACKING,
        depth_m=2.0,
        position_camera_xyz=(0.0, 0.0, 2.0),
        position_robot_xyz=(2.0, 0.0, 0.0),
        position_map_xyz=map_position,
    )


def test_target_to_navigation_goal():
    goal = target_to_navigation_goal(make_observation())
    assert goal.x == pytest.approx(2.0)
    assert goal.y == pytest.approx(3.0)
    assert goal.frame_id == "map"
    assert goal.target_id == 1


def test_rejects_unsuccessful_tracking():
    with pytest.raises(ValueError):
        target_to_navigation_goal(make_observation(success=False))


def test_rejects_missing_map_position():
    with pytest.raises(ValueError):
        target_to_navigation_goal(make_observation(map_position=None))
