import numpy as np
import pytest

from navigation.target_localization import CameraIntrinsics, RigidTransform, enrich_target_observation
from tracking.target_manager import TargetObservation, TargetState


def observation(**updates):
    values = dict(
        timestamp=1.0, prompt="red backpack", bbox_xyxy=(8, 8, 12, 12),
        source="grounding", detector_confidence=0.9, reranker_score=0.8,
        tracking_active=True, tracking_success=True, target_id=7,
        frame_width=20, frame_height=20, state=TargetState.TRACKING,
    )
    values.update(updates)
    return TargetObservation(**values)


def test_enriches_existing_target_observation():
    original = observation()
    result = enrich_target_observation(
        original, np.full((20, 20), 2.0), CameraIntrinsics(100, 100, 9.5, 9.5),
        RigidTransform.from_translation_yaw(1, 0),
        RigidTransform.from_translation_yaw(0, 2),
    )
    assert original.depth_m is None
    assert result.depth_m == 2.0
    assert result.position_camera_xyz == pytest.approx((0, 0, 2))
    assert result.position_robot_xyz == pytest.approx((1, 0, 2))
    assert result.position_map_xyz == pytest.approx((1, 2, 2))
    assert result.target_id == original.target_id


def test_rejects_unaligned_depth():
    with pytest.raises(ValueError, match="aligned"):
        enrich_target_observation(
            observation(), np.ones((10, 10)), CameraIntrinsics(100, 100, 5, 5),
            RigidTransform.identity(), RigidTransform.identity()
        )


def test_rejects_missing_target():
    with pytest.raises(ValueError, match="successful TargetObservation"):
        enrich_target_observation(
            observation(bbox_xyxy=None, tracking_success=False), np.ones((20, 20)),
            CameraIntrinsics(100, 100, 9.5, 9.5),
            RigidTransform.identity(), RigidTransform.identity()
        )


def test_rejects_invalid_depth():
    with pytest.raises(ValueError, match="not enough valid depth"):
        enrich_target_observation(
            observation(), np.zeros((20, 20)), CameraIntrinsics(100, 100, 9.5, 9.5),
            RigidTransform.identity(), RigidTransform.identity()
        )
