import math

import pytest

from vla.schemas import (
    PHYSICAL_TELEOP_SCHEMA_VERSION,
    PRIMARY_CAMERA,
    ROVER_EPISODE_SCHEMA_VERSION,
    SECONDARY_CAMERA,
    CameraObservation,
    RoverAction,
    LegacyVelocityAction,
    PhysicalRoverState,
    RoverEpisode,
    RoverEpisodeMetadata,
    RoverObservation,
    RoverState,
    RoverStep,
    RoverTask,
)


def _state(**overrides):
    values = dict(x_m=1.0, y_m=2.0, yaw_rad=0.5, linear_velocity_mps=0.1, angular_velocity_radps=0.0)
    values.update(overrides)
    return RoverState(**values)


def _camera(**overrides):
    values = dict(image_path="front_left/frame_0.png", timestamp_s=0.0)
    values.update(overrides)
    return CameraObservation(**values)


def _metadata(**overrides):
    values = dict(episode_id="ep_1", source="synthetic_fixture")
    values.update(overrides)
    return RoverEpisodeMetadata(**values)


# --- RoverTask ---------------------------------------------------------------


def test_rover_task_valid():
    assert RoverTask(instruction="find the red backpack").instruction == "find the red backpack"


def test_rover_task_rejects_empty_instruction():
    with pytest.raises(ValueError):
        RoverTask(instruction="")


def test_rover_task_rejects_whitespace_only_instruction():
    with pytest.raises(ValueError):
        RoverTask(instruction="   ")


# --- RoverState ---------------------------------------------------------------


def test_rover_state_valid():
    state = _state()
    assert state.as_vector() == (1.0, 2.0, 0.5, 0.1, 0.0)


def test_rover_state_rejects_nan():
    with pytest.raises(ValueError):
        _state(x_m=math.nan)


def test_rover_state_rejects_inf():
    with pytest.raises(ValueError):
        _state(angular_velocity_radps=math.inf)


# --- RoverAction ---------------------------------------------------------------


def test_rover_action_valid():
    action = RoverAction(left_wheel_velocity_mps=0.3, right_wheel_velocity_mps=-0.2)
    assert action.as_vector() == (0.3, -0.2)


def test_rover_action_rejects_nan():
    with pytest.raises(ValueError):
        RoverAction(left_wheel_velocity_mps=math.nan, right_wheel_velocity_mps=0.0)


def test_rover_action_dimension_is_always_two():
    action = RoverAction(left_wheel_velocity_mps=1.0, right_wheel_velocity_mps=1.0)
    assert len(action.as_vector()) == 2


def test_legacy_velocity_action_valid():
    action = LegacyVelocityAction(linear_velocity_mps=0.3, angular_velocity_radps=-0.2)
    assert action.as_vector() == (0.3, -0.2)


def test_legacy_velocity_action_rejects_nan():
    with pytest.raises(ValueError):
        LegacyVelocityAction(linear_velocity_mps=math.nan, angular_velocity_radps=0.0)


# --- CameraObservation ----------------------------------------------------------


def test_camera_observation_valid():
    cam = _camera()
    assert cam.image_path == "front_left/frame_0.png"


def test_camera_observation_rejects_empty_path():
    with pytest.raises(ValueError):
        _camera(image_path="")


def test_camera_observation_rejects_nonfinite_timestamp():
    with pytest.raises(ValueError):
        _camera(timestamp_s=math.nan)


# --- RoverObservation / RoverStep ----------------------------------------------


def test_rover_observation_requires_front_left():
    obs = RoverObservation(timestamp_s=0.0, front_left=_camera(), state=_state())
    assert obs.front_left.image_path == "front_left/frame_0.png"
    assert obs.front_right is None


def test_rover_observation_front_right_is_optional_and_independent():
    left = _camera(image_path="front_left/frame_0.png", timestamp_s=0.0)
    right = _camera(image_path="front_right/frame_0.png", timestamp_s=0.004)
    obs = RoverObservation(timestamp_s=0.0, front_left=left, state=_state(), front_right=right)
    # Independent timestamps -- never assumed synchronized.
    assert obs.front_left.timestamp_s != obs.front_right.timestamp_s


def test_rover_observation_has_no_depth_field():
    obs = RoverObservation(timestamp_s=0.0, front_left=_camera(), state=_state())
    assert not hasattr(obs, "depth")
    assert not hasattr(obs, "depth_path")


def test_rover_observation_rejects_nonfinite_timestamp():
    with pytest.raises(ValueError):
        RoverObservation(timestamp_s=math.nan, front_left=_camera(), state=_state())


def test_rover_step_has_no_top_level_timestamp():
    # Timestamp lives solely on the observation -- one source of truth.
    obs = RoverObservation(timestamp_s=1.0, front_left=_camera(), state=_state())
    action = LegacyVelocityAction(linear_velocity_mps=0.2, angular_velocity_radps=0.0)
    step = RoverStep(observation=obs, action=action)
    assert not hasattr(step, "timestamp_s")
    assert step.observation.timestamp_s == 1.0


def test_rover_step_pairs_observation_and_action():
    obs = RoverObservation(timestamp_s=1.0, front_left=_camera(), state=_state())
    action = LegacyVelocityAction(linear_velocity_mps=0.2, angular_velocity_radps=0.0)
    step = RoverStep(observation=obs, action=action)
    assert step.observation is obs
    assert step.action is action


def test_primary_and_secondary_camera_constants():
    assert PRIMARY_CAMERA == "front_left"
    assert SECONDARY_CAMERA == "front_right"


# --- RoverEpisodeMetadata ------------------------------------------------------


def test_metadata_requires_known_source():
    with pytest.raises(ValueError):
        _metadata(source="not_a_real_source")


def test_metadata_requires_episode_id():
    with pytest.raises(ValueError):
        _metadata(episode_id="")


def test_metadata_default_schema_version():
    assert _metadata().schema_version == ROVER_EPISODE_SCHEMA_VERSION


def test_metadata_optional_fields_default_none():
    metadata = _metadata()
    assert metadata.object_category is None
    assert metadata.success is None


# --- RoverEpisode ---------------------------------------------------------------


def _step(t, x):
    obs = RoverObservation(timestamp_s=t, front_left=_camera(image_path=f"front_left/frame_{t}.png", timestamp_s=t), state=_state(x_m=x))
    action = LegacyVelocityAction(linear_velocity_mps=0.1, angular_velocity_radps=0.0)
    return RoverStep(observation=obs, action=action)


def test_rover_episode_valid():
    episode = RoverEpisode(
        episode_id="ep_1", task=RoverTask(instruction="find the red backpack"),
        steps=[_step(0.0, 0.0), _step(0.1, 0.1)], metadata=_metadata(episode_id="ep_1", schema_version="1.0"),
    )
    assert len(episode.steps) == 2


def _wheel_velocity_step(left, right, t=0.0):
    obs = RoverObservation(timestamp_s=t, front_left=_camera(timestamp_s=t), state=_state())
    return RoverStep(observation=obs, action=RoverAction(left_wheel_velocity_mps=left, right_wheel_velocity_mps=right))


def test_rover_episode_wheel_velocity_schema_valid():
    episode = RoverEpisode(
        episode_id="ep_t", task=RoverTask(instruction="find the red backpack"),
        steps=[_wheel_velocity_step(0.5, 0.4), _wheel_velocity_step(0.5, 0.4, t=0.1)], metadata=_metadata(episode_id="ep_t"),
    )
    assert episode.metadata.schema_version == "2.0"
    assert episode.steps[0].action.as_vector() == (0.5, 0.4)


def test_rover_episode_rejects_action_type_mismatched_with_schema():
    with pytest.raises(ValueError, match="requires RoverAction"):
        RoverEpisode(
            episode_id="ep_m", task=RoverTask(instruction="x"),
            steps=[_step(0.0, 0.0)], metadata=_metadata(episode_id="ep_m"),
        )


def test_metadata_rejects_unknown_schema_and_action_source():
    with pytest.raises(ValueError):
        _metadata(schema_version="9.9")
    with pytest.raises(ValueError):
        _metadata(action_source="guessed")


def test_rover_episode_allows_empty_steps_at_construction():
    # Schema-level construction doesn't forbid zero steps (a converter might
    # build one up incrementally) -- EMPTY_EPISODE is a dataset-validator
    # check (src/vla/validation.py), not a schema-construction check.
    episode = RoverEpisode(episode_id="ep_1", task=RoverTask(instruction="x"), steps=[], metadata=_metadata(episode_id="ep_1"))
    assert episode.steps == []


def test_rover_episode_rejects_episode_id_mismatch_with_metadata():
    with pytest.raises(ValueError):
        RoverEpisode(
            episode_id="ep_1", task=RoverTask(instruction="x"), steps=[],
            metadata=_metadata(episode_id="ep_2"),
        )


def test_rover_episode_rejects_empty_episode_id():
    with pytest.raises(ValueError):
        RoverEpisode(episode_id="", task=RoverTask(instruction="x"), steps=[], metadata=_metadata(episode_id=""))


# --- PhysicalRoverState / schema 3.0 --------------------------------------------


def _physical_state(**overrides):
    values = dict(left_encoder_count=1000.0, right_encoder_count=1002.0, left_position_turns=10.5,
                  right_position_turns=10.6, left_velocity_turns_s=1.2, right_velocity_turns_s=1.25)
    values.update(overrides)
    return PhysicalRoverState(**values)


def test_physical_rover_state_valid():
    state = _physical_state()
    assert state.as_vector() == (1000.0, 1002.0, 10.5, 10.6, 1.2, 1.25)


def test_physical_rover_state_rejects_nan():
    with pytest.raises(ValueError):
        _physical_state(left_velocity_turns_s=math.nan)


def test_physical_rover_state_rejects_inf():
    with pytest.raises(ValueError):
        _physical_state(right_encoder_count=math.inf)


def test_physical_rover_state_has_no_localization_fields():
    state = _physical_state()
    assert not hasattr(state, "x_m")
    assert not hasattr(state, "y_m")
    assert not hasattr(state, "yaw_rad")


def _physical_step(t=0.0, action=None):
    obs = RoverObservation(timestamp_s=t, front_left=_camera(timestamp_s=t), state=_physical_state())
    action = action or LegacyVelocityAction(linear_velocity_mps=0.3, angular_velocity_radps=-0.1)
    return RoverStep(observation=obs, action=action)


def test_rover_episode_schema_3_0_accepts_physical_state_and_legacy_action():
    episode = RoverEpisode(
        episode_id="ep_phys", task=RoverTask(instruction="find the red backpack"),
        steps=[_physical_step(0.0), _physical_step(0.1)],
        metadata=_metadata(episode_id="ep_phys", source="teleop", schema_version=PHYSICAL_TELEOP_SCHEMA_VERSION),
    )
    assert episode.metadata.schema_version == "3.0"
    assert isinstance(episode.steps[0].observation.state, PhysicalRoverState)
    assert isinstance(episode.steps[0].action, LegacyVelocityAction)


def test_rover_episode_schema_3_0_rejects_rover_state_instead_of_physical():
    with pytest.raises(ValueError, match="requires PhysicalRoverState state"):
        RoverEpisode(
            episode_id="ep_phys_bad", task=RoverTask(instruction="x"),
            steps=[_step(0.0, 0.0)],  # uses RoverState + LegacyVelocityAction
            metadata=_metadata(episode_id="ep_phys_bad", source="teleop", schema_version=PHYSICAL_TELEOP_SCHEMA_VERSION),
        )


def test_rover_episode_schema_3_0_rejects_wheel_action_instead_of_legacy():
    bad_step = RoverStep(
        observation=RoverObservation(timestamp_s=0.0, front_left=_camera(), state=_physical_state()),
        action=RoverAction(left_wheel_velocity_mps=0.1, right_wheel_velocity_mps=0.1),
    )
    with pytest.raises(ValueError, match="requires LegacyVelocityAction"):
        RoverEpisode(
            episode_id="ep_phys_bad2", task=RoverTask(instruction="x"), steps=[bad_step],
            metadata=_metadata(episode_id="ep_phys_bad2", source="teleop", schema_version=PHYSICAL_TELEOP_SCHEMA_VERSION),
        )
