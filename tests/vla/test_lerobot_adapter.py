from pathlib import Path

import pytest

from vla.episode import load_episode
from vla.lerobot_adapter import (
    ACTION_KEY,
    IMAGE_KEY,
    STATE_KEY,
    episode_to_lerobot_frames,
    lerobot_frames_to_episode,
    rover_action_to_vector,
    rover_state_to_vector,
    vector_to_rover_action,
    vector_to_rover_state,
)
from vla.schemas import (
    CameraObservation,
    LegacyVelocityAction,
    PhysicalRoverState,
    RoverEpisode,
    RoverEpisodeMetadata,
    RoverObservation,
    RoverState,
    RoverStep,
    RoverTask,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SIMPLE_FIXTURE = FIXTURES_DIR / "simple_rover_episode"


def test_state_vector_roundtrip():
    state = RoverState(x_m=1.5, y_m=-2.0, yaw_rad=0.3, linear_velocity_mps=0.4, angular_velocity_radps=-0.1)
    vector = rover_state_to_vector(state)
    assert vector == [1.5, -2.0, 0.3, 0.4, -0.1]
    assert vector_to_rover_state(vector) == state


def test_action_vector_roundtrip():
    action = LegacyVelocityAction(linear_velocity_mps=0.5, angular_velocity_radps=0.2)
    vector = rover_action_to_vector(action)
    assert vector == [0.5, 0.2]
    assert vector_to_rover_action(vector, "1.0") == action


def test_vector_to_state_rejects_wrong_dimension():
    with pytest.raises(ValueError):
        vector_to_rover_state([1.0, 2.0, 3.0])


def test_vector_to_action_rejects_wrong_dimension():
    with pytest.raises(ValueError):
        vector_to_rover_action([1.0, 2.0, 3.0])


def test_adapter_v1_maps_only_front_left_by_default():
    episode = load_episode(SIMPLE_FIXTURE)
    frames = episode_to_lerobot_frames(episode)
    assert IMAGE_KEY == "observation.images.front"
    for frame, step in zip(frames, episode.steps):
        assert frame[IMAGE_KEY] == step.observation.front_left.image_path
        assert "observation.images.wrist" not in frame


def test_front_right_preserved_but_not_a_model_input_by_default():
    episode = load_episode(SIMPLE_FIXTURE)
    frames = episode_to_lerobot_frames(episode)
    for frame, step in zip(frames, episode.steps):
        # Preserved for lossless round-tripping...
        assert frame["unmapped.front_right_path"] == step.observation.front_right.image_path
        # ...but not exposed as a real LeRobot observation key by V1.
        assert "observation.images.wrist" not in frame


def test_front_right_becomes_a_second_camera_when_opted_in():
    episode = load_episode(SIMPLE_FIXTURE)
    frames = episode_to_lerobot_frames(episode, cameras=("front_left", "front_right"))
    for frame, step in zip(frames, episode.steps):
        assert frame["observation.images.wrist"] == step.observation.front_right.image_path


def test_episode_to_lerobot_frames_preserves_task_state_action():
    episode = load_episode(SIMPLE_FIXTURE)
    frames = episode_to_lerobot_frames(episode)

    assert len(frames) == len(episode.steps)
    for frame, step in zip(frames, episode.steps):
        assert frame["task"] == episode.task.instruction
        assert frame[STATE_KEY] == list(step.observation.state.as_vector())
        assert frame[ACTION_KEY] == list(step.action.as_vector())
        assert frame["timestamp"] == step.observation.timestamp_s


def test_episode_to_lerobot_frames_preserves_episode_boundaries():
    episode = load_episode(SIMPLE_FIXTURE)
    frames = episode_to_lerobot_frames(episode, episode_index=3)
    assert all(f["episode_index"] == 3 for f in frames)
    assert [f["frame_index"] for f in frames] == list(range(len(episode.steps)))


def test_round_trip_lerobot_form_back_to_episode():
    original = load_episode(SIMPLE_FIXTURE)
    frames = episode_to_lerobot_frames(original)
    reconstructed = lerobot_frames_to_episode(frames, episode_id=original.episode_id, metadata=original.metadata)

    assert reconstructed.task.instruction == original.task.instruction
    assert len(reconstructed.steps) == len(original.steps)
    for original_step, restored_step in zip(original.steps, reconstructed.steps):
        assert restored_step.observation.timestamp_s == original_step.observation.timestamp_s
        assert restored_step.observation.state == original_step.observation.state
        assert restored_step.action == original_step.action
        assert restored_step.observation.front_left.image_path == original_step.observation.front_left.image_path
        # front_right's path/timestamp survive the round trip even though
        # V1 doesn't use it as a model input.
        assert restored_step.observation.front_right.image_path == original_step.observation.front_right.image_path
        assert restored_step.observation.front_right.timestamp_s == original_step.observation.front_right.timestamp_s


def test_lerobot_frames_to_episode_rejects_mixed_tasks():
    metadata = RoverEpisodeMetadata(episode_id="ep_x", source="synthetic_fixture", schema_version="1.0")
    frames = [
        {"episode_index": 0, "frame_index": 0, "timestamp": 0.0, "task": "find the cup",
         STATE_KEY: [0, 0, 0, 0, 0], ACTION_KEY: [0, 0], IMAGE_KEY: "a.jpg",
         "unmapped.front_right_path": None, "unmapped.front_right_timestamp_s": None},
        {"episode_index": 0, "frame_index": 1, "timestamp": 0.1, "task": "find the mug",
         STATE_KEY: [0, 0, 0, 0, 0], ACTION_KEY: [0, 0], IMAGE_KEY: "b.jpg",
         "unmapped.front_right_path": None, "unmapped.front_right_timestamp_s": None},
    ]
    with pytest.raises(ValueError):
        lerobot_frames_to_episode(frames, episode_id="ep_x", metadata=metadata)


def test_lerobot_frames_to_episode_rejects_empty_frames():
    metadata = RoverEpisodeMetadata(episode_id="ep_x", source="synthetic_fixture", schema_version="1.0")
    with pytest.raises(ValueError):
        lerobot_frames_to_episode([], episode_id="ep_x", metadata=metadata)


# --- schema 3.0 (physical) ------------------------------------------------------


def test_physical_state_vector_roundtrip():
    state = PhysicalRoverState(left_encoder_count=1000.0, right_encoder_count=1002.0, left_position_turns=10.5,
                               right_position_turns=10.6, left_velocity_turns_s=1.2, right_velocity_turns_s=1.25)
    vector = rover_state_to_vector(state)
    assert vector == [1000.0, 1002.0, 10.5, 10.6, 1.2, 1.25]
    assert vector_to_rover_state(vector, "3.0") == state


def test_vector_to_rover_state_schema_3_0_rejects_five_dimensional_vector():
    with pytest.raises(ValueError):
        vector_to_rover_state([1.0, 2.0, 3.0, 4.0, 5.0], "3.0")


def _physical_episode() -> RoverEpisode:
    steps = []
    for i in range(3):
        state = PhysicalRoverState(left_encoder_count=1000.0 + i, right_encoder_count=1002.0 + i,
                                   left_position_turns=10.5, right_position_turns=10.6,
                                   left_velocity_turns_s=1.2, right_velocity_turns_s=1.25)
        front_left = CameraObservation(image_path=f"front_left/frame_{i}.jpg", timestamp_s=i * 0.1)
        obs = RoverObservation(timestamp_s=i * 0.1, front_left=front_left, state=state)
        action = LegacyVelocityAction(linear_velocity_mps=0.3, angular_velocity_radps=-0.1)
        steps.append(RoverStep(observation=obs, action=action))
    metadata = RoverEpisodeMetadata(episode_id="ep_phys", source="teleop", schema_version="3.0")
    return RoverEpisode(episode_id="ep_phys", task=RoverTask(instruction="find the red bottle"), steps=steps, metadata=metadata)


def test_schema_3_0_episode_to_lerobot_frames_and_back():
    original = _physical_episode()
    frames = episode_to_lerobot_frames(original)
    for frame, step in zip(frames, original.steps):
        assert frame[STATE_KEY] == list(step.observation.state.as_vector())
        assert len(frame[STATE_KEY]) == 6

    reconstructed = lerobot_frames_to_episode(frames, episode_id=original.episode_id, metadata=original.metadata)
    for original_step, restored_step in zip(original.steps, reconstructed.steps):
        assert isinstance(restored_step.observation.state, PhysicalRoverState)
        assert restored_step.observation.state == original_step.observation.state
        assert restored_step.action == original_step.action
