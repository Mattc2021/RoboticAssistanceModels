from pathlib import Path

import pytest

from vla.episode import RoverEpisodeConverter, load_episode, save_episode
from vla.schemas import (
    CameraObservation,
    LegacyVelocityAction,
    PhysicalRoverState,
    RoverAction,
    RoverEpisode,
    RoverEpisodeMetadata,
    RoverObservation,
    RoverState,
    RoverStep,
    RoverTask,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SIMPLE_FIXTURE = FIXTURES_DIR / "simple_rover_episode"


def _tiny_episode() -> RoverEpisode:
    steps = []
    for i in range(3):
        state = RoverState(x_m=float(i), y_m=0.0, yaw_rad=0.0, linear_velocity_mps=0.1, angular_velocity_radps=0.0)
        front_left = CameraObservation(image_path=f"front_left/frame_{i}.jpg", timestamp_s=i * 0.1)
        obs = RoverObservation(timestamp_s=i * 0.1, front_left=front_left, state=state)
        action = LegacyVelocityAction(linear_velocity_mps=0.1, angular_velocity_radps=0.0)
        steps.append(RoverStep(observation=obs, action=action))
    metadata = RoverEpisodeMetadata(episode_id="ep_tiny", source="synthetic_fixture", schema_version="1.0")
    return RoverEpisode(episode_id="ep_tiny", task=RoverTask(instruction="find the red bottle"), steps=steps, metadata=metadata)


def test_save_and_load_episode_roundtrip(tmp_path):
    episode = _tiny_episode()
    save_episode(episode, tmp_path / "ep_tiny")
    reloaded = load_episode(tmp_path / "ep_tiny")

    assert reloaded.episode_id == episode.episode_id
    assert reloaded.task.instruction == episode.task.instruction
    assert len(reloaded.steps) == len(episode.steps)
    for original, restored in zip(episode.steps, reloaded.steps):
        assert restored.observation.timestamp_s == pytest.approx(original.observation.timestamp_s)
        assert restored.observation.state.as_vector() == pytest.approx(original.observation.state.as_vector())
        assert restored.action.as_vector() == pytest.approx(original.action.as_vector())
        assert restored.observation.front_left.image_path == original.observation.front_left.image_path
        assert restored.observation.front_right is None
        assert original.observation.front_right is None


def _tiny_wheel_velocity_episode() -> RoverEpisode:
    steps = []
    for i in range(3):
        state = RoverState(x_m=float(i), y_m=0.0, yaw_rad=0.0, linear_velocity_mps=0.1, angular_velocity_radps=0.0)
        front_left = CameraObservation(image_path=f"front_left/frame_{i}.jpg", timestamp_s=i * 0.1)
        obs = RoverObservation(timestamp_s=i * 0.1, front_left=front_left, state=state)
        action = RoverAction(left_wheel_velocity_mps=0.3 + i * 0.01, right_wheel_velocity_mps=0.25)
        steps.append(RoverStep(observation=obs, action=action))
    metadata = RoverEpisodeMetadata(episode_id="ep_tiny_wv", source="teleop", schema_version="2.0", action_source="controller_accepted")
    return RoverEpisode(episode_id="ep_tiny_wv", task=RoverTask(instruction="find the red bottle"), steps=steps, metadata=metadata)


def test_schema_2_wheel_velocity_save_and_load_roundtrip(tmp_path):
    episode = _tiny_wheel_velocity_episode()
    save_episode(episode, tmp_path / "ep_tiny_wv")

    header = (tmp_path / "ep_tiny_wv" / "steps.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "action_left_wheel_velocity_mps" in header and "action_right_wheel_velocity_mps" in header
    assert "action_linear_velocity_mps" not in header

    reloaded = load_episode(tmp_path / "ep_tiny_wv")
    assert reloaded.metadata.schema_version == "2.0"
    assert reloaded.metadata.action_source == "controller_accepted"
    assert isinstance(reloaded.steps[0].action, RoverAction)
    for original, restored in zip(episode.steps, reloaded.steps):
        assert restored.action.as_vector() == pytest.approx(original.action.as_vector())
        assert restored.action.left_wheel_velocity_mps == pytest.approx(original.action.left_wheel_velocity_mps)
        assert restored.action.right_wheel_velocity_mps == pytest.approx(original.action.right_wheel_velocity_mps)


def _tiny_physical_episode() -> RoverEpisode:
    steps = []
    for i in range(3):
        state = PhysicalRoverState(
            left_encoder_count=1000.0 + i, right_encoder_count=1002.0 + i,
            left_position_turns=10.5 + i * 0.1, right_position_turns=10.6 + i * 0.1,
            left_velocity_turns_s=1.2, right_velocity_turns_s=1.25,
        )
        front_left = CameraObservation(image_path=f"front_left/frame_{i}.jpg", timestamp_s=i * 0.1)
        obs = RoverObservation(timestamp_s=i * 0.1, front_left=front_left, state=state)
        action = LegacyVelocityAction(linear_velocity_mps=0.3, angular_velocity_radps=-0.1 + i * 0.01)
        steps.append(RoverStep(observation=obs, action=action))
    metadata = RoverEpisodeMetadata(episode_id="ep_tiny_phys", source="teleop", schema_version="3.0",
                                    action_source="operator_requested")
    return RoverEpisode(episode_id="ep_tiny_phys", task=RoverTask(instruction="find the red bottle"), steps=steps, metadata=metadata)


def test_schema_3_0_physical_save_and_load_roundtrip(tmp_path):
    episode = _tiny_physical_episode()
    save_episode(episode, tmp_path / "ep_tiny_phys")

    header = (tmp_path / "ep_tiny_phys" / "steps.csv").read_text(encoding="utf-8").splitlines()[0]
    for f in ("left_encoder_count", "right_encoder_count", "left_position_turns",
              "right_position_turns", "left_velocity_turns_s", "right_velocity_turns_s"):
        assert f in header
    assert "action_linear_velocity_mps" in header and "action_angular_velocity_radps" in header
    assert "x_m" not in header and "action_left_wheel_velocity_mps" not in header

    reloaded = load_episode(tmp_path / "ep_tiny_phys")
    assert reloaded.metadata.schema_version == "3.0"
    assert isinstance(reloaded.steps[0].observation.state, PhysicalRoverState)
    assert isinstance(reloaded.steps[0].action, LegacyVelocityAction)
    for original, restored in zip(episode.steps, reloaded.steps):
        assert restored.observation.state.as_vector() == pytest.approx(original.observation.state.as_vector())
        assert restored.action.as_vector() == pytest.approx(original.action.as_vector())


def test_save_and_load_preserves_front_right_independent_timestamp(tmp_path):
    front_left = CameraObservation(image_path="front_left/frame_0.jpg", timestamp_s=0.0)
    front_right = CameraObservation(image_path="front_right/frame_0.jpg", timestamp_s=0.004)
    obs = RoverObservation(timestamp_s=0.0, front_left=front_left, state=RoverState(0, 0, 0, 0, 0), front_right=front_right)
    action = LegacyVelocityAction(linear_velocity_mps=0.0, angular_velocity_radps=0.0)
    metadata = RoverEpisodeMetadata(episode_id="ep_stereo", source="synthetic_fixture", schema_version="1.0")
    episode = RoverEpisode(episode_id="ep_stereo", task=RoverTask(instruction="x"), steps=[RoverStep(observation=obs, action=action)], metadata=metadata)

    save_episode(episode, tmp_path / "ep_stereo")
    reloaded = load_episode(tmp_path / "ep_stereo")

    assert reloaded.steps[0].observation.front_right.image_path == "front_right/frame_0.jpg"
    # front_left and front_right are never assumed synchronized.
    assert reloaded.steps[0].observation.front_right.timestamp_s != reloaded.steps[0].observation.front_left.timestamp_s


def test_save_episode_never_embeds_media_arrays(tmp_path):
    episode = _tiny_episode()
    save_episode(episode, tmp_path / "ep_tiny")
    steps_csv = (tmp_path / "ep_tiny" / "steps.csv").read_text(encoding="utf-8")
    # Only path references, never a media array/tensor serialized inline.
    assert "frame_0.jpg" in steps_csv
    assert "array(" not in steps_csv


def test_rover_episode_converter_is_abstract():
    with pytest.raises(TypeError):
        RoverEpisodeConverter()  # type: ignore[abstract]


class _DummyConverter(RoverEpisodeConverter):
    """Minimal concrete implementation, exercising the interface future
    converters (Habitat/Teleop/ClassicalNavigation) will implement for
    real. Not a real data source -- just proves the interface is usable."""

    def convert(self, source: dict) -> RoverEpisode:
        state = RoverState(x_m=0.0, y_m=0.0, yaw_rad=0.0, linear_velocity_mps=0.0, angular_velocity_radps=0.0)
        front_left = CameraObservation(image_path=source["front_left_path"], timestamp_s=0.0)
        obs = RoverObservation(timestamp_s=0.0, front_left=front_left, state=state)
        action = LegacyVelocityAction(linear_velocity_mps=0.0, angular_velocity_radps=0.0)
        step = RoverStep(observation=obs, action=action)
        metadata = RoverEpisodeMetadata(episode_id=source["episode_id"], source="synthetic_fixture", schema_version="1.0")
        return RoverEpisode(episode_id=source["episode_id"], task=RoverTask(instruction=source["instruction"]), steps=[step], metadata=metadata)


def test_concrete_converter_produces_a_valid_episode():
    converter = _DummyConverter()
    episode = converter.convert({"episode_id": "ep_dummy", "instruction": "find it", "front_left_path": "front_left/a.jpg"})
    assert isinstance(episode, RoverEpisode)
    assert episode.episode_id == "ep_dummy"
    assert len(episode.steps) == 1


def test_synthetic_fixture_loads_and_matches_documented_shape():
    episode = load_episode(SIMPLE_FIXTURE)
    assert episode.task.instruction == "find the red bottle"
    assert len(episode.steps) == 4
    assert episode.metadata.source == "synthetic_fixture"
    assert episode.steps[0].observation.front_right is not None
