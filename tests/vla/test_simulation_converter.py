from pathlib import Path

import numpy as np
import pytest

from vla.converters.simulation import (
    SimulationConverter,
    SimulationEpisodeSource,
    SimulationStep,
    extract_privileged_metadata,
    save_privileged_metadata,
)
from vla.episode import load_episode, save_episode
from vla.schemas import RoverEpisode

FULL_STATE = dict(x_m=1.0, y_m=2.0, yaw_rad=0.3, linear_velocity_mps=0.2, angular_velocity_radps=0.1)
FULL_ACTION = dict(linear_velocity_mps=0.3, angular_velocity_radps=-0.1)


def _image(color=(200, 30, 30)) -> np.ndarray:
    return np.full((12, 16, 3), color, dtype=np.uint8)


def _step(t, task="find the red bottle", **overrides):
    state = dict(FULL_STATE)
    state.update(overrides.pop("state", {}))
    action = dict(FULL_ACTION)
    action.update(overrides.pop("action", {}))
    return SimulationStep(
        timestamp_s=t, task=task, front_left_image=_image(), state=state, action=action, **overrides,
    )


def _source(episode_id="sim_ep_1", steps=None, **overrides):
    if steps is None:
        steps = [_step(0.0), _step(0.1), _step(0.2)]
    return SimulationEpisodeSource(episode_id=episode_id, steps=steps, **overrides)


# --- valid conversion -----------------------------------------------------------


def test_valid_simulated_episode_conversion(tmp_path):
    converter = SimulationConverter(output_dir=tmp_path / "ep")
    episode = converter.convert(_source())
    assert isinstance(episode, RoverEpisode)
    assert episode.episode_id == "sim_ep_1"
    assert episode.task.instruction == "find the red bottle"
    assert len(episode.steps) == 3
    assert episode.metadata.source == "simulation"


def test_converted_episode_persists_and_reloads(tmp_path):
    episode_dir = tmp_path / "ep"
    converter = SimulationConverter(output_dir=episode_dir)
    episode = converter.convert(_source())
    save_episode(episode, episode_dir)
    reloaded = load_episode(episode_dir)
    assert reloaded.task.instruction == "find the red bottle"
    assert len(reloaded.steps) == 3
    assert (episode_dir / "front_left" / "frame_0.png").is_file()


# --- required-field / consistency validation -------------------------------------


def test_missing_required_state_field_raises(tmp_path):
    step = _step(0.0)
    del step.state["y_m"]
    converter = SimulationConverter(output_dir=tmp_path / "ep")
    with pytest.raises(ValueError, match="missing state field"):
        converter.convert(_source(steps=[step]))


def test_missing_required_action_field_raises(tmp_path):
    step = _step(0.0)
    del step.action["angular_velocity_radps"]
    converter = SimulationConverter(output_dir=tmp_path / "ep")
    with pytest.raises(ValueError, match="missing action field"):
        converter.convert(_source(steps=[step]))


def test_missing_front_left_image_raises(tmp_path):
    step = _step(0.0)
    step.front_left_image = None
    converter = SimulationConverter(output_dir=tmp_path / "ep")
    with pytest.raises(ValueError, match="front_left_image"):
        converter.convert(_source(steps=[step]))


def test_non_monotonic_timestamps_raises(tmp_path):
    steps = [_step(0.0), _step(0.2), _step(0.1)]
    converter = SimulationConverter(output_dir=tmp_path / "ep")
    with pytest.raises(ValueError, match="non-monotonic"):
        converter.convert(_source(steps=steps))


def test_duplicate_timestamps_raises(tmp_path):
    steps = [_step(0.0), _step(0.1), _step(0.1)]
    converter = SimulationConverter(output_dir=tmp_path / "ep")
    with pytest.raises(ValueError, match="non-monotonic"):
        converter.convert(_source(steps=steps))


def test_task_inconsistency_raises(tmp_path):
    steps = [_step(0.0, task="find the red bottle"), _step(0.1, task="find the blue cup")]
    converter = SimulationConverter(output_dir=tmp_path / "ep")
    with pytest.raises(ValueError, match="task must be consistent"):
        converter.convert(_source(steps=steps))


def test_empty_episode_raises(tmp_path):
    converter = SimulationConverter(output_dir=tmp_path / "ep")
    with pytest.raises(ValueError, match="zero steps"):
        converter.convert(_source(steps=[]))


# --- action shape/sign preservation, full state retention -----------------------


def test_action_values_and_sign_preserved(tmp_path):
    step = _step(0.0, action={"linear_velocity_mps": -0.5, "angular_velocity_radps": 0.7})
    converter = SimulationConverter(output_dir=tmp_path / "ep")
    episode = converter.convert(_source(steps=[step]))
    action = episode.steps[0].action
    assert action.linear_velocity_mps == pytest.approx(-0.5)
    assert action.angular_velocity_radps == pytest.approx(0.7)
    assert len(action.as_vector()) == 2


def test_full_canonical_state_is_retained(tmp_path):
    step = _step(0.0, state={"x_m": 5.0, "y_m": -3.0, "yaw_rad": 1.2})
    converter = SimulationConverter(output_dir=tmp_path / "ep")
    episode = converter.convert(_source(steps=[step]))
    state = episode.steps[0].observation.state
    assert state.x_m == pytest.approx(5.0)
    assert state.y_m == pytest.approx(-3.0)
    assert state.yaw_rad == pytest.approx(1.2)
    assert state.linear_velocity_mps == pytest.approx(FULL_STATE["linear_velocity_mps"])
    assert state.angular_velocity_radps == pytest.approx(FULL_STATE["angular_velocity_radps"])


# --- privileged information never reaches the canonical observation -------------


def test_privileged_data_excluded_from_canonical_episode(tmp_path):
    step = _step(0.0, privileged={"target_x_m": 3.0, "target_y_m": 1.0, "target_distance_m": 2.5})
    converter = SimulationConverter(output_dir=tmp_path / "ep")
    episode = converter.convert(_source(steps=[step]))

    obs = episode.steps[0].observation
    assert not hasattr(obs, "privileged")
    assert not hasattr(obs.state, "target_x_m")
    # The only way privileged data survives is via the explicit sidecar helper.
    import json
    episode_dir = tmp_path / "ep"
    save_episode(episode, episode_dir)
    save_privileged_metadata(_source(steps=[step]), episode_dir)
    sidecar = json.loads((episode_dir / "privileged_metadata.json").read_text(encoding="utf-8"))
    assert sidecar["per_step_privileged"][0]["target_x_m"] == 3.0


def test_extract_privileged_metadata_empty_when_none_recorded(tmp_path):
    data = extract_privileged_metadata(_source())
    assert data["per_step_privileged"] == []


# --- end-to-end: only the configured state subset reaches the LeRobot dataset ---


def test_only_configured_state_subset_reaches_lerobot(tmp_path):
    from vla.lerobot_writer import STATE_KEY, WriterConfig, build_lerobot_dataset

    episode_dir = tmp_path / "ep"
    converter = SimulationConverter(output_dir=episode_dir)
    episode = converter.convert(_source())
    save_episode(episode, episode_dir)

    # Full canonical state has 5 fields...
    assert len(episode.steps[0].observation.state.as_vector()) == 5

    # ...but the V1 writer config (frozen to [v, omega]) only exposes 2.
    config = WriterConfig(state_fields=("linear_velocity_mps", "angular_velocity_radps"))
    out = tmp_path / "ds"
    report = build_lerobot_dataset([episode_dir], repo_id="local/v1_state", output_root=out, config=config)
    assert report.ok, report.errors

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/v1_state", root=out)
    assert ds[0][STATE_KEY].shape[0] == 2
