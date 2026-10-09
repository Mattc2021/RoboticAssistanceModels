"""Validates the schema 2.0 (left/right wheel velocity) software pipeline
against the 5 SYNTHETIC_FIXTURE episodes in
tests/vla/fixtures/wheel_velocity_fixtures/ (built by
scripts/_gen_wheel_velocity_fixture.py).

These are NOT physical rover demonstrations -- every one of them has
metadata.source == "synthetic_fixture", never "teleop". Nothing here is
reported as physical evidence (see docs/vla.md's provenance table).

The real LeRobot/SmolVLA forward-pass check (test_fixture_pipeline.py's
GPU counterpart) lives in a separate, vla_integration-marked module so this
file stays fast and dependency-light for the default test run.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from vla.episode import load_episode
from vla.schemas import ROVER_EPISODE_SCHEMA_VERSION, RoverAction
from vla.validation import validate_dataset, validate_episode_directory

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "wheel_velocity_fixtures"
EPISODE_IDS = [
    "ep_01_target_centered",
    "ep_02_target_left",
    "ep_03_target_right",
    "ep_04_target_reached_stop",
    "ep_05_corrective_then_reverse",
]


def test_fixture_directory_has_exactly_the_expected_episodes():
    on_disk = sorted(p.name for p in FIXTURES_DIR.iterdir() if p.is_dir())
    assert on_disk == sorted(EPISODE_IDS)


@pytest.mark.parametrize("episode_id", EPISODE_IDS)
def test_fixture_episode_is_marked_synthetic_fixture_not_teleop(episode_id):
    episode = load_episode(FIXTURES_DIR / episode_id)
    assert episode.metadata.source == "synthetic_fixture"
    assert episode.metadata.source != "teleop"
    assert episode.metadata.schema_version == ROVER_EPISODE_SCHEMA_VERSION


@pytest.mark.parametrize("episode_id", EPISODE_IDS)
def test_fixture_episode_uses_real_schema_2_action_type(episode_id):
    episode = load_episode(FIXTURES_DIR / episode_id)
    assert all(isinstance(step.action, RoverAction) for step in episode.steps)
    assert len(episode.steps) >= 1


@pytest.mark.parametrize("episode_id", EPISODE_IDS)
def test_fixture_episode_save_load_roundtrip_preserves_values(episode_id, tmp_path):
    original = load_episode(FIXTURES_DIR / episode_id)
    from vla.episode import save_episode

    save_episode(original, tmp_path / episode_id)
    reloaded = load_episode(tmp_path / episode_id)
    assert reloaded.metadata.schema_version == original.metadata.schema_version
    assert reloaded.metadata.source == original.metadata.source
    for before, after in zip(original.steps, reloaded.steps):
        assert after.action.as_vector() == pytest.approx(before.action.as_vector())
        assert after.observation.state.as_vector() == pytest.approx(before.observation.state.as_vector())


@pytest.mark.parametrize("episode_id", EPISODE_IDS)
def test_fixture_episode_validates_with_zero_errors(episode_id):
    report = validate_episode_directory(FIXTURES_DIR / episode_id)
    errors = [i for i in report["issues"] if i.severity == "ERROR"]
    assert errors == [], errors


def test_fixture_dataset_validates_as_a_whole_with_zero_errors():
    report = validate_dataset(FIXTURES_DIR)
    assert report["num_episodes"] == len(EPISODE_IDS)
    assert report["errors"] == 0
    assert report["valid"] is True


def test_target_centered_episode_is_forward_straight():
    episode = load_episode(FIXTURES_DIR / "ep_01_target_centered")
    v = episode.steps[0].action.as_vector()
    assert v[0] == pytest.approx(v[1])
    assert v[0] > 0


def test_target_reached_episode_ends_stopped():
    episode = load_episode(FIXTURES_DIR / "ep_04_target_reached_stop")
    last = episode.steps[-1].action.as_vector()
    assert last == pytest.approx((0.0, 0.0))


def test_corrective_then_reverse_episode_ends_in_reverse():
    episode = load_episode(FIXTURES_DIR / "ep_05_corrective_then_reverse")
    last = episode.steps[-1].action.as_vector()
    assert last[0] < 0 and last[1] < 0
