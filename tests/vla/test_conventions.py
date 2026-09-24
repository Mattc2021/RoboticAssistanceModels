"""Freezes the action sign convention (spec section 34): a sign mismatch
here would silently invert an entire imitation dataset, so it gets its own
explicit test rather than being left implicit in schemas.py's docstring.

    positive linear_velocity_mps   -> forward
    negative linear_velocity_mps   -> reverse
    positive angular_velocity_radps -> counterclockwise / left turn
    negative angular_velocity_radps -> clockwise / right turn

The synthetic fixture (tests/vla/fixtures/simple_rover_episode/) was built
to this convention: a target left of center is approached by a positive
(left/CCW) angular velocity, since turning left brings a left-of-center
target toward the image center.
"""
from pathlib import Path

from vla.episode import load_episode

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "simple_rover_episode"


def test_positive_linear_velocity_is_forward():
    episode = load_episode(FIXTURE)
    forward_step = episode.steps[2]  # target centered -> drive forward
    assert forward_step.action.linear_velocity_mps > 0


def test_zero_velocity_step_exists_for_stop():
    episode = load_episode(FIXTURE)
    stop_step = episode.steps[-1]  # target centered + near -> stop
    assert stop_step.action.linear_velocity_mps == 0
    assert stop_step.action.angular_velocity_radps == 0


def test_positive_angular_velocity_turns_toward_a_left_target():
    episode = load_episode(FIXTURE)
    turning_step = episode.steps[0]  # target left of center
    assert turning_step.action.angular_velocity_radps > 0  # positive = left/CCW, per convention
    assert turning_step.action.linear_velocity_mps == 0  # pure rotation, no forward motion yet


def test_angular_correction_shrinks_as_target_approaches_center():
    episode = load_episode(FIXTURE)
    first_correction = episode.steps[0].action.angular_velocity_radps
    second_correction = episode.steps[1].action.angular_velocity_radps
    assert 0 < second_correction < first_correction
