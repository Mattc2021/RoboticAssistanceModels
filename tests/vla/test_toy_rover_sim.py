import math

import numpy as np

from vla.sim.toy_rover_sim import (
    MAX_STEPS,
    STOP_DISTANCE_M,
    render_frame,
    sample_episode_configs,
    simulate_episode,
)


def test_sample_episode_configs_is_deterministic():
    a = sample_episode_configs(20, seed=7)
    b = sample_episode_configs(20, seed=7)
    assert [c.instruction for c in a] == [c.instruction for c in b]
    assert [c.target_distance_m for c in a] == [c.target_distance_m for c in b]
    assert [c.target_bearing_rad for c in a] == [c.target_bearing_rad for c in b]


def test_different_seeds_produce_different_configs():
    a = sample_episode_configs(20, seed=1)
    b = sample_episode_configs(20, seed=2)
    assert [c.target_bearing_rad for c in a] != [c.target_bearing_rad for c in b]


def test_episode_ids_are_unique_within_a_batch():
    configs = sample_episode_configs(30, seed=42)
    assert len(set(c.episode_id for c in configs)) == 30


def test_simulate_episode_converges_and_stops():
    configs = sample_episode_configs(30, seed=42)
    for config in configs:
        source = simulate_episode(config)
        assert source.success is True
        assert len(source.steps) <= MAX_STEPS
        last = source.steps[-1]
        assert last.action["linear_velocity_mps"] == 0.0
        assert last.action["angular_velocity_radps"] == 0.0
        assert last.privileged["distance_m"] <= STOP_DISTANCE_M


def test_simulate_episode_is_deterministic_given_a_config():
    configs = sample_episode_configs(5, seed=3)
    source_a = simulate_episode(configs[0])
    source_b = simulate_episode(configs[0])
    assert len(source_a.steps) == len(source_b.steps)
    for sa, sb in zip(source_a.steps, source_b.steps):
        assert sa.state == sb.state
        assert sa.action == sb.action
        np.testing.assert_array_equal(sa.front_left_image, sb.front_left_image)


def test_task_is_constant_across_all_steps_of_one_episode():
    config = sample_episode_configs(1, seed=5)[0]
    source = simulate_episode(config)
    tasks = {s.task for s in source.steps}
    assert len(tasks) == 1


def test_timestamps_are_monotonic():
    config = sample_episode_configs(1, seed=5)[0]
    source = simulate_episode(config)
    timestamps = [s.timestamp_s for s in source.steps]
    assert all(b > a for a, b in zip(timestamps, timestamps[1:]))


def test_full_state_present_every_step():
    config = sample_episode_configs(1, seed=5)[0]
    source = simulate_episode(config)
    for step in source.steps:
        for field in ("x_m", "y_m", "yaw_rad", "linear_velocity_mps", "angular_velocity_radps"):
            assert field in step.state


def test_bearing_decreases_toward_threshold_during_turn_phase():
    """Sanity-checks the expert controller's turning behavior directly,
    independent of full simulate_episode: a large initial bearing should
    shrink step over step while the rover is still turning in place."""
    config = [c for c in sample_episode_configs(20, seed=9) if abs(c.target_bearing_rad) > math.radians(30)][0]
    source = simulate_episode(config)
    turning_bearings = [s.privileged["bearing_rad"] for s in source.steps if s.action["linear_velocity_mps"] == 0.0]
    assert len(turning_bearings) >= 2
    assert abs(turning_bearings[-1]) < abs(turning_bearings[0])


# --- rendering --------------------------------------------------------------


def test_render_frame_shape_and_dtype():
    frame = render_frame(bearing_rad=0.0, distance_m=1.0, color_rgb=(200, 30, 30))
    assert frame.shape == (48, 64, 3)
    assert frame.dtype == np.uint8


def test_render_frame_target_position_shifts_with_bearing():
    left = render_frame(bearing_rad=-0.5, distance_m=1.0, color_rgb=(200, 30, 30))
    right = render_frame(bearing_rad=0.5, distance_m=1.0, color_rgb=(200, 30, 30))
    # The colored target region's centroid x-position should differ between
    # a target on the left vs. on the right.
    def centroid_x(frame, color):
        mask = np.all(frame == color, axis=-1)
        xs = np.nonzero(mask)[1]
        return xs.mean()

    assert centroid_x(left, (200, 30, 30)) < centroid_x(right, (200, 30, 30))


def test_render_frame_closer_target_is_larger():
    near = render_frame(bearing_rad=0.0, distance_m=0.5, color_rgb=(200, 30, 30))
    far = render_frame(bearing_rad=0.0, distance_m=1.5, color_rgb=(200, 30, 30))
    near_pixels = np.sum(np.all(near == (200, 30, 30), axis=-1))
    far_pixels = np.sum(np.all(far == (200, 30, 30), axis=-1))
    assert near_pixels > far_pixels


# --- privileged data present for provenance --------------------------------


def test_privileged_data_present_every_step():
    config = sample_episode_configs(1, seed=11)[0]
    source = simulate_episode(config)
    for step in source.steps:
        assert "target_x_m" in step.privileged
        assert "distance_m" in step.privileged
