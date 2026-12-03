from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vla.episode import save_episode
from vla.lerobot_writer import (
    ACTION_KEY,
    IMAGE_KEY,
    SECOND_IMAGE_KEY,
    STATE_KEY,
    WriterConfig,
    build_lerobot_dataset,
    read_dataset_metadata,
    read_provenance,
)
from vla.schemas import (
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

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SIMPLE_FIXTURE = FIXTURES_DIR / "simple_rover_episode"


def _render(path: Path, color=(200, 30, 30)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 12), color).save(path)


def _build_episode(episode_dir: Path, episode_id: str, instruction: str, n_steps: int = 3, with_front_right: bool = False,
                   wheel_velocity: bool = False) -> Path:
    steps = []
    for i in range(n_steps):
        t = i * 0.1
        front_left_path = f"front_left/frame_{i}.png"
        _render(episode_dir / front_left_path)
        front_right = None
        if with_front_right:
            front_right_path = f"front_right/frame_{i}.png"
            _render(episode_dir / front_right_path)
            front_right = CameraObservation(image_path=front_right_path, timestamp_s=t + 0.004)
        state = RoverState(x_m=float(i), y_m=0.0, yaw_rad=0.0, linear_velocity_mps=0.2, angular_velocity_radps=0.1)
        obs = RoverObservation(
            timestamp_s=t, front_left=CameraObservation(image_path=front_left_path, timestamp_s=t),
            state=state, front_right=front_right,
        )
        if wheel_velocity:
            action = RoverAction(left_wheel_velocity_mps=0.5 + i * 0.01, right_wheel_velocity_mps=0.4)
        else:
            action = LegacyVelocityAction(linear_velocity_mps=0.3 + i * 0.01, angular_velocity_radps=-0.1)
        steps.append(RoverStep(observation=obs, action=action))
    schema_version = "2.0" if wheel_velocity else "1.0"
    metadata = RoverEpisodeMetadata(episode_id=episode_id, source="synthetic_fixture", object_category="bottle",
                                    schema_version=schema_version)
    episode = RoverEpisode(episode_id=episode_id, task=RoverTask(instruction=instruction), steps=steps, metadata=metadata)
    save_episode(episode, episode_dir)
    return episode_dir


def _build_physical_episode(episode_dir: Path, episode_id: str, instruction: str, n_steps: int = 3) -> Path:
    steps = []
    for i in range(n_steps):
        t = i * 0.1
        front_left_path = f"front_left/frame_{i}.png"
        _render(episode_dir / front_left_path)
        state = PhysicalRoverState(left_encoder_count=1000.0 + i, right_encoder_count=1002.0 + i,
                                   left_position_turns=10.5, right_position_turns=10.6,
                                   left_velocity_turns_s=1.2 + i * 0.01, right_velocity_turns_s=1.25)
        obs = RoverObservation(timestamp_s=t, front_left=CameraObservation(image_path=front_left_path, timestamp_s=t), state=state)
        action = LegacyVelocityAction(linear_velocity_mps=0.3 + i * 0.01, angular_velocity_radps=-0.1)
        steps.append(RoverStep(observation=obs, action=action))
    metadata = RoverEpisodeMetadata(episode_id=episode_id, source="teleop", object_category="bottle", schema_version="3.0")
    episode = RoverEpisode(episode_id=episode_id, task=RoverTask(instruction=instruction), steps=steps, metadata=metadata)
    save_episode(episode, episode_dir)
    return episode_dir


# --- single / multiple episode conversion --------------------------------------


def test_single_episode_conversion(tmp_path):
    ep_dir = _build_episode(tmp_path / "ep1", "ep1", "find the red bottle")
    report = build_lerobot_dataset([ep_dir], repo_id="local/single", output_root=tmp_path / "ds")
    assert report.ok, report.errors
    assert report.num_source_episodes == 1
    assert report.num_written_episodes == 1
    assert report.num_frames == 3


def test_multiple_episode_conversion(tmp_path):
    ep1 = _build_episode(tmp_path / "ep1", "ep1", "find the red bottle", n_steps=3)
    ep2 = _build_episode(tmp_path / "ep2", "ep2", "find the blue cup", n_steps=2)
    report = build_lerobot_dataset([ep1, ep2], repo_id="local/multi", output_root=tmp_path / "ds")
    assert report.ok, report.errors
    assert report.num_written_episodes == 2
    assert report.num_frames == 5

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/multi", root=tmp_path / "ds")
    assert ds.num_episodes == 2
    assert ds.num_frames == 5


# --- field preservation ---------------------------------------------------------


def test_task_preservation(tmp_path):
    ep_dir = _build_episode(tmp_path / "ep1", "ep1", "find the red bottle")
    build_lerobot_dataset([ep_dir], repo_id="local/task", output_root=tmp_path / "ds")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/task", root=tmp_path / "ds")
    for i in range(len(ds)):
        assert ds[i]["task"] == "find the red bottle"


def test_action_preservation(tmp_path):
    ep_dir = _build_episode(tmp_path / "ep1", "ep1", "find it", n_steps=3)
    build_lerobot_dataset([ep_dir], repo_id="local/action", output_root=tmp_path / "ds")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/action", root=tmp_path / "ds")
    for i in range(len(ds)):
        expected = np.array([0.3 + i * 0.01, -0.1], dtype=np.float32)
        np.testing.assert_allclose(ds[i][ACTION_KEY].numpy(), expected, atol=1e-6)


def test_state_ordering_matches_configured_fields(tmp_path):
    ep_dir = _build_episode(tmp_path / "ep1", "ep1", "find it")
    config = WriterConfig(state_fields=("angular_velocity_radps", "linear_velocity_mps"))
    build_lerobot_dataset([ep_dir], repo_id="local/state_order", output_root=tmp_path / "ds", config=config)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/state_order", root=tmp_path / "ds")
    # angular first, then linear, per the configured order (not schema order).
    np.testing.assert_allclose(ds[0][STATE_KEY].numpy(), np.array([0.1, 0.2], dtype=np.float32), atol=1e-6)


def test_schema_1_0_default_state_fields_is_the_full_canonical_state(tmp_path):
    """Regression test: WriterConfig()'s own default (no state_fields given) must stay the
    full 5-field canonical state for schema 1.0/2.0, exactly as it was before state_fields
    became schema-aware -- only schema 3.0 gets a reduced default. A real GPU integration test
    (test_wheel_velocity_fixture_pipeline_integration.py) caught this regressing to a 2-field
    default when first implemented; this is the fast, non-GPU version of that same check."""
    ep_dir = _build_episode(tmp_path / "ep1", "ep1", "find it")
    report = build_lerobot_dataset([ep_dir], repo_id="local/default_state", output_root=tmp_path / "ds",
                                   config=WriterConfig(fps=10))
    assert report.ok, report.errors
    metadata = read_dataset_metadata(tmp_path / "ds")
    assert metadata["state_fields"] == ["x_m", "y_m", "yaw_rad", "linear_velocity_mps", "angular_velocity_radps"]

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/default_state", root=tmp_path / "ds")
    assert list(ds[0][STATE_KEY].shape) == [5]


def test_image_exists_in_written_dataset(tmp_path):
    ep_dir = _build_episode(tmp_path / "ep1", "ep1", "find it")
    build_lerobot_dataset([ep_dir], repo_id="local/image", output_root=tmp_path / "ds")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/image", root=tmp_path / "ds")
    frame = ds[0]
    assert IMAGE_KEY in frame
    assert frame[IMAGE_KEY].shape == (3, 12, 16)


def test_episode_boundaries_preserved(tmp_path):
    ep1 = _build_episode(tmp_path / "ep1", "ep1", "find the red bottle", n_steps=3)
    ep2 = _build_episode(tmp_path / "ep2", "ep2", "find the blue cup", n_steps=2)
    build_lerobot_dataset([ep1, ep2], repo_id="local/boundaries", output_root=tmp_path / "ds")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/boundaries", root=tmp_path / "ds")
    episode_indices = [ds[i]["episode_index"].item() for i in range(len(ds))]
    assert episode_indices == [0, 0, 0, 1, 1]


# --- rejection / optional camera / determinism ----------------------------------


def test_invalid_source_episode_is_rejected_not_repaired(tmp_path):
    valid_dir = _build_episode(tmp_path / "valid", "valid", "find it", n_steps=2)
    invalid_dir = _build_episode(tmp_path / "invalid", "invalid", "find it", n_steps=2)
    # corrupt one row's front_left_path -> MISSING_PRIMARY_CAMERA on validation
    import csv
    from vla.episode import STEP_FIELDS
    rows = list(csv.DictReader((invalid_dir / "steps.csv").open(encoding="utf-8")))
    rows[0]["front_left_path"] = ""
    with (invalid_dir / "steps.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=STEP_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    report = build_lerobot_dataset([valid_dir, invalid_dir], repo_id="local/rejects", output_root=tmp_path / "ds")
    assert report.num_written_episodes == 1
    assert str(invalid_dir) in report.rejected_episodes
    assert any("invalid" in e for e in report.errors)


def test_front_right_disabled_by_default(tmp_path):
    ep_dir = _build_episode(tmp_path / "ep1", "ep1", "find it", with_front_right=True)
    build_lerobot_dataset([ep_dir], repo_id="local/no_right", output_root=tmp_path / "ds")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/no_right", root=tmp_path / "ds")
    assert SECOND_IMAGE_KEY not in ds[0]


def test_front_right_included_when_configured(tmp_path):
    ep_dir = _build_episode(tmp_path / "ep1", "ep1", "find it", with_front_right=True)
    config = WriterConfig(cameras=("front_left", "front_right"))
    build_lerobot_dataset([ep_dir], repo_id="local/with_right", output_root=tmp_path / "ds", config=config)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/with_right", root=tmp_path / "ds")
    assert SECOND_IMAGE_KEY in ds[0]


def test_front_right_missing_when_required_is_reported(tmp_path):
    ep_dir = _build_episode(tmp_path / "ep1", "ep1", "find it", with_front_right=False)
    config = WriterConfig(cameras=("front_left", "front_right"))
    report = build_lerobot_dataset([ep_dir], repo_id="local/missing_right", output_root=tmp_path / "ds", config=config)
    assert not report.ok
    assert any("front_right" in e for e in report.errors)


def test_writer_config_rejects_camera_without_front_left():
    with pytest.raises(ValueError):
        WriterConfig(cameras=("front_right",))


def test_writer_config_rejects_unknown_state_field():
    with pytest.raises(ValueError):
        WriterConfig(state_fields=("not_a_real_field",))


def test_output_root_exists_without_overwrite_is_an_error(tmp_path):
    ep_dir = _build_episode(tmp_path / "ep1", "ep1", "find it")
    out = tmp_path / "ds"
    build_lerobot_dataset([ep_dir], repo_id="local/exists", output_root=out)
    report = build_lerobot_dataset([ep_dir], repo_id="local/exists", output_root=out, overwrite=False)
    assert not report.ok
    assert any("already exists" in e for e in report.errors)


def test_deterministic_repeated_conversion(tmp_path):
    ep1 = _build_episode(tmp_path / "ep1", "ep1", "find the red bottle", n_steps=3)
    ep2 = _build_episode(tmp_path / "ep2", "ep2", "find the blue cup", n_steps=2)

    out_a = tmp_path / "ds_a"
    out_b = tmp_path / "ds_b"
    report_a = build_lerobot_dataset([ep1, ep2], repo_id="local/det", output_root=out_a)
    report_b = build_lerobot_dataset([ep2, ep1], repo_id="local/det", output_root=out_b)  # order shouldn't matter -- sorted internally

    assert report_a.num_frames == report_b.num_frames == 5
    assert read_dataset_metadata(out_a) == read_dataset_metadata(out_b)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds_a = LeRobotDataset("local/det", root=out_a)
    ds_b = LeRobotDataset("local/det", root=out_b)
    for i in range(len(ds_a)):
        np.testing.assert_allclose(ds_a[i][STATE_KEY].numpy(), ds_b[i][STATE_KEY].numpy())
        np.testing.assert_allclose(ds_a[i][ACTION_KEY].numpy(), ds_b[i][ACTION_KEY].numpy())
        assert ds_a[i]["task"] == ds_b[i]["task"]


def test_wheel_velocity_episode_writes_wheel_velocity_action_schema(tmp_path):
    ep_dir = _build_episode(tmp_path / "ep1", "ep1", "find it", wheel_velocity=True)
    out = tmp_path / "ds"
    report = build_lerobot_dataset([ep_dir], repo_id="local/wheel_velocity", output_root=out)
    assert report.ok, report.errors
    metadata = read_dataset_metadata(out)
    assert metadata["schema_version"] == "2.0"
    assert metadata["action_schema"] == "WHEEL_VELOCITY_ACTION_SCHEMA_2_0"
    assert metadata["action_fields"] == ["left_wheel_velocity_mps", "right_wheel_velocity_mps"]


def test_mixing_velocity_and_wheel_velocity_episodes_is_refused(tmp_path):
    legacy = _build_episode(tmp_path / "ep_legacy", "ep_legacy", "find it")
    wheel_velocity_ep = _build_episode(tmp_path / "ep_wv", "ep_wv", "find it", wheel_velocity=True)
    report = build_lerobot_dataset([legacy, wheel_velocity_ep], repo_id="local/mixed", output_root=tmp_path / "ds")
    assert not report.ok
    assert any("refusing to mix" in e for e in report.errors)


# --- schema 3.0 (physical) ------------------------------------------------------


def test_physical_episode_writes_schema_3_0_metadata_with_default_model_state(tmp_path):
    ep_dir = _build_physical_episode(tmp_path / "ep1", "ep1", "find it")
    out = tmp_path / "ds"
    report = build_lerobot_dataset([ep_dir], repo_id="local/physical", output_root=out)
    assert report.ok, report.errors
    metadata = read_dataset_metadata(out)
    assert metadata["schema_version"] == "3.0"
    assert metadata["action_schema"] == "PHYSICAL_TWIST_ACTION_SCHEMA_3_0"
    assert metadata["action_fields"] == ["linear_velocity_mps", "angular_velocity_radps"]
    # Default model-facing state: only the two measured wheel velocities, raw turns/second.
    assert metadata["state_fields"] == ["left_velocity_turns_s", "right_velocity_turns_s"]

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/physical", root=out)
    np.testing.assert_allclose(ds[0][STATE_KEY].numpy(), np.array([1.2, 1.25], dtype=np.float32), atol=1e-6)


def test_physical_episode_can_request_an_explicit_state_subset(tmp_path):
    ep_dir = _build_physical_episode(tmp_path / "ep1", "ep1", "find it")
    out = tmp_path / "ds"
    config = WriterConfig(state_fields=("left_encoder_count", "right_encoder_count"))
    report = build_lerobot_dataset([ep_dir], repo_id="local/physical_subset", output_root=out, config=config)
    assert report.ok, report.errors
    assert read_dataset_metadata(out)["state_fields"] == ["left_encoder_count", "right_encoder_count"]


def test_physical_episode_rejects_state_field_not_valid_for_its_schema(tmp_path):
    ep_dir = _build_physical_episode(tmp_path / "ep1", "ep1", "find it")
    report = build_lerobot_dataset(
        [ep_dir], repo_id="local/physical_bad_state", output_root=tmp_path / "ds",
        config=WriterConfig(state_fields=("x_m", "y_m")),  # valid getter names, but not schema 3.0's fields
    )
    assert not report.ok
    assert any("not valid for schema 3.0" in e for e in report.errors)


def test_mixing_physical_and_wheel_velocity_episodes_is_refused(tmp_path):
    physical = _build_physical_episode(tmp_path / "ep_phys", "ep_phys", "find it")
    wheel_velocity_ep = _build_episode(tmp_path / "ep_wv", "ep_wv", "find it", wheel_velocity=True)
    report = build_lerobot_dataset([physical, wheel_velocity_ep], repo_id="local/mixed_phys", output_root=tmp_path / "ds")
    assert not report.ok
    assert any("refusing to mix" in e for e in report.errors)


def test_physical_dataset_reloads_through_lerobot(tmp_path):
    ep_dir = _build_physical_episode(tmp_path / "ep1", "ep1", "find it")
    out = tmp_path / "ds"
    build_lerobot_dataset([ep_dir], repo_id="local/physical_reload", output_root=out)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/physical_reload", root=out)
    assert ds.num_frames == 3
    sample = ds[0]
    assert STATE_KEY in sample and ACTION_KEY in sample and IMAGE_KEY in sample
    np.testing.assert_allclose(sample[ACTION_KEY].numpy(), np.array([0.3, -0.1], dtype=np.float32), atol=1e-6)


def test_explicit_action_fields_must_match_source_schema(tmp_path):
    ep_dir = _build_episode(tmp_path / "ep1", "ep1", "find it", wheel_velocity=True)
    report = build_lerobot_dataset(
        [ep_dir], repo_id="local/mismatch", output_root=tmp_path / "ds",
        config=WriterConfig(action_fields=("linear_velocity_mps", "angular_velocity_radps")),
    )
    assert not report.ok
    assert any("does not match schema 2.0" in e for e in report.errors)


def test_provenance_and_metadata_written(tmp_path):
    ep_dir = _build_episode(tmp_path / "ep1", "ep1", "find it")
    out = tmp_path / "ds"
    build_lerobot_dataset([ep_dir], repo_id="local/meta", output_root=out)

    metadata = read_dataset_metadata(out)
    assert metadata["schema_version"]
    assert metadata["source_episode_count"] == 1
    assert metadata["camera_configuration"] == ["front_left"]
    assert metadata["state_fields"]
    assert metadata["action_fields"] == ["linear_velocity_mps", "angular_velocity_radps"]

    provenance = read_provenance(out)
    assert provenance["0"]["episode_id"] == "ep1"


def test_reload_through_lerobot(tmp_path):
    ep_dir = _build_episode(tmp_path / "ep1", "ep1", "find it")
    out = tmp_path / "ds"
    build_lerobot_dataset([ep_dir], repo_id="local/reload", output_root=out)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/reload", root=out)
    assert ds.num_episodes == 1
    assert ds.num_frames == 3
    sample = ds[0]
    assert STATE_KEY in sample and ACTION_KEY in sample and IMAGE_KEY in sample


def test_real_fixture_converts_and_reloads(tmp_path):
    out = tmp_path / "ds"
    report = build_lerobot_dataset([SIMPLE_FIXTURE], repo_id="local/fixture", output_root=out)
    assert report.ok, report.errors
    assert report.num_frames == 4

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/fixture", root=out)
    assert ds.num_frames == 4
    assert ds[0]["task"] == "find the red bottle"


@pytest.mark.vla_integration
def test_smolvla_forward_pass_on_written_dataset(tmp_path):
    """End-to-end writer check, as an explicit integration test: a tiny dataset built
    from test fixtures can be written, reloaded by LeRobot, and passed
    through SmolVLA forward inference without schema/shape errors. Requires
    GPU/internet/SmolVLA -- run explicitly with `pytest -m vla_integration`.
    """
    import torch

    from vla.config import load_vla_config, select_device
    from vla.policy import build_dataset, load_smolvla_policy

    out = tmp_path / "ds"
    report = build_lerobot_dataset([SIMPLE_FIXTURE], repo_id="local/smolvla_smoke", output_root=out)
    assert report.ok, report.errors

    config = load_vla_config()
    device, _ = select_device(config)
    loaded = load_smolvla_policy(config.pretrained, "local/smolvla_smoke", device, root=out)
    dataset = build_dataset("local/smolvla_smoke", loaded.policy.config, loaded.dataset_meta, root=out)

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=True, drop_last=False)
    batch = next(iter(dataloader))
    for k, v in batch.items():
        if hasattr(v, "to"):
            batch[k] = v.to(device)
    batch = loaded.preprocessor(batch)

    loaded.policy.train()
    loss, _ = loaded.policy.forward(batch)
    import math
    assert math.isfinite(loss.item())
