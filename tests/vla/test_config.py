from pathlib import Path

from vla.config import DEFAULT_CONFIG_PATH, load_vla_config, select_device


def test_default_config_loads():
    config = load_vla_config()
    assert config.model_type == "smolvla"
    assert config.pretrained == "lerobot/smolvla_base"
    assert config.cameras == ("front_left",)
    # V1 model-facing state is frozen to [v, omega] -- deliberately excludes
    # x_m/y_m/yaw_rad so the first learned policy can't depend on
    # localization/absolute map coordinates. The full canonical RoverState
    # (see vla.schemas.STATE_FIELDS) is unaffected by this.
    assert config.state_fields == ("linear_velocity_mps", "angular_velocity_radps")
    assert config.action_fields == ("linear_velocity_mps", "angular_velocity_radps")
    assert config.language is True
    assert config.schema_version == "1.0"


def test_default_config_path_points_at_real_file():
    assert DEFAULT_CONFIG_PATH.is_file()


def test_action_limits_parsed():
    config = load_vla_config()
    assert config.action_limits.linear_velocity_min < 0 < config.action_limits.linear_velocity_max
    assert config.action_limits.angular_velocity_min < 0 < config.action_limits.angular_velocity_max


def test_hardware_features_parsed():
    config = load_vla_config()
    assert config.hardware_features.front_right_available is True
    assert config.hardware_features.lidar_available is True
    assert config.hardware_features.lidar_used_by_vla is False


def test_load_custom_config_path(tmp_path):
    custom = tmp_path / "vla.yaml"
    custom.write_text(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    config = load_vla_config(custom)
    assert config.model_type == "smolvla"


def test_select_device_falls_back_to_cpu_with_reason(monkeypatch):
    import torch
    config = load_vla_config()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    device, reason = select_device(config)
    assert device.type == "cpu"
    assert reason is not None and "cuda" in reason.lower()


def test_select_device_uses_cuda_when_available(monkeypatch):
    import torch
    config = load_vla_config()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    device, reason = select_device(config)
    assert device.type == "cuda"
    assert reason is None
