"""No network or private artifacts required for registry tests."""
from pathlib import Path

import pytest

from artifacts import registry


def receipt(kind="model"):
    return {"repo_id": "Seeing-Eye-Rover/" + (
                "smolvla-experimental" if kind == "model" else "rover-lerobot"),
            "repo_type": kind, "version": "cycle1", "revision": "a" * 40,
            "manifest_sha256": "b" * 64}


def test_register_and_no_overwrite(tmp_path):
    path = tmp_path / "artifacts.local.json"
    assert registry.load(path)["artifacts"] == {}
    first = registry.register("cycle1-model", receipt(), path=path)
    assert registry.register("cycle1-model", receipt(), path=path) == first
    assert registry.load(path)["artifacts"]["cycle1-model"] == first
    with pytest.raises(ValueError, match="already exists"):
        registry.register("cycle1-model", receipt() | {"revision": "c" * 40}, path=path)
    assert registry.load(path)["artifacts"]["cycle1-model"] == first


@pytest.mark.parametrize("updates", [
    {"revision": "main"}, {"manifest_sha256": "not-a-hash"},
    {"repo_id": "outside/model"}, {"repo_type": "dataset"},
    {"version": "../bad"}, {"token": "not-accepted"},
])
def test_reject_invalid_receipt(tmp_path, updates):
    path = tmp_path / "registry.json"
    with pytest.raises(ValueError):
        registry.register("cycle1", receipt() | updates, path=path)
    assert not path.exists()


def test_dataset_id_required(tmp_path):
    with pytest.raises(ValueError, match="dataset ID"):
        registry.register("cycle1", receipt("dataset"), path=tmp_path / "registry.json")


def test_resolve_dataset_and_model(tmp_path, monkeypatch):
    path = tmp_path / "registry.json"
    root = tmp_path / "cached"
    calls = []
    def fake_download(*args, **kwargs):
        calls.append((args, kwargs))
        return root
    monkeypatch.setattr(registry, "download", fake_download)
    registry.register("cycle1-model", receipt(), path=path)
    registry.register("cycle1-data", receipt("dataset"), "rover/full_episode_v1_success", path)
    model = registry.resolve("cycle1-model", path, offline=True, kind="model")
    assert model["checkpoint"] == str(root)
    data = registry.resolve("cycle1-data", path, offline=True, cache_dir=tmp_path, kind="dataset")
    assert data["dataset_root"] == str(root)
    assert data["splits"] == str(root / "splits.yaml")
    assert data["repo_id_for_training"] == "rover/full_episode_v1_success"
    assert calls[-1] == (("rover-lerobot", "cycle1", "a" * 40, "b" * 64),
                         {"offline": True, "cache_dir": tmp_path})
    with pytest.raises(ValueError, match="type"):
        registry.resolve("cycle1-data", path, kind="model")
    with pytest.raises(ValueError, match="Unknown"):
        registry.resolve("missing", path)
    assert len(calls) == 2


def test_corrupt_registry_fails_closed(tmp_path):
    path = tmp_path / "registry.json"
    path.write_text('{"schema": 1, "artifacts": {"bad": {}}}')
    with pytest.raises(ValueError):
        registry.load(path)
