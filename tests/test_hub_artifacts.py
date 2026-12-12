"""Offline tests for reviewed artifact transfer and integrity checks."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from artifacts import hub

REV = "a" * 40


@pytest.fixture
def model(tmp_path):
    root = tmp_path / "checkpoint"
    root.mkdir()
    for file in hub.MODEL_REQUIRED:
        (root / file).write_bytes(b"fixture")
    return root


def planned(model):
    return hub.plan("smolvla-experimental", "cycle1", model)["manifest_sha256"]


def fake_hub(monkeypatch, private=True, existing=(), snapshot=None):
    calls = []
    class Api:
        def __init__(self, **kwargs):
            assert kwargs == {"endpoint": hub.ENDPOINT, "token": True}
        def repo_info(self, **kwargs):
            return SimpleNamespace(private=private, sha=REV)
        def list_repo_files(self, **kwargs):
            assert kwargs["revision"] == REV
            return list(existing)
        def create_commit(self, **kwargs):
            assert kwargs["parent_commit"] == REV
            calls.append(kwargs)
            return SimpleNamespace(oid="b" * 40)
    def snap(**kwargs):
        calls.append(kwargs)
        return str(snapshot)
    monkeypatch.setattr(hub, "hub", lambda: SimpleNamespace(
        HfApi=Api, CommitOperationAdd=lambda **kw: kw, snapshot_download=snap))
    return calls


def test_plan_is_deterministic_and_local(model, monkeypatch):
    monkeypatch.setattr(hub, "hub", lambda: pytest.fail("network on plan"))
    assert planned(model) == planned(model)
    assert len(planned(model)) == 64


@pytest.mark.parametrize("name", ["training_state.pt", ".env", "secret.json", "model.py"])
def test_unexpected_file_blocks(model, name):
    (model / name).write_text("fixture")
    with pytest.raises(ValueError):
        planned(model)


def test_pointer_blocks(model):
    (model / "model.safetensors").write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(ValueError, match="pointer"):
        planned(model)


def test_changed_plan_blocks(model, monkeypatch):
    digest = planned(model)
    (model / "config.json").write_text("changed")
    calls = fake_hub(monkeypatch)
    with pytest.raises(ValueError, match="differs"):
        hub.publish("smolvla-experimental", "cycle1", model, digest, True)
    assert not calls


def test_requires_review(model, monkeypatch):
    calls = fake_hub(monkeypatch)
    with pytest.raises(ValueError, match="review"):
        hub.publish("smolvla-experimental", "cycle1", model, planned(model))
    assert not calls


@pytest.mark.parametrize("private,existing", [(False, []), (True, ["artifacts/cycle1/config.json"]),
                                              (True, ["artifacts/CYCLE1/config.json"])])
def test_refuses_public_or_existing_version(model, monkeypatch, private, existing):
    calls = fake_hub(monkeypatch, private, existing)
    with pytest.raises(ValueError):
        hub.publish("smolvla-experimental", "cycle1", model, planned(model), True)
    assert not calls


def test_commit_pins_parent_and_returns_revision(model, monkeypatch):
    calls = fake_hub(monkeypatch)
    digest = planned(model)
    result = hub.publish("smolvla-experimental", "cycle1", model, digest, True)
    assert result["revision"] == "b" * 40
    assert result["manifest_sha256"] == digest
    assert {op["path_in_repo"] for op in calls[0]["operations"]} == {
        f"artifacts/cycle1/{p}" for p in hub.MODEL_REQUIRED | {hub.MANIFEST}}


def test_dataset_needs_splits(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "meta/info.json").write_text("{}")
    (tmp_path / "data/episode.parquet").write_bytes(b"fixture")
    (tmp_path / "rover_dataset_metadata.yaml").write_text("schema_version: 3.0")
    (tmp_path / "rover_provenance.json").write_text("{}")
    with pytest.raises(ValueError):
        hub.plan("rover-lerobot", "v1", tmp_path)
    (tmp_path / "splits.yaml").write_text("train: []")
    manifest = hub.plan("rover-lerobot", "v1", tmp_path)["manifest"]
    assert manifest["repo_type"] == "dataset"
    assert "splits.yaml" in manifest["files"]


def test_offline_download_and_corruption(tmp_path, model, monkeypatch):
    root = tmp_path / "artifacts/cycle1"
    root.parent.mkdir()
    model.rename(root)
    data = hub.manifest_bytes("Seeing-Eye-Rover/smolvla-experimental", "model", "cycle1",
                              hub.source_files(root, "model", None))
    digest = hub.hashlib.sha256(data).hexdigest()
    (root / hub.MANIFEST).write_bytes(data)
    calls = fake_hub(monkeypatch, snapshot=tmp_path)
    assert hub.download("smolvla-experimental", "cycle1", REV, digest, offline=True) == root
    assert calls[0]["local_files_only"] is True
    assert calls[0]["revision"] == REV
    (root / "config.json").write_text("changed")
    with pytest.raises(ValueError, match="integrity"):
        hub.download("smolvla-experimental", "cycle1", REV, digest, offline=True)


@pytest.mark.parametrize("version", ["../v1", "main/path", ".hidden", "v1*"])
def test_bad_version(version):
    with pytest.raises(ValueError):
        hub.target("smolvla", version)


def test_unpinned_download(monkeypatch):
    monkeypatch.setattr(hub, "hub", lambda: pytest.fail("network for invalid ref"))
    with pytest.raises(ValueError):
        hub.download("smolvla", "v1", "main", "a" * 64)

@pytest.mark.parametrize("missing", ["rover_dataset_metadata.yaml", "rover_provenance.json"])
def test_dataset_requires_rover_sidecars(tmp_path, missing):
    (tmp_path / "meta").mkdir()
    (tmp_path / "data").mkdir()
    for name in hub.DATASET_REQUIRED:
        if name != missing:
            (tmp_path / name).write_text("{}")
    (tmp_path / "data/episode.parquet").write_bytes(b"fixture")
    with pytest.raises(ValueError, match="sidecars"):
        hub.plan("rover-lerobot", "v1", tmp_path)


def test_dataset_rejects_unreviewed_yaml():
    assert not hub.allowed("dataset", "other.yaml")
    assert not hub.allowed("dataset", "meta/secrets.yaml")
    assert hub.allowed("dataset", "rover_dataset_metadata.yaml")
