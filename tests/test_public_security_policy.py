import importlib.util
from pathlib import Path
import subprocess

import pytest

SPEC = importlib.util.spec_from_file_location("public_security", Path(__file__).resolve().parents[1] / "scripts/check_public_security.py")
policy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(policy)


@pytest.mark.parametrize("address", ["123+example@users.noreply.github.com", "example@users.noreply.github.com", "noreply@github.com", "author@contributors.invalid", "49699333+dependabot[bot]@users.noreply.github.com"])
def test_approved_identity(address):
    assert policy.APPROVED.fullmatch(address)


@pytest.mark.parametrize("address", ["user@example.com", "user@gmail.com", "123+dependabot[bot]@users.noreply.github.com", "49699333+other[bot]@users.noreply.github.com", "noreply@github.com.example.com"])
def test_rejected_identity(address):
    assert not policy.APPROVED.fullmatch(address)


@pytest.mark.parametrize("path", ["datasets/raw/capture.csv", "datasets/custom/frame.png", "outputs/live_tracking/video.mp4", "training_state.pt", "email-map.txt", "bin/rover.env", "foo/.env", "foo/private.pem", "foo/.ssh/id_rsa", "recording.mcap"])
def test_blocked_paths(path):
    assert policy.blocked(path)


@pytest.mark.parametrize("path", ["datasets/raw/README.md", "datasets/custom/__init__.py", "bin/rover.env.example", "tests/fixtures/frame.png", "src/model.py", "model.safetensors"])
def test_permitted_paths(path):
    assert not policy.blocked(path)


def test_transient_private_file_is_detected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    def git(*args):
        return subprocess.check_output(["git", *args])
    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "123+test@users.noreply.github.com")
    git("commit", "--allow-empty", "-qm", "base")
    base = git("rev-parse", "HEAD").decode().strip()
    Path("training_state.pt").write_text("synthetic test fixture")
    git("add", "training_state.pt")
    git("commit", "-qm", "add fixture")
    git("rm", "training_state.pt")
    git("commit", "-qm", "remove fixture")
    assert policy.check() == 0
    assert policy.check(base) == 1
