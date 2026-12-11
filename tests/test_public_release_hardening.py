"""Regression checks for public-release defaults and trusted checkpoint handling."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

import os
import sys

def find_bash():
    if sys.platform == "win32":
        candidates = [
            Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            / "Git" / "bin" / "bash.exe",

            Path(os.environ.get("LOCALAPPDATA", ""))
            / "Programs" / "Git" / "bin" / "bash.exe",
        ]

        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)

    bash = shutil.which("bash")

    # Reject the Windows WSL launcher.
    if bash and "windowsapps" in bash.lower():
        return None

    return bash


def test_shell_wrappers_have_tracked_helpers_and_help():
    bash = find_bash()
    if bash is None:
        pytest.skip("Compatible Bash installation not found")
    for path in sorted((ROOT / "bin").glob("*.sh")):
        subprocess.run([bash, "-n", str(path)], check=True, cwd=ROOT)
        result = subprocess.run(
            [bash, str(path), "--help"], check=True, cwd=ROOT,
            capture_output=True, text=True,
        )
        assert "Usage:" in result.stdout, path.name


def test_new_rng_state_is_restricted_load_compatible(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    from vla.training import capture_rng_state, restore_rng_state, load_training_state

    monkeypatch.delenv("ROVER_TRUST_LEGACY_CHECKPOINT", raising=False)
    state = capture_rng_state()
    expected = np.random.random(5)
    path = tmp_path / "state.pt"
    torch.save({"rng_state": state}, path)
    restored = load_training_state(path)
    restore_rng_state(restored["rng_state"])
    assert np.array_equal(expected, np.random.random(5))


def test_legacy_numpy_state_requires_explicit_trust(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    from vla.training import load_training_state

    path = tmp_path / "legacy.pt"
    torch.save({"numpy": np.random.get_state()}, path)
    monkeypatch.delenv("ROVER_TRUST_LEGACY_CHECKPOINT", raising=False)
    with pytest.raises(ValueError, match="Restricted checkpoint load failed"):
        load_training_state(path)
    monkeypatch.setenv("ROVER_TRUST_LEGACY_CHECKPOINT", "1")
    assert np.array_equal(load_training_state(path)["numpy"][1], np.random.get_state()[1])


def test_dashboard_binds_loopback_by_default():
    # Import only if the dashboard's dependencies are present.
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import vla_dashboard
        assert vla_dashboard.DEFAULT_DASHBOARD_HOST == "127.0.0.1"
    finally:
        sys.path.pop(0)
