import importlib.util
from pathlib import Path
import pytest

SPEC = importlib.util.spec_from_file_location("windows_install", Path(__file__).resolve().parents[1] / "scripts/install_windows.py")
installer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(installer)
SAMPLE = "torch==2.10.0+cu128\ntorchvision==0.25.0+cu128\nlerobot==0.4.4\nopencv-contrib-python==4.12.0.88\n"


def test_cpu_variant_changes_only_torch_wheels():
    cpu = installer.build_requirements(SAMPLE, True)
    gpu = installer.build_requirements(SAMPLE)
    assert cpu["torch"] == "2.10.0+cpu"
    assert cpu["torchvision"] == "0.25.0+cpu"
    assert {k for k in cpu if cpu[k] != gpu[k]} == {"torch", "torchvision"}


@pytest.mark.parametrize("extra", ["thing @ file:///tmp/local", "--extra-index-url https://example.invalid", "torch==1.0", "opencv-python-headless==4.12.0.88"])
def test_unsafe_or_conflicting_lock(extra):
    with pytest.raises(ValueError):
        installer.build_requirements(SAMPLE + extra + "\n")
