"""Install the reviewed Windows lock into an active Python 3.11 environment.

Use --cpu in hosted CI; the default uses CUDA 12.8. The headless OpenCV
package is temporarily present to satisfy LeRobot's declared dependencies.
"""
import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "requirements/windows-cuda128.lock.txt"


def run(*args):
    subprocess.run([sys.executable, "-m", "pip", *args], check=True)


def build_requirements(text, cpu=False):
    pins = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9.+!_-]+", line):
            raise ValueError("Lock must contain exact package pins only; review URLs and options manually")
        name, version = line.split("==", 1)
        key = re.sub(r"[-_.]+", "-", name.lower())
        if key in pins:
            raise ValueError(f"Duplicate lock entry: {key}")
        if key in {"torch", "torchvision"}:
            if not version.endswith("+cu128"):
                raise ValueError(f"Expected CUDA 12.8 wheel pin: {key}")
            if cpu:
                version = version.removesuffix("+cu128") + "+cpu"
        pins[key] = version
    for name in ("torch", "torchvision", "lerobot", "opencv-contrib-python"):
        if name not in pins:
            raise ValueError(f"Missing required pin: {name}")
    if any(name in pins for name in ("opencv-python", "opencv-python-headless", "opencv-contrib-python-headless")):
        raise ValueError("Lock must contain only the final contrib OpenCV distribution")
    return pins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Use CPU torch wheels (CI only)")
    args = parser.parse_args()
    if sys.platform != "win32" or sys.version_info[:2] != (3, 11):
        parser.error("Requires Windows with an active Python 3.11 environment")
    pins = build_requirements(LOCK.read_text(encoding="utf-8-sig"), args.cpu)
    index = "https://download.pytorch.org/whl/" + ("cpu" if args.cpu else "cu128")
    run("install", "--index-url", index, f"torch=={pins['torch']}", f"torchvision=={pins['torchvision']}")
    with tempfile.TemporaryDirectory() as tmp:
        requirements = Path(tmp) / "install.txt"
        requirements.write_text("\n".join(f"{name}=={version}" for name, version in pins.items()) + f"\nopencv-python-headless=={pins['opencv-contrib-python']}\n", encoding="ascii")
        run("install", "--index-url", "https://pypi.org/simple", "-r", str(requirements))
    run("check")
    run("uninstall", "-y", "opencv-python-headless", "opencv-contrib-python")
    run("install", "--index-url", "https://pypi.org/simple", "--no-deps", f"opencv-contrib-python=={pins['opencv-contrib-python']}")
    from importlib.metadata import version
    for name, expected in pins.items():
        if version(name) != expected:
            raise RuntimeError(f"Unexpected installed version: {name}")
    import cv2
    import torch
    import torchvision
    import lerobot
    import transformers
    cv2.TrackerCSRT_create()
    if args.cpu:
        assert torch.version.cuda is None, torch.__version__
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available; verify NVIDIA driver")
        torch.ones(1, device="cuda").sum().item()
    print("Pinned packages, imports, CSRT and selected torch backend verified.")
    print("Known packaging exception: LeRobot declares headless OpenCV; contrib supplies cv2 instead.")


if __name__ == "__main__":
    main()
