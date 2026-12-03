"""Capture and check the external VLA stack's environment: Python/torch/
CUDA/LeRobot/transformers versions, GPU, and reachability of the Hub
resources the smoke test depends on. Nothing here touches the rover schema layer
(src/vla/schemas.py etc.) -- this module is entirely about the external
stack (LeRobot + SmolVLA) working at all.
"""
from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]


def _package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _current_git_commit() -> Optional[str]:
    """This repo's own commit -- so a later LeRobot update doesn't quietly
    change results under us without also being traceable to which version
    of our own code produced them."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=5,
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


@dataclass
class EnvironmentInfo:
    python_version: str
    platform: str
    torch_version: Optional[str] = None
    torch_cuda_version: Optional[str] = None
    cuda_available: bool = False
    gpu_name: Optional[str] = None
    gpu_total_memory_mb: Optional[float] = None
    lerobot_version: Optional[str] = None
    transformers_version: Optional[str] = None
    huggingface_hub_version: Optional[str] = None
    smolvla_checkpoint: Optional[str] = None
    git_commit: Optional[str] = None


def capture_environment(smolvla_checkpoint: Optional[str] = None) -> EnvironmentInfo:
    info = EnvironmentInfo(python_version=sys.version, platform=platform.platform())

    try:
        import torch
        info.torch_version = torch.__version__
        info.torch_cuda_version = torch.version.cuda
        info.cuda_available = torch.cuda.is_available()
        if info.cuda_available:
            info.gpu_name = torch.cuda.get_device_name(0)
            info.gpu_total_memory_mb = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
    except ImportError:
        pass

    info.lerobot_version = _package_version("lerobot")
    info.transformers_version = _package_version("transformers")
    info.huggingface_hub_version = _package_version("huggingface_hub")
    info.smolvla_checkpoint = smolvla_checkpoint
    info.git_commit = _current_git_commit()
    return info


def write_environment_json(info: EnvironmentInfo, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(info), indent=2) + "\n", encoding="utf-8")


@dataclass
class PreflightCheck:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class PreflightReport:
    checks: list[PreflightCheck] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return all(c.passed for c in self.checks)


def run_preflight(config=None) -> PreflightReport:
    """Check every dependency the VLA stack needs, one at a time, so a failure
    points at exactly what's missing instead of an opaque import trace deep
    in smoke_test.py."""
    report = PreflightReport()

    major, minor = sys.version_info[:2]
    report.checks.append(PreflightCheck("Python", (major, minor) >= (3, 10), f"{major}.{minor}"))

    try:
        import torch
        report.checks.append(PreflightCheck("PyTorch", True, torch.__version__))
    except ImportError as exc:
        report.checks.append(PreflightCheck("PyTorch", False, str(exc)))
        report.checks.append(PreflightCheck("CUDA", False, "torch not importable"))
        report.checks.append(PreflightCheck("GPU", False, "torch not importable"))
    else:
        cuda_ok = torch.cuda.is_available()
        report.checks.append(PreflightCheck("CUDA", cuda_ok, torch.version.cuda or "not available"))
        if cuda_ok:
            report.checks.append(PreflightCheck("GPU", True, torch.cuda.get_device_name(0)))
        else:
            report.checks.append(PreflightCheck("GPU", False, "no CUDA device visible"))

    try:
        import lerobot  # noqa: F401
        report.checks.append(PreflightCheck("LeRobot", True, _package_version("lerobot") or "unknown version"))
    except ImportError as exc:
        report.checks.append(PreflightCheck("LeRobot", False, str(exc)))

    try:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: F401
        report.checks.append(PreflightCheck("SmolVLA", True, "lerobot.policies.smolvla importable"))
    except ImportError as exc:
        report.checks.append(PreflightCheck("SmolVLA", False, str(exc)))

    pretrained = config.pretrained if config is not None else "lerobot/smolvla_base"
    repo_id = config.reference_dataset_repo_id if config is not None else "lerobot/svla_so100_pickplace"

    try:
        from huggingface_hub import HfApi
        api = HfApi()
        api.model_info(pretrained)
        report.checks.append(PreflightCheck("Checkpoint access", True, pretrained))
    except Exception as exc:  # noqa: BLE001 -- report any Hub failure, not just network ones
        report.checks.append(PreflightCheck("Checkpoint access", False, f"{pretrained}: {exc}"))

    try:
        from huggingface_hub import HfApi
        api = HfApi()
        api.dataset_info(repo_id)
        report.checks.append(PreflightCheck("Dataset access", True, repo_id))
    except Exception as exc:  # noqa: BLE001
        report.checks.append(PreflightCheck("Dataset access", False, f"{repo_id}: {exc}"))

    return report


def print_preflight_report(report: PreflightReport) -> None:
    print("VLA Environment Preflight\n")
    for check in report.checks:
        status = "PASS" if check.passed else "FAIL"
        detail = f" ({check.detail})" if check.detail else ""
        print(f"{check.name + ':':<20}{status}{detail}")
    print()
    print("READY" if report.ready else "NOT READY")
