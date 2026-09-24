"""Fast, no-GPU/no-network unit tests for src/vla/environment.py. Network
calls (Hub checkpoint/dataset access) are monkeypatched so this file never
needs internet or a real SmolVLA download -- that's what
tests/vla/test_smoke_integration.py (marked vla_integration) is for.
"""
import json

from vla.environment import (
    PreflightCheck,
    PreflightReport,
    capture_environment,
    run_preflight,
    write_environment_json,
)


def test_capture_environment_reports_python_and_platform():
    info = capture_environment()
    assert info.python_version
    assert info.platform


def test_capture_environment_reports_installed_versions():
    # This project's venv has torch/lerobot/transformers installed (see
    # requirements.txt) -- this is a real, cheap check (importlib.metadata
    # lookups only, no model/network access), not mocked.
    info = capture_environment()
    assert info.torch_version is not None
    assert info.lerobot_version is not None
    assert info.transformers_version is not None


def test_write_environment_json_roundtrip(tmp_path):
    info = capture_environment()
    path = tmp_path / "environment.json"
    write_environment_json(info, path)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["python_version"] == info.python_version


def test_preflight_report_ready_when_all_pass():
    report = PreflightReport(checks=[PreflightCheck("A", True), PreflightCheck("B", True)])
    assert report.ready is True


def test_preflight_report_not_ready_if_any_fails():
    report = PreflightReport(checks=[PreflightCheck("A", True), PreflightCheck("B", False, "missing")])
    assert report.ready is False


def test_run_preflight_reports_hub_failure_without_crashing(monkeypatch):
    """A network failure during the Hub-access checks should show up as a
    FAILed check, never raise -- run_preflight always returns a report."""
    import huggingface_hub

    def _boom(*args, **kwargs):
        raise ConnectionError("simulated network failure")

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", _boom)
    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", _boom)

    report = run_preflight()
    checkpoint_check = next(c for c in report.checks if c.name == "Checkpoint access")
    dataset_check = next(c for c in report.checks if c.name == "Dataset access")
    assert checkpoint_check.passed is False
    assert dataset_check.passed is False
    assert report.ready is False


def test_run_preflight_passes_hub_checks_when_reachable(monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", lambda self, repo_id: object())
    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", lambda self, repo_id: object())

    report = run_preflight()
    checkpoint_check = next(c for c in report.checks if c.name == "Checkpoint access")
    dataset_check = next(c for c in report.checks if c.name == "Dataset access")
    assert checkpoint_check.passed is True
    assert dataset_check.passed is True
