"""Loader/accessor for configs/datasets.yaml, the authoritative dataset registry.

Deliberately thin: this module reads and writes the registry file; it does
not decide *when* a dataset's status should change (validate_data.py does
that, and only it should -- per Day 5 spec, "Do not manually mark a
dataset VALIDATED. The validation script should determine validation
state").
"""
from __future__ import annotations

from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY_PATH = _REPO_ROOT / "configs" / "datasets.yaml"

VALID_STATUSES = ["PLANNED", "DOWNLOADING", "AVAILABLE", "VALIDATED", "IN_USE", "COLLECTING", "DEPRECATED"]


def load_registry(path: Path | None = None) -> dict:
    path = path or DEFAULT_REGISTRY_PATH
    if not path.is_file():
        return {"datasets": []}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {"datasets": []}


def save_registry(data: dict, path: Path | None = None) -> None:
    path = path or DEFAULT_REGISTRY_PATH
    path.write_text(yaml.safe_dump(data, default_flow_style=False, sort_keys=False), encoding="utf-8")


def get_dataset(name: str, path: Path | None = None) -> dict | None:
    data = load_registry(path)
    for entry in data.get("datasets", []):
        if entry.get("name") == name:
            return entry
    return None


def list_datasets(path: Path | None = None) -> list[dict]:
    return load_registry(path).get("datasets", [])


def set_dataset_field(name: str, field: str, value, path: Path | None = None) -> bool:
    """Update one field on a named entry, in place. Returns False if the
    dataset isn't in the registry (never silently creates a new entry)."""
    path = path or DEFAULT_REGISTRY_PATH
    data = load_registry(path)
    for entry in data.get("datasets", []):
        if entry.get("name") == name:
            entry[field] = value
            save_registry(data, path)
            return True
    return False
