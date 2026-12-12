"""Local, private registry of immutable Hub artifact references."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from artifacts.hub import DIGEST, PART, REPOSITORIES, SHA, download, target

DEFAULT_REGISTRY = Path(__file__).resolve().parents[2] / "configs" / "artifacts.local.json"


def validate_alias(alias):
    if not isinstance(alias, str) or not PART.fullmatch(alias) or alias.endswith("."):
        raise ValueError("Invalid artifact alias")


def entry_from_receipt(receipt, dataset_id=None):
    required = {"repo_id", "repo_type", "version", "revision", "manifest_sha256"}
    if not isinstance(receipt, dict) or set(receipt) != required or not all(
            isinstance(v, str) for v in receipt.values()):
        raise ValueError("Expected exact publish receipt fields")
    aliases = [name for name, identity in REPOSITORIES.items()
               if identity == (receipt["repo_id"], receipt["repo_type"])]
    if len(aliases) != 1:
        raise ValueError("Receipt repository is not configured")
    repo = aliases[0]
    target(repo, receipt["version"])
    if not SHA.fullmatch(receipt["revision"]) or not DIGEST.fullmatch(receipt["manifest_sha256"]):
        raise ValueError("Receipt requires exact revision and manifest hash")
    if receipt["repo_type"] == "dataset":
        if not isinstance(dataset_id, str) or len(dataset_id.split("/")) != 2 or not all(
                PART.fullmatch(p) and not p.endswith(".") for p in dataset_id.split("/")):
            raise ValueError("A valid original LeRobot dataset ID is required")
    elif dataset_id is not None:
        raise ValueError("Dataset ID is only valid for datasets")
    return {"repository": repo, **receipt, "dataset_id": dataset_id}


def load(path=DEFAULT_REGISTRY):
    path = Path(path)
    if not path.exists():
        return {"schema": 1, "artifacts": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or set(data) != {"schema", "artifacts"} or
            data["schema"] != 1 or not isinstance(data["artifacts"], dict)):
        raise ValueError("Invalid registry schema")
    for alias, entry in data["artifacts"].items():
        validate_alias(alias)
        if not isinstance(entry, dict):
            raise ValueError("Invalid registry entry")
        receipt = {k: v for k, v in entry.items() if k not in {"repository", "dataset_id"}}
        if entry != entry_from_receipt(receipt, entry.get("dataset_id")):
            raise ValueError("Invalid registry entry")
    return data


def register(alias, receipt, dataset_id=None, path=DEFAULT_REGISTRY):
    """Record a receipt; use a new alias for a new revision. Single local writer."""
    validate_alias(alias)
    entry = entry_from_receipt(receipt, dataset_id)
    path = Path(path)
    data = load(path)
    existing = data["artifacts"].get(alias)
    if existing is not None:
        if existing != entry:
            raise ValueError("Alias already exists; choose a new alias")
        return entry
    data["artifacts"][alias] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".artifact-registry-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, sort_keys=True, indent=2)
            stream.write("\n")
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    return entry


def resolve(alias, path=DEFAULT_REGISTRY, offline=False, cache_dir=None, kind=None):
    validate_alias(alias)
    entry = load(path)["artifacts"].get(alias)
    if entry is None:
        raise ValueError("Unknown artifact alias")
    if kind is not None and entry["repo_type"] != kind:
        raise ValueError("Artifact type does not match requested kind")
    root = download(entry["repository"], entry["version"], entry["revision"],
                    entry["manifest_sha256"], offline=offline, cache_dir=cache_dir)
    result = {"alias": alias, **entry, "path": str(root)}
    if entry["repo_type"] == "dataset":
        result.update(dataset_root=str(root), splits=str(root / "splits.yaml"),
                      repo_id_for_training=entry["dataset_id"])
    else:
        result["checkpoint"] = str(root)
    return result
