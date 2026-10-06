"""Manifest/metadata writing for curated datasets.

Every promoted dataset directory gets manifest.json (machine-readable
sample/sequence index) and metadata.yaml (provenance: when, by what, from
which sources) -- see Day 5 spec sections 7-8.
"""
from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path

import yaml

from data.schemas import DATASET_SCHEMA_VERSION


def current_git_commit(repo_root: Path | None = None) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root, capture_output=True, text=True, timeout=5, check=True,
        )
        return result.stdout.strip()
    except Exception:
        return None


def write_metadata(
    path: Path,
    *,
    name: str,
    version: int,
    created_by_script: str,
    source_sessions: list[str],
    counts: dict[str, int],
    modalities: list[str],
    purpose: list[str],
    license: str = "project_internal",
    notes: str = "",
    repo_root: Path | None = None,
) -> None:
    metadata = {
        "name": name,
        "version": version,
        "schema_version": DATASET_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "created_by_script": created_by_script,
        "git_commit": current_git_commit(repo_root),
        "source_sessions": source_sessions,
        **counts,
        "modalities": modalities,
        "purpose": purpose,
        "license": license,
        "notes": notes,
    }
    path.write_text(yaml.safe_dump(metadata, default_flow_style=False, sort_keys=False), encoding="utf-8")

