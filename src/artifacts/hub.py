"""Explicit private Hub transfers for reviewed rover artifacts; no model loading."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from pathlib import Path

ENDPOINT = "https://huggingface.co"
REPOSITORIES = {
    "SmolVLA": ("Seeing-Eye-Rover/SmolVLA", "model"),
    "SmolVLA-experimental": ("Seeing-Eye-Rover/SmolVLA-experimental", "model"),
    "rover-lerobot": ("Seeing-Eye-Rover/rover-lerobot", "dataset"),
}
MANIFEST = "artifact-manifest.json"
DATASET_REQUIRED = {"meta/info.json", "splits.yaml", "rover_dataset_metadata.yaml", "rover_provenance.json"}
SHA = re.compile(r"[0-9a-f]{40}")
DIGEST = re.compile(r"[0-9a-f]{64}")
PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
MAX_FILES = 1000
MODEL_REQUIRED = {"config.json", "model.safetensors", "policy_preprocessor.json",
                  "policy_postprocessor.json"}
MODEL_PROCESSOR = re.compile(r"policy_(pre|post)processor_step_[0-9]+_[A-Za-z0-9_]+\.safetensors")


def hub():
    # Keep CPU unit tests and local planning independent of Hub authentication.
    import huggingface_hub
    return huggingface_hub


def target(name, version):
    if name not in REPOSITORIES or not PART.fullmatch(version) or version.endswith("."):
        raise ValueError("Unknown artifact repository or invalid version")
    repo, kind = REPOSITORIES[name]
    return repo, kind, f"artifacts/{version}"


def safe_path(path):
    parts = path.split("/")
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                *(f"LPT{i}" for i in range(1, 10))}
    return all(PART.fullmatch(p) and not p.endswith(".") and
               p.split(".")[0].upper() not in reserved for p in parts)


def allowed(kind, path):
    if not safe_path(path):
        return False
    if kind == "model":
        return path in MODEL_REQUIRED or MODEL_PROCESSOR.fullmatch(path) is not None
    parts = path.split("/")
    return (path in DATASET_REQUIRED or
            (len(parts) >= 2 and parts[0] in {"meta", "data", "videos"} and
             Path(path).suffix.lower() in {".json", ".jsonl", ".parquet", ".mp4"}))


def check_layout(kind, paths):
    if not paths or len(paths) > MAX_FILES or any(not allowed(kind, p) for p in paths):
        raise ValueError("Unexpected artifact file or file count; use a reviewed staging directory")
    if len({p.casefold() for p in paths}) != len(paths):
        raise ValueError("Duplicate or case-colliding paths")
    if kind == "model" and not MODEL_REQUIRED <= set(paths):
        raise ValueError("Missing required model configuration, processors or weights")
    if kind == "dataset" and (not DATASET_REQUIRED <= set(paths) or
                              not any(p.startswith("data/") and p.endswith(".parquet") for p in paths)):
        raise ValueError("Dataset requires meta/info.json, parquet, splits.yaml and both rover sidecars")


def fingerprint(path):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            digest.update(chunk)
    return {"size": size, "sha256": digest.hexdigest()}


def reject_link(path):
    info = path.lstat()
    if path.is_symlink() or getattr(info, "st_file_attributes", 0) & 0x400:
        raise ValueError("Symlinks and reparse points are not accepted in upload staging")
    if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
        raise ValueError("Only ordinary files and directories are accepted")


def source_files(root, kind, splits):
    reject_link(root)
    if not root.is_dir():
        raise ValueError("Artifact source must be a directory")
    files = {}
    for directory, dirs, names in os.walk(root, followlinks=False):
        for name in dirs + names:
            reject_link(Path(directory) / name)
        for name in names:
            file = Path(directory) / name
            if not file.is_file():
                raise ValueError("Expected a regular artifact file")
            files[file.relative_to(root).as_posix()] = file
    if kind == "dataset":
        if splits is not None:
            reject_link(splits)
            if "splits.yaml" in files or not splits.is_file():
                raise ValueError("Provide exactly one reviewed split manifest")
            files["splits.yaml"] = splits
    elif splits is not None:
        raise ValueError("Split manifest is only supported for datasets")
    check_layout(kind, list(files))
    return files


def manifest_bytes(repo, kind, version, files):
    manifest = {"schema": 1, "repo_id": repo, "repo_type": kind, "version": version,
                "files": {name: fingerprint(file) for name, file in sorted(files.items())}}
    # Reject Git LFS pointers rather than transferring them as real weights.
    for file in files.values():
        with file.open("rb") as stream:
            if stream.read(43).startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError("Git LFS pointer detected; run git lfs pull first")
    return (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")


def plan(name, version, root, splits=None):
    repo, kind, _ = target(name, version)
    files = source_files(root, kind, splits)
    data = manifest_bytes(repo, kind, version, files)
    return {"manifest": json.loads(data), "manifest_sha256": hashlib.sha256(data).hexdigest()}


def publish(name, version, root, expected_manifest, reviewed=False, splits=None):
    if not reviewed or not DIGEST.fullmatch(expected_manifest):
        raise ValueError("An explicit review confirmation and exact plan hash are required")
    repo, kind, prefix = target(name, version)
    files = source_files(root, kind, splits)
    with tempfile.TemporaryDirectory(prefix="rover-hub-") as temp:
        stage = Path(temp)
        staged = {}
        for name_in_artifact, file in files.items():
            destination = stage / name_in_artifact
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, destination)
            staged[name_in_artifact] = destination
        data = manifest_bytes(repo, kind, version, staged)
        if hashlib.sha256(data).hexdigest() != expected_manifest:
            raise ValueError("Artifact differs from the reviewed plan; generate a new plan")
        manifest_file = stage / MANIFEST
        manifest_file.write_bytes(data)
        staged[MANIFEST] = manifest_file
        client = hub()
        api = client.HfApi(endpoint=ENDPOINT, token=True)
        info = api.repo_info(repo_id=repo, repo_type=kind, revision="main")
        if info.private is not True or not SHA.fullmatch(info.sha or ""):
            raise ValueError("Destination must be an existing private repository with a valid head")
        existing = api.list_repo_files(repo_id=repo, repo_type=kind, revision=info.sha)
        if any(p.casefold() == prefix.casefold() or
               p.casefold().startswith(prefix.casefold() + "/") for p in existing):
            raise ValueError("Artifact version already exists; use a new version")
        operations = [client.CommitOperationAdd(path_in_repo=f"{prefix}/{p}",
                                                 path_or_fileobj=str(file))
                      for p, file in sorted(staged.items())]
        # A single optimistic-lock commit prevents overwriting a concurrently added version.
        result = api.create_commit(repo_id=repo, repo_type=kind, revision="main",
                                   parent_commit=info.sha, operations=operations,
                                   commit_message=f"Add reviewed artifact {version}")
        if not SHA.fullmatch(result.oid or ""):
            raise RuntimeError("Hub did not return an exact commit revision")
        return {"repo_id": repo, "repo_type": kind, "version": version,
                "revision": result.oid, "manifest_sha256": expected_manifest}


def verify(root, repo, kind, version, expected_manifest):
    data = (root / MANIFEST).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_manifest:
        raise ValueError("Manifest hash mismatch")
    manifest = json.loads(data)
    if (manifest.get("schema"), manifest.get("repo_id"), manifest.get("repo_type"),
            manifest.get("version")) != (1, repo, kind, version):
        raise ValueError("Manifest identity mismatch")
    files = manifest["files"]
    if not isinstance(files, dict):
        raise ValueError("Invalid manifest file inventory")
    check_layout(kind, list(files))
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != set(files) | {MANIFEST}:
        raise ValueError("Artifact file inventory mismatch")
    for name, expected in files.items():
        if fingerprint(root / name) != expected:
            raise ValueError("Artifact file integrity mismatch")


def download(name, version, revision, expected_manifest, offline=False, cache_dir=None):
    repo, kind, prefix = target(name, version)
    if not SHA.fullmatch(revision) or not DIGEST.fullmatch(expected_manifest):
        raise ValueError("Exact commit and manifest SHA-256 required")
    client = hub()
    if not offline:
        info = client.HfApi(endpoint=ENDPOINT, token=True).repo_info(
            repo_id=repo, repo_type=kind, revision=revision)
        if info.private is not True or info.sha != revision:
            raise ValueError("Repository is not private or revision does not match")
    snapshot = Path(client.snapshot_download(repo_id=repo, repo_type=kind, revision=revision,
                                            allow_patterns=[prefix + "/*"], endpoint=ENDPOINT,
                                            token=False if offline else True,
                                            local_files_only=offline, cache_dir=cache_dir))
    root = snapshot / prefix
    verify(root, repo, kind, version, expected_manifest)
    return root
