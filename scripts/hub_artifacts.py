"""Plan, publish and download reviewed private rover artifacts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from artifacts.hub import REPOSITORIES, download, plan, publish
from artifacts.registry import DEFAULT_REGISTRY, load, register, resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "publish", "download"):
        sub = commands.add_parser(command)
        sub.add_argument("--repo", choices=REPOSITORIES, required=True)
        sub.add_argument("--version", required=True)
        if command in {"plan", "publish"}:
            sub.add_argument("--source", type=Path, required=True)
            sub.add_argument("--splits", type=Path)
        if command in {"publish", "download"}:
            sub.add_argument("--manifest-sha256", required=True)
        if command == "publish":
            sub.add_argument("--confirm-reviewed", action="store_true")
        if command == "download":
            sub.add_argument("--revision", required=True)
            sub.add_argument("--offline", action="store_true")
            sub.add_argument("--cache-dir", type=Path)
    for command in ("register", "list", "resolve"):
        sub = commands.add_parser(command)
        sub.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
        if command != "list":
            sub.add_argument("--alias", required=True)
        if command == "register":
            sub.add_argument("--receipt", type=Path, required=True)
            sub.add_argument("--dataset-id")
        if command == "resolve":
            sub.add_argument("--kind", choices=["model", "dataset"])
            sub.add_argument("--offline", action="store_true")
            sub.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        result = plan(args.repo, args.version, args.source, args.splits)
    elif args.command == "publish":
        result = publish(args.repo, args.version, args.source, args.manifest_sha256,
                         args.confirm_reviewed, args.splits)
    elif args.command == "register":
        result = register(args.alias, json.loads(args.receipt.read_text(encoding="utf-8-sig")),
                          args.dataset_id, args.registry)
    elif args.command == "list":
        result = load(args.registry)
    elif args.command == "resolve":
        result = resolve(args.alias, args.registry, args.offline, args.cache_dir, args.kind)
    else:
        result = {"path": str(download(args.repo, args.version, args.revision,
                                       args.manifest_sha256, args.offline, args.cache_dir))}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
