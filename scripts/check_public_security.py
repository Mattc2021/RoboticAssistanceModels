"""Check public commit identities and artifacts without printing private values."""
import argparse
import re
import subprocess
import sys

APPROVED = re.compile(
    r"(?:[0-9]+\+)?[A-Za-z0-9_-]+@users\.noreply\.github\.com"
    r"|noreply@github\.com"
    r"|[A-Za-z0-9_.-]+@contributors\.invalid"
    r"|49699333\+dependabot\[bot\]@users\.noreply\.github\.com",
    re.I,
)


def git(*args):
    return subprocess.check_output(["git", *args])


def blocked(path):
    p = path.lower()
    name = p.rsplit("/", 1)[-1]
    if p.startswith(("datasets/raw/", "datasets/custom/", "outputs/live_grounding/", "outputs/live_tracking/", "outputs/vla/live/")):
        return name not in {"readme.md", "__init__.py", ".gitkeep"}
    if name in {"artifacts.local.json", "training_state.pt", "email-map.txt", "private-replacements.txt", "credentials.json", "secrets.json", "secrets.yaml", "secrets.toml", ".netrc", ".env", ".envrc"}:
        return True
    if (name.startswith(".env.") or name.endswith(".env")) and not name.endswith(".example"):
        return True
    return name.endswith((".pem", ".key", ".p12", ".pfx", ".bag", ".mcap", ".db3")) or "/.ssh/" in "/" + p


def check(base=None):
    identities = git("log", "HEAD", "--format=%ae%n%ce").decode().splitlines()
    bad = sum(not APPROVED.fullmatch(e) for e in set(identities))
    paths = set(git("ls-tree", "-r", "--name-only", "-z", "HEAD").decode(errors="surrogateescape").split("\0"))
    if base is not None:
        # Check every new commit, including files introduced and subsequently removed.
        # Include each merge parent; no rename detection means destinations are additions.
        for commit in git("rev-list", f"{base}..HEAD").decode().splitlines():
            changes = git("diff-tree", "--root", "-m", "-r", "--no-commit-id", "--no-renames", "--diff-filter=AMT", "--name-only", "-z", commit)
            paths.update(changes.decode(errors="surrogateescape").split("\0"))
    prohibited = sum(blocked(p) for p in paths if p)
    if bad or prohibited:
        print(f"Policy violation: {bad} unapproved identity value(s), {prohibited} prohibited tracked path(s). Inspect locally; do not post private values.")
        return 1
    print("Commit identities and tracked artifact paths passed.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="Also inspect paths changed in each commit after this trusted base")
    args = parser.parse_args()
    if args.base:
        # Reject option-like revisions and resolve to a commit before using a range.
        base = git("rev-parse", "--verify", "--end-of-options", args.base + "^{commit}").decode().strip()
    else:
        base = None
    return check(base)


if __name__ == "__main__":
    sys.exit(main())
