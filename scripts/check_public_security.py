"""Check public history metadata and tracked artifact names without printing private values."""
import re
import subprocess
import sys


def git(*args):
    return subprocess.check_output(["git", *args])


APPROVED = re.compile(r"(?:[0-9]+\+)?[A-Za-z0-9_-]+@users\.noreply\.github\.com|noreply@github\.com|[A-Za-z0-9_.-]+@contributors\.invalid", re.I)


def blocked(path):
    p = path.lower()
    name = p.rsplit("/", 1)[-1]
    if p.startswith(("datasets/raw/", "datasets/custom/", "outputs/live_grounding/", "outputs/live_tracking/", "outputs/vla/live/")):
        return name not in {"readme.md", "__init__.py", ".gitkeep"}
    if name in {"training_state.pt", "email-map.txt", "private-replacements.txt", "credentials.json", "secrets.json", "secrets.yaml", "secrets.toml", ".netrc", ".env", ".envrc"}:
        return True
    if (name.startswith(".env.") or name.endswith(".env")) and not name.endswith(".example"):
        return True
    return name.endswith((".pem", ".key", ".p12", ".pfx", ".bag", ".mcap", ".db3")) or "/.ssh/" in "/" + p


def main():
    identities = git("log", "HEAD", "--format=%ae%n%ce").decode().splitlines()
    bad = sum(not APPROVED.fullmatch(e) for e in set(identities))
    # Use NUL delimiters so unusual filenames cannot bypass checks.
    paths = git("ls-tree", "-r", "--name-only", "-z", "HEAD").decode(errors="surrogateescape").split("\0")
    prohibited = sum(blocked(p) for p in paths if p)
    if bad or prohibited:
        print(f"Policy violation: {bad} unapproved identity value(s), {prohibited} prohibited tracked path(s). Inspect locally; do not post private values.")
        return 1
    print("Commit identities and current tracked artifact paths passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
