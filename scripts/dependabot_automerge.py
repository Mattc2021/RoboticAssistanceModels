"""Trusted-base Dependabot patch gate. Never execute pull request code."""
import json
import os
import re
import subprocess

REPO = "Mattc2021/RoboticAssistanceModels"
LOCK = "requirements/windows-cuda128.lock.txt"
BOT = "dependabot[bot]"
ALLOWED = {"asttokens", "platformdirs", "pygments", "jupyter-core", "tornado", "filelock"}
CHECKS = {"security", "regression", "windows-regression", "code-quality", "dependency-audit"}
PIN = re.compile(r"([A-Za-z0-9_.-]+)==(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)")


def eligible(files):
    """Accept precisely one in-place, increasing three-part patch pin."""
    if len(files) != 1:
        return False
    f = files[0]
    if (f.get("filename"), f.get("status"), f.get("additions"), f.get("deletions")) != (LOCK, "modified", 1, 1):
        return False
    patch = f.get("patch")
    if not isinstance(patch, str):
        return False
    removed = [line[1:] for line in patch.splitlines() if line.startswith("-")]
    added = [line[1:] for line in patch.splitlines() if line.startswith("+")]
    if len(removed) != 1 or len(added) != 1:
        return False
    old, new = PIN.fullmatch(removed[0]), PIN.fullmatch(added[0])
    if not old or not new:
        return False
    name = re.sub(r"[-_.]+", "-", old[1].lower())
    return (old[1] == new[1] and name in ALLOWED and
            old.group(2, 3) == new.group(2, 3) and int(new[4]) > int(old[4]))


def safe_rules(rules):
    """Do not arm auto-merge unless the existing protection is effective."""
    required = set()
    stale = False
    for rule in rules:
        p = rule.get("parameters", {})
        if rule.get("type") == "required_status_checks" and p.get("strict_required_status_checks_policy"):
            required.update(c["context"] for c in p.get("required_status_checks", [])
                            if c.get("integration_id") == 15368)
        if rule.get("type") == "pull_request" and p.get("dismiss_stale_reviews_on_push") and p.get("required_approving_review_count", 0) >= 1:
            stale = True
    return CHECKS <= required and stale


def gh(*args):
    return subprocess.check_output(["gh", *args], text=True, timeout=60)


def api(path):
    return json.loads(gh("api", path))


def main():
    repo, number, head = (os.environ[k] for k in ("GH_REPO", "PR_NUMBER", "HEAD_SHA"))
    if repo != REPO or not re.fullmatch(r"[1-9]\d*", number) or not re.fullmatch(r"[0-9a-f]{40}", head):
        raise ValueError("Unexpected repository or PR context")
    endpoint = f"repos/{repo}/pulls/{number}"
    pr = api(endpoint)
    if (pr["state"] != "open" or pr["draft"] or pr["user"]["login"] != BOT or
            pr["base"]["ref"] != "main" or pr["head"]["repo"]["full_name"] != repo or
            pr["head"]["sha"] != head or pr["changed_files"] != 1):
        print("Manual review: PR context or changed files do not qualify.")
        return
    commit = api(f"repos/{repo}/commits/{head}")
    if ((commit.get("author") or {}).get("login") != BOT or
            not commit["commit"]["verification"]["verified"]):
        print("Manual review: head is not a verified Dependabot commit.")
        return
    if not eligible(api(endpoint + "/files?per_page=100")):
        print("Manual review: not an allowlisted single-pin patch.")
        return
    if not safe_rules(api(f"repos/{repo}/rules/branches/main")):
        raise RuntimeError("Require all five strict checks and dismiss stale approvals before auto-merge.")
    if api(endpoint)["head"]["sha"] != head:
        raise RuntimeError("PR head changed; retry with fresh event.")
    gh("api", "--method", "POST", endpoint + "/reviews",
       "-f", "event=APPROVE", "-f", f"commit_id={head}",
       "-f", "body=Approved by the single-pin supporting dependency patch policy.")
    gh("pr", "merge", number, "--repo", repo, "--auto", "--squash", "--match-head-commit", head)
    print("Auto-merge requested; GitHub must enforce all merge requirements.")


if __name__ == "__main__":
    main()
