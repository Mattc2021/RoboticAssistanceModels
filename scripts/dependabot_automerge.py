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


def pages(path):
    return json.loads(gh("api", "--paginate", "--slurp", path))


def checks_passed(checks, head):
    for name in CHECKS:
        matches = [c for c in checks if c.get("name") == name
                   and (c.get("app") or {}).get("id") == 15368
                   and c.get("head_sha") == head]
        if not matches or any(c.get("status") != "completed" or
                              c.get("conclusion") != "success" for c in matches):
            return False
    return True


def candidate(pr, repo):
    head = pr.get("head", {})
    return (pr.get("state") == "open" and not pr.get("draft", True)
            and (pr.get("user") or {}).get("login") == BOT
            and (pr.get("base") or {}).get("ref") == "main"
            and (head.get("repo") or {}).get("full_name") == repo
            and re.fullmatch(r"[0-9a-f]{40}", head.get("sha", "")) is not None
            and pr.get("changed_files") == 1)


def main_head(repo):
    return api(f"repos/{repo}/branches/main")["commit"]["sha"]


def inspect_pr(repo, number, trusted_sha, dry_run):
    endpoint = f"repos/{repo}/pulls/{number}"
    pr = api(endpoint)
    if not candidate(pr, repo):
        print(f"PR #{number}: manual review (PR context or changed files).")
        return False
    head = pr["head"]["sha"]
    commit = api(f"repos/{repo}/commits/{head}")
    if ((commit.get("author") or {}).get("login") != BOT or
            not commit["commit"]["verification"]["verified"]):
        print(f"PR #{number}: manual review (head is not verified Dependabot).")
        return False
    if not eligible(api(endpoint + "/files?per_page=100")):
        print(f"PR #{number}: manual review (not an allowlisted single-pin patch).")
        return False
    if pr.get("mergeable") is not True or pr.get("mergeable_state") in {"behind", "dirty", "unknown", "draft"}:
        print(f"PR #{number}: waiting for an up-to-date, mergeable branch.")
        return False
    runs = [c for page in pages(f"repos/{repo}/commits/{head}/check-runs?per_page=100")
            for c in page["check_runs"]]
    if not checks_passed(runs, head):
        print(f"PR #{number}: waiting for all five successful Actions checks.")
        return False
    if not safe_rules(api(f"repos/{repo}/rules/branches/main")):
        raise RuntimeError("Required branch protection is not configured.")
    if dry_run:
        print(f"PR #{number}: eligible; dry run, no approval or merge.")
        return False
    fresh = api(endpoint)
    if not candidate(fresh, repo) or fresh["head"]["sha"] != head or main_head(repo) != trusted_sha:
        print(f"PR #{number}: head or main changed; retry next sweep.")
        return False
    reviews = [r for page in pages(endpoint + "/reviews?per_page=100") for r in page]
    bot_reviews = [r for r in reviews if (r.get("user") or {}).get("login") == "github-actions[bot]"]
    last = bot_reviews[-1] if bot_reviews else {}
    if last.get("state") != "APPROVED" or last.get("commit_id") != head:
        gh("api", "--method", "POST", endpoint + "/reviews",
           "-f", "event=APPROVE", "-f", f"commit_id={head}",
           "-f", "body=Approved under the supporting dependency patch policy.")
    if api(endpoint)["head"]["sha"] != head or main_head(repo) != trusted_sha:
        print(f"PR #{number}: head or main changed after approval; no merge.")
        return False
    result = json.loads(gh("api", "--method", "PUT", endpoint + "/merge",
                           "-f", f"sha={head}", "-f", "merge_method=squash"))
    if result.get("merged") is not True:
        raise RuntimeError(f"PR #{number}: GitHub did not confirm merge.")
    print(f"PR #{number}: merged after required checks.")
    return True


def main():
    repo = os.environ["GH_REPO"]
    trusted_sha = os.environ["GITHUB_SHA"]
    dry_run = os.environ.get("DRY_RUN", "true").lower() != "false"
    if repo != REPO or os.environ.get("GITHUB_REF") != "refs/heads/main" or not re.fullmatch(r"[0-9a-f]{40}", trusted_sha):
        raise ValueError("Unexpected repository or workflow context")
    if main_head(repo) != trusted_sha:
        print("Main advanced; retry next sweep.")
        return
    if not safe_rules(api(f"repos/{repo}/rules/branches/main")):
        raise RuntimeError("Required branch protection is not configured.")
    candidates = [pr for page in pages(f"repos/{repo}/pulls?state=open&base=main&per_page=100")
                  for pr in page if (pr.get("user") or {}).get("login") == BOT]
    print(f"Inspecting {len(candidates)} Dependabot PR(s); dry_run={dry_run}.")
    for pr in candidates:
        number = pr["number"]
        if type(number) is not int or number < 1:
            raise ValueError("Invalid pull request number")
        if inspect_pr(repo, number, trusted_sha, dry_run):
            break


if __name__ == "__main__":
    main()
