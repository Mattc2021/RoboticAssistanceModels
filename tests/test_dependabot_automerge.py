"""Regression tests for the privileged workflow's eligibility gate."""
import pytest

from scripts.dependabot_automerge import CHECKS, LOCK, REPO, candidate, checks_passed, eligible, safe_rules


def diff(old="filelock==4.3.0", new="filelock==4.3.1", **kwargs):
    return dict(filename=LOCK, status="modified", additions=1, deletions=1,
                patch=f"@@ -1 +1 @@\n-{old}\n+{new}") | kwargs


@pytest.mark.parametrize("old,new", [
    ("filelock==4.3.0", "filelock==4.3.1"),
    ("jupyter_core==5.9.1", "jupyter_core==5.9.2"),
    ("Pygments==2.20.0", "Pygments==2.20.1"),
])
def test_accept_patch(old, new):
    assert eligible([diff(old, new)])


@pytest.mark.parametrize("old,new", [
    ("filelock==4.3.0", "filelock==4.4.0"),
    ("filelock==4.3.0", "filelock==5.0.0"),
    ("filelock==4.3.2", "filelock==4.3.1"),
    ("filelock==4.3.0", "filelock==4.3.0"),
    ("torch==2.10.0", "torch==2.10.1"),
    ("filelock==4.3.0", "tornado==4.3.1"),
    ("filelock==4.3.0", "filelock==4.3.1rc1"),
    ("filelock==4.3.0", "filelock==4.3.1 --hash=anything"),
])
def test_reject_other_pins(old, new):
    assert not eligible([diff(old, new)])


@pytest.mark.parametrize("files", [
    [],
    [diff(), diff()],
    [diff(filename=".github/workflows/security.yml")],
    [diff(status="renamed")],
    [diff(additions=2)],
    [diff(patch=None)],
    [diff(patch="@@ -1 +1 @@\n-filelock==4.3.0\n+filelock==4.3.1\n+torch==2.13.0")],
])
def test_reject_extra_or_missing_changes(files):
    assert not eligible(files)


def rules():
    return [
        {"type": "required_status_checks", "parameters": {
            "strict_required_status_checks_policy": True,
            "required_status_checks": [{"context": c, "integration_id": 15368} for c in sorted(CHECKS)]
        }},
        {"type": "pull_request", "parameters": {
            "dismiss_stale_reviews_on_push": True, "required_approving_review_count": 1
        }}
    ]


def test_required_checks_and_stale_reviews():
    assert safe_rules(rules())
    r = rules()
    r[0]["parameters"]["required_status_checks"].pop()
    assert not safe_rules(r)
    r = rules()
    r[0]["parameters"]["strict_required_status_checks_policy"] = False
    assert not safe_rules(r)
    r = rules()
    r[1]["parameters"]["dismiss_stale_reviews_on_push"] = False
    assert not safe_rules(r)


HEAD = "a" * 40


def check_runs():
    return [{"name": n, "app": {"id": 15368}, "head_sha": HEAD,
             "status": "completed", "conclusion": "success"} for n in sorted(CHECKS)]


def test_all_five_checks():
    assert checks_passed(check_runs(), HEAD)
    assert not checks_passed(check_runs()[:-1], HEAD)


@pytest.mark.parametrize("changes", [
    {"status": "in_progress", "conclusion": None},
    {"conclusion": "failure"}, {"conclusion": "skipped"},
    {"head_sha": "b" * 40}, {"app": {"id": 1}},
])
def test_wrong_check_blocks(changes):
    runs = check_runs()
    runs[0].update(changes)
    assert not checks_passed(runs, HEAD)


def pr():
    return {"state": "open", "draft": False, "user": {"login": "dependabot[bot]"},
            "base": {"ref": "main"}, "head": {"sha": HEAD, "repo": {"full_name": REPO}},
            "changed_files": 1}


def test_candidate():
    assert candidate(pr(), REPO)


@pytest.mark.parametrize("changes", [
    {"draft": True}, {"state": "closed"}, {"user": {"login": "someone-else"}},
    {"base": {"ref": "dev"}}, {"changed_files": 2},
    {"head": {"sha": HEAD, "repo": {"full_name": "other/repo"}}},
])
def test_invalid_candidate(changes):
    assert not candidate(pr() | changes, REPO)


def test_dry_run_never_writes(monkeypatch):
    from scripts import dependabot_automerge as mod
    row = pr() | {"mergeable": True, "mergeable_state": "blocked"}
    responses = {
        f"repos/{REPO}/pulls/1": row,
        f"repos/{REPO}/commits/{HEAD}": {"author": {"login": "dependabot[bot]"},
                                        "commit": {"verification": {"verified": True}}},
        f"repos/{REPO}/pulls/1/files?per_page=100": [diff()],
        f"repos/{REPO}/rules/branches/main": rules(),
    }
    monkeypatch.setattr(mod, "api", responses.__getitem__)
    monkeypatch.setattr(mod, "pages", lambda _: [{"check_runs": check_runs()}])
    def unexpected_write(*args):
        pytest.fail("Unexpected write")
    monkeypatch.setattr(mod, "gh", unexpected_write)
    assert mod.inspect_pr(REPO, 1, "b" * 40, True) is False
