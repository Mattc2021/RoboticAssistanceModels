"""Regression tests for the privileged workflow's eligibility gate."""
import pytest

from scripts.dependabot_automerge import CHECKS, LOCK, eligible, safe_rules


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
