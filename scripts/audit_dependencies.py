"""Run an unfiltered pip-audit and enforce time-limited, exact risk exceptions."""
from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import re
import subprocess
import sys

from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
ID = re.compile(r"(?:PYSEC-\d{4}-\d+|GHSA-[a-z0-9]{4}-[a-z0-9]{4}-[a-z0-9]{4}|CVE-\d{4}-\d+)")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
FIELDS = {"id", "package", "version", "status", "reason", "mitigation", "owner", "reviewed_on", "expires", "reference", "decision"}


def canonical(name):
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError("Invalid package name")
    return re.sub(r"[-_.]+", "-", name.lower())


def parse_lock(text):
    pins = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9.+!_-]+", line):
            raise ValueError("Expected exact package pins only")
        name, version = line.split("==")
        name = canonical(name)
        if name in pins:
            raise ValueError(f"Duplicate lock pin: {name}")
        pins[name] = str(Version(version))
    if not pins:
        raise ValueError("Empty lock")
    return pins


def audit_versions(pins):
    # Query public advisories for the upstream base version of the CUDA wheels.
    return {name: (str(Version(v).public) if name in {"torch", "torchvision"} and v.endswith("+cu128") else v)
            for name, v in pins.items()}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)


def load_exceptions(data, today):
    if not isinstance(data, dict) or set(data) != {"schema_version", "exceptions"} or data["schema_version"] != 1 or not isinstance(data["exceptions"], list):
        raise ValueError("Invalid exception policy schema")
    entries = {}
    for row in data["exceptions"]:
        if not isinstance(row, dict) or set(row) != FIELDS:
            raise ValueError("Invalid exception fields")
        if not isinstance(row["id"], str) or not ID.fullmatch(row["id"]):
            raise ValueError("Invalid advisory ID")
        name = canonical(row["package"])
        version = str(Version(row["version"]))
        key = (name, version, row["id"])
        if key in entries:
            raise ValueError("Duplicate exception")
        if row["status"] not in ("pending", "accepted"):
            raise ValueError("Invalid exception status")
        for field in ("reason", "mitigation", "owner", "reference"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"Missing exception {field}")
        if row["reference"] != "https://osv.dev/vulnerability/" + row["id"]:
            raise ValueError("Exception reference must link to its exact advisory")
        expires = date.fromisoformat(row["expires"])
        if row["status"] == "accepted":
            reviewed = date.fromisoformat(row["reviewed_on"])
            if reviewed > today or not 0 < (expires - reviewed).days <= 90:
                raise ValueError("Acceptance must have a valid review date and duration of at most 90 days")
            if not isinstance(row["decision"], str) or not row["decision"].strip():
                raise ValueError("Accepted exception requires an explicit risk decision")
        elif row["reviewed_on"] is not None or row["decision"] is not None:
            raise ValueError("Pending exceptions must not claim a completed review")
        entries[key] = {**row, "expires_date": expires}
    return entries


def evaluate(report, pins, exceptions, today, audit_exit):
    """Fail closed on missing/skipped pins, scanner errors, and unaccepted findings."""
    expected = audit_versions(pins)
    if not isinstance(report, dict) or not isinstance(report.get("dependencies"), list):
        raise ValueError("Missing pip-audit dependency report")
    observed = set()
    findings = []
    matched = set()
    for dep in report["dependencies"]:
        if not isinstance(dep, dict) or "skip_reason" in dep:
            raise ValueError("Scanner skipped a dependency or returned malformed data")
        name = canonical(dep["name"])
        if name not in expected or name in observed or str(Version(dep["version"])) != expected[name]:
            raise ValueError(f"Unexpected audit result for {name}")
        observed.add(name)
        if not isinstance(dep.get("vulns"), list):
            raise ValueError("Missing vulnerability list")
        seen_ids = set()
        for vuln in dep["vulns"]:
            advisory = vuln["id"]
            if not isinstance(advisory, str) or not ID.fullmatch(advisory) or advisory in seen_ids:
                raise ValueError("Invalid or duplicate vulnerability ID")
            seen_ids.add(advisory)
            key = (name, pins[name], advisory)
            exception = exceptions.get(key)
            if exception is None:
                status = "unaccepted"
            else:
                matched.add(key)
                if exception["expires_date"] <= today:
                    status = "expired"
                else:
                    status = exception["status"]
            findings.append({"package": name, "version": pins[name], "id": advisory, "status": status,
                             "expires": exception["expires"] if exception else None})
    if observed != set(expected):
        raise ValueError("Audit did not cover every locked package")
    if audit_exit != (1 if findings else 0):
        raise ValueError("Scanner exit status inconsistent with full report")
    stale = sorted(set(exceptions) - matched)
    expired = sorted(key for key, row in exceptions.items() if row["status"] == "accepted" and row["expires_date"] <= today)
    blockers = sum(f["status"] != "accepted" for f in findings)
    return {"date": today.isoformat(), "audited_packages": len(observed), "findings": findings,
            "accepted": len(findings) - blockers, "blocking": blockers,
            "unused_exceptions": stale, "expired_accepted_exceptions": expired,
            "passed": blockers == 0 and not expired}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=ROOT / "requirements/windows-cuda128.lock.txt")
    parser.add_argument("--exceptions", type=Path, default=ROOT / "security/vulnerability-exceptions.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw = args.output_dir / "full-audit.json"
    summary = args.output_dir / "policy-result.json"
    # Never reuse a previous run's report.
    raw.unlink(missing_ok=True)
    summary.unlink(missing_ok=True)
    try:
        today = date.today()  # GitHub hosted Linux runner uses UTC.
        pins = parse_lock(args.lock.read_text(encoding="utf-8-sig"))
        exceptions = load_exceptions(read_json(args.exceptions), today)
        normalized = args.output_dir / "audit-requirements.txt"
        normalized.write_text("".join(f"{n}=={v}\n" for n, v in audit_versions(pins).items()), encoding="ascii")
        result = subprocess.run([sys.executable, "-m", "pip_audit", "--no-deps", "--disable-pip", "--strict",
                                 "--format=json", "--output", str(raw), "-r", str(normalized)],
                                check=False, timeout=600)
        policy = evaluate(read_json(raw), pins, exceptions, today, result.returncode)
        summary.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
        for finding in policy["findings"]:
            print(f"{finding['status'].upper():10} {finding['package']} {finding['version']} {finding['id']}")
        for key in policy["unused_exceptions"]:
            print("Unused exception; review/remove:", *key)
        for key in policy["expired_accepted_exceptions"]:
            print("Expired accepted exception:", *key)
        print(f"Audit: {policy['accepted']} accepted, {policy['blocking']} blocking findings; {policy['audited_packages']} packages checked.")
        return 0 if policy["passed"] else 1
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        summary.write_text(json.dumps({"passed": False, "error": type(exc).__name__}) + "\n", encoding="utf-8")
        print(f"Audit incomplete or invalid: {type(exc).__name__}. Review scanner logs and policy.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
