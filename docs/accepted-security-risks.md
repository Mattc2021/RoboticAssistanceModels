# Dependency risk acceptance policy

`security/vulnerability-exceptions.json` is the authoritative exception register. The initial 13 entries are **pending**, not reviewed or safe. Their proposed restrictions and mitigations are provisional and do not establish exploitability or non-exploitability. Only the repository maintainer may accept risk after reading the individual advisory and assessing actual use, exposure and alternatives. Do not accept a finding merely because the dependency resolver rejects a newer version.

For each finding, open its advisory reference, determine whether the vulnerable behavior is used, check fixed versions and compatibility, and record a specific risk decision and any necessary mitigation. Edit only that entry: set `status` to `accepted`, `reviewed_on` to the actual date (YYYY-MM-DD), `decision` to the concrete rationale and residual risk, `mitigation` to the controls actually in use, and `expires` to no more than 90 days after review. Keep `owner` accurate. The expiry date is exclusive (the entry blocks on that date). Pending entries with findings block CI. Remove obsolete entries when dependencies/advisories change. Reassessment is required for extensions. No wildcard package or advisory exceptions are supported. Exact ID changes require review rather than silently matching aliases. An acceptance is not a fix.

Use the same rules for all changes, including automation. Require maintainer review of changes to the exception register, audit script and workflow; use CODEOWNERS and branch rules where available. Do not rely on a text owner field as proof of approval. Until the owner reviews the pending findings, leave `dependency-audit` non-required rather than suppressing failures. After reviewed exceptions are in place and the policy passes, make the job required alongside the other CI checks. The raw audit remains unfiltered, including accepted findings; the policy job is green only when the scanner completed and every finding is covered by a valid acceptance. Missing/skipped packages, unexpected scanner exit codes, malformed reports, expired acceptances and new findings fail closed. Unused exceptions are logged for cleanup. An expired accepted entry blocks even if its finding disappears; remove obsolete exceptions.

## Local execution

In a development environment with the project's audit tooling installed:

```powershell
python -m pip install pip-audit==2.9.0
python scripts/audit_dependencies.py --output-dir "$env:TEMP/rover-dependency-audit"
```

The output directory contains `full-audit.json` (unfiltered), `policy-result.json`, and the normalized audit inputs. Do not commit generated reports. CI uploads the same files for 30 days even on policy failure, unless the run was cancelled. The audit queries the base upstream version of CUDA PyTorch wheels but matches exceptions to the actual CUDA lock pin. Coverage is limited to the frozen Windows dependency list and the scanner's advisory service, not the Linux/Jetson environments, CUDA native libraries, or actual model behavior. Continue to run separate runtime and platform validation. Avoid untrusted datasets, weights and remote code; keep rover services local and supervised. Those measures reduce exposure but do not establish that any particular advisory is inapplicable.
