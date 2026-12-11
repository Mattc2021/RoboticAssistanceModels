# Security setup notes

The repository security workflow scans reachable HEAD history and the worktree with Gitleaks, validates author/committer addresses, checks the current tracked tree and inspects paths introduced or modified in commits after an available PR or push base. It does not hydrate or inspect LFS binaries, prove the identity of a signer, or cover all possible sensitive content. CI runs after upload: use local scans and native push protection. Never push a secret to test detection.

See [repository maintenance](docs/maintenance.md) for setup, dependency review, and release gates. Configure the active main ruleset to require pull requests, block force pushes/deletions, require `security` and `regression` checks, and require `windows-regression` after its first successful run. Enable native secret scanning, push protection, private vulnerability reporting, Dependabot security alerts/updates and CodeQL if available. Do not require a solo maintainer to approve their own PR. Triage baseline dependency and static-analysis findings before enforcing additional check requirements.

Do not merge the private archive's history. Review all model and dataset redistribution rights, licenses and LFS objects before publishing further artifacts. The code is an experimental supervised research platform, not a certified assistive device.
