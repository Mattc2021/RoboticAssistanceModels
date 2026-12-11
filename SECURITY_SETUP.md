# Security setup notes

These files are a proposed change, not an audited guarantee. The automated Gitleaks scan checks reachable HEAD history and the worktree; it does not hydrate or inspect LFS binaries. The identity check covers author/committer metadata; the artifact check covers the current tracked tree, not every historical filename. CI runs after upload, so run local scans before pushing. Do not push any secret just to test detection.

Configure GitHub Settings > Rules > Rulesets: target main, require pull requests and passing regression and security jobs, block force pushes and deletion. Enable secret scanning, push protection, private vulnerability reporting, Dependabot alerts and security updates wherever available. Require reviews if a collaborator is available; avoid locking a solo maintainer out. Review model redistribution rights and license before publishing further artifacts.

Existing regression workflow is intentionally untouched by this package. The new security workflow pins its checkout action and Gitleaks archive digest. Pin checkout and setup-python in the existing workflow to the same known releases separately. No private identities or secrets are stored in this package.
