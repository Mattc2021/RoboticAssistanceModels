# Public development and release policy

The sanitized public repository is the primary source-code repository. Keep the original private repository intact as an archive; never merge its Git history into the public repository. Transfer only reviewed patches. Keep raw datasets, optimizer states, local configurations and recordings outside public Git history.

Before pushing: review staged files and identity, run local Gitleaks scans and the security checker, and run regression tests. Before merging: require all five mandatory checks (security, regression, windows-regression, code-quality, dependency-audit). Before releasing models: review rights, privacy, LFS content and provenance, document evaluation and limitations, and verify a fresh clone and supervised hardware dry run. Do not assume a successful CPU test proves physical safety.

If a secret is exposed, revoke or rotate it immediately, investigate access and sanitize affected history; removing a current file alone is not sufficient. Enable GitHub native push protection and private vulnerability reporting. Configure main branch protection in repository settings. No repository-wide open-source license is granted until contributors and relevant institution approve it.

For the first research release, see [the v0.1.0 release gates](releases/v0.1.0.md). Publication requires explicit maintainer sign-off; passing CI alone is insufficient.


## Proposed licensing for v0.1.0

The proposed Apache 2.0 license applies only to original project source code, scripts and documentation for which the contributors and other applicable rights holders have authorized licensing. Third-party material retains its own terms. Model checkpoints, processor artifacts, and datasets are excluded from this proposed grant; their redistribution requires separate authorization. This proposal does not establish permission to distribute any existing model artifacts. See the licensing proposal in `docs/licensing/PROPOSAL.md`. No new grant takes effect through this review document.
