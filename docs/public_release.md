# Public release gate

The release/public-hardening branch is a staging branch, not permission to publish. Keep the original repository and its history private and intact. Do not force-push, delete, or rename it as part of the cleanup.

1. Verify fast tests, shell syntax, clean-clone wrapper help, and supervised Jetson dry-run behavior. Exercise a legacy checkpoint resume only with a trusted local file; exercise a newly saved restricted checkpoint as well.
2. Set GitHub email privacy and configure the correct contributor-specific noreply address for future commits. Obtain collaborator approval for identity mapping and open-source licensing.
3. Make a fresh disposable clone including the approved branches. Fetch and verify LFS objects if retained. Use git-filter-repo with a mailmap and explicit email replacements in file contents and commit messages. Remove or redact absolute workstation paths and any unapproved historical data. Never commit the mapping/replacements file.
4. Verify raw author and committer addresses, annotated tagger addresses, commit messages, file contents, and reachable refs. Run Gitleaks against all retained Git history and a hydrated worktree. Inspect binary LFS objects separately.
5. Verify model and dataset redistribution rights. Add the agreed license, notices, contributor attribution, and model card before release. Keep raw physical recordings and optimizer states private unless specifically approved.
6. Create a new independent private repository and push only the approved rewritten refs (not mirror refs or old pull-request refs). Verify the new repository from a fresh clone, including tests and LFS integrity. Only then consider changing its visibility.

No current branch or repository needs to be deleted. Commit hashes will change during a history rewrite. Existing collaborators must not merge old history into the sanitized repository. The original private archive remains available for reproduction and rollback.
