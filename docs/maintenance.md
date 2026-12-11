# Repository maintenance and release checks

## Windows installation

Use a fresh Conda environment. Do not install CUDA wheels into Jetson or Linux CI using this recipe.

```powershell
conda env create -f environments/windows-cuda128.yml
conda activate robotic-assistance
python scripts/install_windows.py
python scripts/check_public_security.py
python -m pytest -q
```

The Windows lock is the single authoritative Python dependency snapshot. The Conda YAML provides Python and pip only. The installer preserves exact CUDA wheels, temporarily installs the LeRobot-required headless OpenCV distribution, checks metadata before restoring contrib OpenCV, checks installed pins, and verifies CUDA and CSRT. `pip check` after this deliberate workaround may report missing headless OpenCV; do not blindly reinstall it. The Windows CI job uses CPU wheels of matching versions; it is not CUDA or hardware validation. If the lock fails to resolve, do not relax pins blindly: investigate and re-freeze a verified environment. Do not add environment exports containing private paths or credentials.

## PR checks and dependency updates

Require `security` and `regression` under the active main ruleset. Once `windows-regression` has successfully run, also require it. Require PRs, up-to-date branches and conversation resolution; block deletion and force pushes. Keep reviewer requirements compatible with available maintainers. Avoid auto-merge for major dependency updates. `dependency-audit` and `code-quality` should be triaged against the initial baseline before making them mandatory; any failed check needs review, not a blanket bypass. The audit checks known advisories for the Windows snapshot (base torch package versions); it does not validate Jetson wheels or every platform. It fails if advisory lookup cannot cover a pin or an advisory is not covered by a current, exact, reviewed exception. See [accepted security risks](accepted-security-risks.md). Static analysis does not prove safety. Linux coverage is printed in the regression logs; establish a baseline before setting thresholds.

Dependabot updates to the Windows lock are now exercised by a Windows install and tests. Rebase old PRs after policy changes (`@dependabot rebase` on the PR). Review the diff and both platforms before merging sequentially. Core ML dependency updates remain individual PRs and must be reviewed manually. A Dependabot noreply exception allows its exact known address; this is a privacy rule, not cryptographic authentication.

## Before pushing

Review staged changes, ensure the remote is the sanitized public repository, and check committed paths and history. Use the target branch as the base (fetch it first):

```powershell
git fetch origin main
git diff origin/main...HEAD
python scripts/check_public_security.py --base origin/main
gitleaks git --log-opts=HEAD --redact .
gitleaks dir --redact .
```

Run native GitHub secret scanning/push protection, Dependabot alerts and security updates, private vulnerability reporting and CodeQL default setup if available in repository settings. CI is post-upload and cannot prevent all leaks. Existing LFS binaries need a separate review, and private raw data must not be pushed. Do not merge the private archive's history into this repo. Rotate exposed credentials immediately.

## Release gate

No license is granted by this maintenance change. Obtain written approval from rights holders, collaborators and university before adding a license or publishing a new model release. Inspect all LFS objects and training data rights, verify a fresh clone and run supervised Jetson dry-run/stop checks. Confirm all required CI checks, then create a versioned research release with model limitations and reproducibility notes. Do not describe the rover as independently safe or autonomous.

## Dependabot auto-merge

Keep all five strict CI checks required, no CI bypass, stale approval dismissal enabled, and Actions permission to approve pull requests. The trusted-main workflow runs twice per hour, subject to scheduling delays, or manually via Actions > Dependabot auto-merge > Run workflow on main. Manual runs default to dry run. It checks the exact PR head, signature, single allowlisted patch diff, and all five successful checks before approving and requesting a normal squash merge. GitHub enforces branch protection independently. Only one merge per sweep. No PR code is executed or persistent auto-merge request armed. Major/minor, grouped, core ML and workflow changes remain manual. Confirm a real eligible merge before expanding policy. Workflow-token merges may not trigger subsequent push workflows.

## Code ownership

CODEOWNERS identifies the maintainer for review requests; mandatory code-owner approval remains disabled so eligible Dependabot updates can use automated approval. Human approval and administrator PR-only bypass are unchanged.
