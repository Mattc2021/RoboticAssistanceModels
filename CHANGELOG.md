# Changelog

Notable changes are recorded here. Versions follow semantic versioning for this research software; pre-1.0 interfaces may change.

## [Unreleased]

## [0.1.0] — planned initial research release

### Added
- Natural-language object grounding with GroundingDINO, spatial reranking and persistent CSRT tracking.
- SmolVLA demonstration collection, dataset processing, training and offline action evaluation.
- Training Cycle 1 checkpoint at 20,000 steps, with recorded held-out evaluation metrics.
- Jetson Orin Nano deployment instructions and supervised control safeguards.
- Reproducible Windows CUDA dependency lock and installation tooling.
- Linux and Windows regression workflows, repository security checks, static analysis and dependency auditing.
- Expiring, version-specific security exceptions and conservative scheduled Dependabot approval policy.

### Known limitations
- Experimental prototype; not a certified assistive device or independent navigation system.
- Offline action prediction does not establish closed-loop safety or task success.
- Stopping accuracy and generalization need improvement.
- The frozen Windows dependency snapshot contains temporarily accepted security findings; see the exception register for current expiry dates.
- Private training recordings are excluded from the public source repository. Redistribution of existing model artifacts requires review.

The release date and tag are established only when the release is published.
