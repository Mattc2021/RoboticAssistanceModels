# Private Hugging Face artifact workflow

The project organization is [Seeing-Eye-Rover](https://huggingface.co/Seeing-Eye-Rover).
Create the private model repositories smolvla and smolvla-experimental and the private dataset repository rover-lerobot in that organization. A separate private rover-demonstrations repository may be used later; raw recordings are deliberately unsupported by this first integration. Private hosting still requires applicable permissions, privacy review and acceptable cloud-storage terms.

This is opt-in CLI infrastructure. No training, deployment, CI or Git LFS behavior changes. The v0.1.0 release remains untouched. The existing Windows lock includes huggingface-hub 0.35.3; do not upgrade it merely for this workflow. Authenticate with hf auth login (or huggingface-cli login on older installations), then hf auth whoami. Keep the scoped write token local to the desktop; Jetson gets read access only to smolvla. Never commit tokens or private manifests to public GitHub. Do not put private Hub credentials in public pull request workflows.

## First checkpoint migration (PowerShell)

From the repository root in the existing environment:

    git lfs pull
    git lfs fsck
    python scripts/hub_artifacts.py plan --repo smolvla-experimental --version cycle1-step20000 --source outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000

Plan is local only. Review every listed file and the SHA-256 manifest, inspect model configuration and weights/provenance, and confirm authorized storage. This tool does not determine privacy or rights. If the source directory contains training_state.pt, logs, or other unrelated files, stage only the six existing checkpoint files (config.json, model.safetensors, policy_preprocessor.json, policy_postprocessor.json and the two processor safetensors files). Do not remove the originals.

After review:

    $digest = "<manifest_sha256 from plan>"
    python scripts/hub_artifacts.py publish --repo smolvla-experimental --version cycle1-step20000 --source outputs/vla/training/full_episode_v1_loss_weighted_run1/checkpoint_step_20000 --manifest-sha256 $digest --confirm-reviewed

Publish uses a private-only destination check, a local temporary copy and the reviewed hash. It requires enough free disk space for that copy. An existing artifact version is refused; use a new version instead of overwriting. A single Hub commit includes the payload and manifest under artifacts/<version>. Keep the returned exact revision and digest in a private run record.

    $revision = "<revision returned by publish>"
    python scripts/hub_artifacts.py download --repo smolvla-experimental --version cycle1-step20000 --revision $revision --manifest-sha256 $digest

The returned path is the verified local checkpoint directory in the Hub cache. Use this directory as the existing local checkpoint input to evaluation or deployment; the transfer tool does not execute or load the model. Repeat with --offline to validate the cached copy without network access. Only promote a reviewed candidate to smolvla after evaluation and supervised validation; promotion is an explicit separate publish using the approved model's original reviewed local files (not the cache manifest). Do not change production selection based solely on an upload.

## Processed LeRobot datasets

Use the exact existing processed LeRobot root and split file from the training command, not a directory of raw household recordings. Plan requires meta/info.json, data parquet, and splits.yaml (pass --splits if stored separately). Only meta/data/videos files with JSON, JSONL, parquet or MP4 extensions are accepted. Review the actual content, including images, video, prompts and metadata, before uploading. Do not mirror COCO/RefCOCO or other external data without rights review.

    python scripts/hub_artifacts.py plan --repo rover-lerobot --version full-episode-v1 --source datasets/custom/vla/lerobot/full_episode_v1_success --splits <actual-split-yaml-path>

Replace the placeholder with the real split manifest path. Use the same arguments with publish, plus --manifest-sha256 and --confirm-reviewed, then download with the returned exact revision. The verified directory contains the original dataset layout plus splits.yaml and artifact-manifest.json. Pass the returned directory to train_rover_vla.py --dataset-root and its splits.yaml to --splits, retaining the original --repo-id and recipe. No automatic upload or training is performed. The layout is versioned subdirectories, not a native LeRobot Hub root or guaranteed dataset viewer integration.

## Limits and follow-up

The initial implementation supports up to 1,000 files per artifact and one atomic commit; larger datasets need a separately tested large-folder ingestion approach. Local planning, copying and verification hash the bytes, not their semantic content. Keep backups, never delete LFS artifacts or rewrite release history until both upload and independent retrieval have been verified and historical release retention is resolved. No database or new paid storage service is needed for this phase. Record the training Git SHA, dataset revision and digest, recipe, metrics and model revision in a private experiment record; automated provenance integration and LFS retirement are later PRs.
