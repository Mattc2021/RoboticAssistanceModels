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

Use the exact existing processed LeRobot root and split file from the training command, not a directory of raw household recordings. Plan requires meta/info.json, data parquet, splits.yaml (pass --splits if stored separately), rover_dataset_metadata.yaml and rover_provenance.json. The two rover sidecars preserve the schema and episode index mapping. Review these too. Other files are limited to meta/data/videos JSON, JSONL, parquet or MP4. Review the actual content, including images, video, prompts and metadata, before uploading. Do not mirror COCO/RefCOCO or other external data without rights review.

    python scripts/hub_artifacts.py plan --repo rover-lerobot --version full-episode-v1 --source datasets/custom/vla/lerobot/full_episode_v1_success --splits datasets/custom/vla/splits/full_episode_v1_stratified.yaml

The recorded Cycle 1 training_config.yaml confirms the stratified split, not full_episode_v1_success.yaml. Use absolute paths if the dataset lives outside this checkout. Use the same arguments with publish, plus --manifest-sha256 and --confirm-reviewed, then download with the returned exact revision. The verified directory contains the original dataset layout plus splits.yaml and artifact-manifest.json. Pass the returned directory to train_rover_vla.py --dataset-root and its splits.yaml to --splits, retaining the original --repo-id and recipe. No automatic upload or training is performed. The layout is versioned subdirectories, not a native LeRobot Hub root or guaranteed dataset viewer integration.

## Limits and follow-up

The initial implementation supports up to 1,000 files per artifact and one atomic commit; larger datasets need a separately tested large-folder ingestion approach. Local planning, copying and verification hash the bytes, not their semantic content. Keep backups, never delete LFS artifacts or rewrite release history until both upload and independent retrieval have been verified and historical release retention is resolved. No database or new paid storage service is needed for this phase. Record the training Git SHA, dataset revision and digest, recipe, metrics and model revision in a private experiment record; automated provenance integration and LFS retirement are later PRs.


## Local artifact registry

Keep a private, gitignored configs/artifacts.local.json registry. The registry stores exact publish receipts, not tokens or binaries. It is a single-workstation, single-writer registry; back it up privately. Use distinct aliases for revisions instead of overwriting. Registration records a reference; resolve actually downloads and verifies bytes. The model and dataset are not loaded or executed by resolve.

Save publish output as JSON in a private directory outside Git. PowerShell 5.1 may write UTF-8 BOM; the receipt reader accepts it.

    python scripts/hub_artifacts.py register --alias cycle1-model --receipt "$HOME\rover-artifacts\cycle1-model.json"
    python scripts/hub_artifacts.py register --alias cycle1-data --receipt "$HOME\rover-artifacts\cycle1-data.json" --dataset-id rover/full_episode_v1_success
    python scripts/hub_artifacts.py list
    python scripts/hub_artifacts.py resolve --alias cycle1-model --kind model
    python scripts/hub_artifacts.py resolve --alias cycle1-data --kind dataset

Use --offline to require a verified cached artifact. Example evaluation (PowerShell):

    $m = python scripts/hub_artifacts.py resolve --alias cycle1-model --kind model | ConvertFrom-Json
    $d = python scripts/hub_artifacts.py resolve --alias cycle1-data --kind dataset | ConvertFrom-Json
    python scripts/evaluate_rover_vla.py --checkpoint $m.checkpoint --dataset-root $d.dataset_root --splits $d.splits --repo-id $d.repo_id_for_training --eval-split test --noise-mode fixed --noise-seed 42 --num-steps 10

Stop if any command fails. The original dataset ID is distinct from its Hub storage ID. The existing training CLI uses the same resolved dataset-root, splits and repo-id; preserve the original training recipe and flags when reproducing Cycle 1. Direct alias flags on train/evaluate, automatic lineage logging, team-shared registry and model promotion are separate follow-ups. Keep original data and the historical release intact.
