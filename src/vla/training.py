"""Train the first rover-relevant SmolVLA policy: initialized from
lerobot/smolvla_base, trained on OUR OWN written LeRobot dataset (built by
src/vla/lerobot_writer.py from generated/converted RoverEpisode
directories) -- never on lerobot/svla_so100_pickplace, which stays
pipeline-validation-only (see docs/vla.md). Reuses the same
make_policy/make_pre_post_processors/resolve_delta_timestamps calls as
src/vla/policy.py and Day 6.0's smoke test; nothing about SmolVLA's own
training mechanics is reimplemented here.

Loss trending down during training is recorded for observability only --
this module never claims convergence or a useful policy from training loss
alone (see src/vla/evaluation.py for the actual offline evaluation against
held-out episodes).
"""
from __future__ import annotations

import json
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import yaml
from tqdm import tqdm

from vla.environment import capture_environment, write_environment_json
from vla.lerobot_writer import read_dataset_metadata, read_provenance
from vla.schemas import ACTION_FIELDS_BY_SCHEMA, SUPPORTED_SCHEMA_VERSIONS

# training_log.csv's header, in column order. Exposed as a constant so tests can check it
# without needing a real GPU/SmolVLA training run.
TRAINING_LOG_FIELDS = ("step", "loss", "batch_latency_ms", "train_latency_ms", "total_latency_ms")


@dataclass
class TrainingConfig:
    dataset_root: Path
    splits_path: Path
    output_dir: Path
    pretrained: str = "lerobot/smolvla_base"
    train_split: str = "train"
    seed: int = 42
    steps: int = 800
    batch_size: int = 8
    learning_rate: float = 1e-5


@dataclass
class TrainingSummary:
    steps: int = 0
    train_episode_count: int = 0
    train_frame_count: int = 0
    initial_loss: Optional[float] = None
    final_loss: Optional[float] = None
    median_loss_last_10pct: Optional[float] = None
    # Backward-compatible meaning: median TRAINING compute latency only (forward + zero_grad +
    # backward + optimizer.step), not the full iteration -- see median_total_step_latency_ms
    # for that, and median_batch_latency_ms for data-loading/preprocessing time alone.
    median_step_latency_ms: Optional[float] = None
    median_batch_latency_ms: Optional[float] = None
    median_total_step_latency_ms: Optional[float] = None
    peak_gpu_memory_mb: Optional[float] = None
    duration_s: Optional[float] = None
    checkpoint_dir: Optional[str] = None
    dataset_repo_id: Optional[str] = None
    dataset_metadata: Optional[dict] = None
    seed: Optional[int] = None
    errors: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def episode_ids_for_split(splits_path: Path, split_name: str) -> list[str]:
    manifest = yaml.safe_load(Path(splits_path).read_text(encoding="utf-8"))
    if split_name not in manifest:
        raise ValueError(f"split {split_name!r} not found in {splits_path} (available: {list(manifest)})")
    return manifest[split_name]


def episode_indices_for_split(dataset_root: Path, splits_path: Path, split_name: str) -> list[int]:
    """Maps a split manifest's episode_ids to the LeRobot dataset's own
    integer episode_index values, via the provenance sidecar
    lerobot_writer.py writes -- the split manifest is written against
    RoverEpisode episode_ids, but LeRobotDataset(episodes=[...]) needs
    integer indices."""
    episode_ids = set(episode_ids_for_split(splits_path, split_name))
    provenance = read_provenance(dataset_root)
    indices = [int(idx) for idx, info in provenance.items() if info["episode_id"] in episode_ids]
    found_ids = {provenance[str(i)]["episode_id"] for i in indices}
    missing = episode_ids - found_ids
    if missing:
        raise ValueError(f"split {split_name!r} references episode_id(s) not present in the dataset: {sorted(missing)}")
    return sorted(indices)


def validate_training_dataset_metadata(dataset_metadata: dict) -> tuple[str, tuple[str, ...]]:
    """Validate the persisted action contract before loading a policy.

    Returns (schema_version, action_fields). Both schema 1.0 and 2.0 are
    first-class; anything else fails rather than being inferred from vector
    width.
    """
    schema_version = str(dataset_metadata.get("schema_version"))
    if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"unsupported dataset schema_version={schema_version!r}; supported={SUPPORTED_SCHEMA_VERSIONS}"
        )
    expected = tuple(ACTION_FIELDS_BY_SCHEMA[schema_version])
    actual = tuple(dataset_metadata.get("action_fields") or ())
    if actual != expected:
        raise ValueError(
            f"dataset action_fields={list(actual)} do not match schema {schema_version} "
            f"expected action_fields={list(expected)}"
        )
    return schema_version, actual


def _set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(config: TrainingConfig, repo_id: str = "rover/approach_v1") -> TrainingSummary:
    import torch
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    from vla.config import load_vla_config, select_device

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = TrainingSummary(seed=config.seed, dataset_repo_id=repo_id)

    _set_seed(config.seed)

    env_info = capture_environment(smolvla_checkpoint=config.pretrained)
    write_environment_json(env_info, output_dir / "environment.json")

    try:
        dataset_metadata = read_dataset_metadata(config.dataset_root)
        summary.dataset_metadata = dataset_metadata
    except FileNotFoundError as exc:
        summary.errors.append(f"dataset metadata not found: {exc}")
        return summary

    try:
        validate_training_dataset_metadata(dataset_metadata)
    except ValueError as exc:
        summary.errors.append(str(exc))
        return summary

    try:
        train_indices = episode_indices_for_split(config.dataset_root, config.splits_path, config.train_split)
    except ValueError as exc:
        summary.errors.append(str(exc))
        return summary
    if not train_indices:
        summary.errors.append(f"split {config.train_split!r} is empty")
        return summary

    vla_config = load_vla_config()
    device, device_reason = select_device(vla_config)
    if device_reason:
        summary.errors.append(device_reason)

    ds_meta = LeRobotDatasetMetadata(repo_id, root=config.dataset_root)
    cfg = SmolVLAConfig(pretrained_path=config.pretrained, device=str(device))
    try:
        policy = make_policy(cfg, ds_meta=ds_meta)
    except Exception as exc:  # noqa: BLE001
        summary.errors.append(f"policy load failed: {exc}")
        return summary
    # make_pre_post_processors(), when given a non-empty pretrained_path (always true here --
    # we fine-tune from lerobot/smolvla_base), loads the preprocessor/postprocessor straight from
    # that pretrained checkpoint's own saved config and never looks at the dataset_stats kwarg at
    # all (see lerobot.policies.factory.make_pre_post_processors's `if pretrained_path:` branch).
    # lerobot/smolvla_base's own saved stats are keyed by its ORIGINAL pretraining dataset names
    # ("so100.buffer.action", "so100-blue.buffer.action", "so100-red.buffer.action", ...), not the
    # plain "action"/"observation.state" keys _NormalizerProcessorStep looks up by -- so without
    # an explicit override, normalization/unnormalization silently becomes a no-op (raw rover
    # values pass through unchanged) rather than applying wrong-but-present SO100 stats. This is
    # exactly the override mechanism lerobot_train.py itself uses whenever pretrained_path is set
    # (see its own preprocessor_overrides/postprocessor_overrides construction) -- mirrored here,
    # not reinvented, so training actually normalizes against the rover's own dataset_stats.
    preprocessor_overrides = {
        "normalizer_processor": {
            "stats": ds_meta.stats,
            "features": {**cfg.input_features, **cfg.output_features},
            "norm_map": cfg.normalization_mapping,
        },
    }
    postprocessor_overrides = {
        "unnormalizer_processor": {
            "stats": ds_meta.stats,
            "features": cfg.output_features,
            "norm_map": cfg.normalization_mapping,
        },
    }
    preprocessor, postprocessor = make_pre_post_processors(
        cfg,
        pretrained_path=config.pretrained,
        dataset_stats=ds_meta.stats,
        preprocessor_overrides=preprocessor_overrides,
        postprocessor_overrides=postprocessor_overrides,
    )
    policy.train()

    delta_timestamps = resolve_delta_timestamps(policy.config, ds_meta)
    dataset = LeRobotDataset(repo_id, root=config.dataset_root, episodes=train_indices, delta_timestamps=delta_timestamps)
    summary.train_episode_count = len(train_indices)
    summary.train_frame_count = dataset.num_frames

    generator = torch.Generator().manual_seed(config.seed)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,
        generator=generator,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )
    dl_iter = iter(dataloader)

    def _next_batch():
        nonlocal dl_iter
        try:
            batch = next(dl_iter)
        except StopIteration:
            dl_iter = iter(dataloader)
            batch = next(dl_iter)
        for k, v in batch.items():
            if hasattr(v, "to"):
                batch[k] = v.to(device, non_blocking=True)
        return preprocessor(batch)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=config.learning_rate)

    losses: list[float] = []
    batch_latencies_ms: list[float] = []
    train_latencies_ms: list[float] = []
    total_latencies_ms: list[float] = []
    t_start = time.time()
    training_log_path = output_dir / "training_log.csv"
    try:
        # The `with` on tqdm guarantees progress.close() runs even if the loop raises --
        # tqdm never swallows or alters an exception, and checkpoint saving below is
        # unaffected either way (it only runs after this block succeeds).
        with training_log_path.open("w", encoding="utf-8") as f, \
                tqdm(range(config.steps), desc="Training", unit="step") as progress:
            f.write(",".join(TRAINING_LOG_FIELDS) + "\n")
            for step in progress:
                iter_start = time.time()
                batch = _next_batch()
                batch_latency_ms = (time.time() - iter_start) * 1000

                t0 = time.time()
                loss, _ = policy.forward(batch)
                loss_value = loss.item()
                if not math.isfinite(loss_value):
                    raise ValueError(f"non-finite loss at step {step}: {loss_value}")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_latency_ms = (time.time() - t0) * 1000

                total_latency_ms = (time.time() - iter_start) * 1000

                batch_latencies_ms.append(batch_latency_ms)
                train_latencies_ms.append(train_latency_ms)
                total_latencies_ms.append(total_latency_ms)
                losses.append(loss_value)
                f.write(f"{step},{loss_value},{batch_latency_ms:.2f},{train_latency_ms:.2f},{total_latency_ms:.2f}\n")
                progress.set_postfix(loss=f"{loss_value:.4f}", batch_ms=f"{batch_latency_ms:.0f}",
                                     train_ms=f"{train_latency_ms:.0f}", total_ms=f"{total_latency_ms:.0f}")
    except Exception as exc:  # noqa: BLE001
        summary.errors.append(f"training loop failed: {exc}")
        return summary

    summary.duration_s = time.time() - t_start
    summary.steps = len(losses)
    summary.initial_loss = losses[0]
    summary.final_loss = losses[-1]
    tail = losses[-max(1, len(losses) // 10):]
    summary.median_loss_last_10pct = statistics.median(tail)
    summary.median_step_latency_ms = statistics.median(train_latencies_ms)
    summary.median_batch_latency_ms = statistics.median(batch_latencies_ms)
    summary.median_total_step_latency_ms = statistics.median(total_latencies_ms)
    if device.type == "cuda":
        summary.peak_gpu_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    checkpoint_dir = output_dir / "checkpoint"
    try:
        policy.save_pretrained(checkpoint_dir)
        policy.config.save_pretrained(checkpoint_dir)
        preprocessor.save_pretrained(checkpoint_dir)
        postprocessor.save_pretrained(checkpoint_dir)
        summary.checkpoint_dir = str(checkpoint_dir)
    except Exception as exc:  # noqa: BLE001
        summary.errors.append(f"checkpoint save failed: {exc}")
        return summary

    config_dict = asdict(config)
    config_dict["dataset_root"] = str(config.dataset_root)
    config_dict["splits_path"] = str(config.splits_path)
    config_dict["output_dir"] = str(config.output_dir)
    config_dict["repo_id"] = repo_id
    config_dict["train_episode_indices"] = train_indices
    (output_dir / "training_config.yaml").write_text(yaml.safe_dump(config_dict, sort_keys=False), encoding="utf-8")

    return summary


def write_summary(summary: TrainingSummary, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(summary), indent=2) + "\n", encoding="utf-8")