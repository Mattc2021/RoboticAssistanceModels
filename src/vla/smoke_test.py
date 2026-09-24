"""Orchestrates the Day 6.0 VLA smoke test:

    known LeRobot dataset -> SmolVLA -> forward -> backward ->
    mini training -> checkpoint -> (fresh process) reload -> inference

This proves the *external* stack works end to end in this environment. It
is explicitly not a real training run (see configs/vla.yaml's smoke_steps)
and never touches src/vla/schemas.py's rover contract.
"""
from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from vla.config import VLAConfig, select_device
from vla.environment import capture_environment, write_environment_json
from vla.policy import build_dataset, load_smolvla_policy, reload_policy_for_inference


@dataclass
class SmokeTestSummary:
    environment_pass: bool = False
    dataset_load_pass: bool = False
    model_load_pass: bool = False
    forward_pass: bool = False
    backward_pass: bool = False
    training_pass: bool = False
    checkpoint_save_pass: bool = False
    checkpoint_reload_pass: bool = False
    inference_pass: bool = False

    peak_gpu_memory_mb: Optional[float] = None
    median_forward_latency_ms: Optional[float] = None
    training_steps: int = 0
    initial_loss: Optional[float] = None
    final_loss: Optional[float] = None

    dataset_repo_id: Optional[str] = None
    num_episodes: Optional[int] = None
    num_frames: Optional[int] = None
    observation_keys: Optional[list] = None
    checkpoint_dir: Optional[str] = None
    inference_action_shape: Optional[list] = None
    errors: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def inspect_dataset(dataset) -> dict:
    sample = dataset[0]

    def _describe(v: Any) -> dict:
        try:
            return {"shape": list(v.shape), "dtype": str(v.dtype)}
        except AttributeError:
            return {"type": type(v).__name__}

    return {
        "num_episodes": dataset.num_episodes,
        "num_frames": dataset.num_frames,
        "observation_keys": [k for k in sample.keys() if k.startswith("observation")],
        "action_key_present": "action" in sample,
        "task_present": "task" in sample,
        "sample_shapes": {k: _describe(v) for k, v in sample.items()},
    }


def _print_dataset_inspection(repo_id: str, info: dict) -> None:
    print(f"\nDataset:\n{repo_id}\n")
    print(f"Episodes: {info['num_episodes']}")
    print(f"Frames: {info['num_frames']}\n")
    print("Observation keys:")
    for k in info["observation_keys"]:
        print(f"  {k}")
    print("\nAction:")
    print("  action" if info["action_key_present"] else "  MISSING")
    print()
    for key, shape_info in info["sample_shapes"].items():
        print(f"{key}: {shape_info}")


def run_smoke_test(config: VLAConfig, output_dir: Path) -> SmokeTestSummary:
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    summary = SmokeTestSummary(dataset_repo_id=config.reference_dataset_repo_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    env_info = capture_environment(smolvla_checkpoint=config.pretrained)
    write_environment_json(env_info, output_dir / "environment.json")
    summary.environment_pass = env_info.cuda_available and env_info.lerobot_version is not None
    if not summary.environment_pass:
        summary.errors.append("environment capture failed: CUDA or lerobot not available")
        return summary

    device, device_fallback_reason = select_device(config)
    if device_fallback_reason:
        summary.errors.append(device_fallback_reason)

    try:
        # Inspected raw (un-chunked) -- one action per frame, matching how
        # the dataset actually stores samples on disk. Training below uses a
        # *separate*, delta_timestamps-configured dataset (see build_dataset)
        # that additionally chunks `chunk_size` future actions per sample,
        # which SmolVLA's flow-matching objective requires.
        inspection_dataset = LeRobotDataset(config.reference_dataset_repo_id)
        info = inspect_dataset(inspection_dataset)
        summary.num_episodes = info["num_episodes"]
        summary.num_frames = info["num_frames"]
        summary.observation_keys = info["observation_keys"]
        _print_dataset_inspection(config.reference_dataset_repo_id, info)
        summary.dataset_load_pass = True
    except Exception as exc:  # noqa: BLE001
        summary.errors.append(f"dataset load failed: {exc}")
        return summary

    try:
        loaded = load_smolvla_policy(config.pretrained, config.reference_dataset_repo_id, device)
        loaded.policy.train()
        print(f"\nParameters: {loaded.num_parameters:,} (trainable: {loaded.num_trainable_parameters:,})")
        print(f"Load time: {loaded.load_time_s:.2f}s")
        if loaded.gpu_memory_allocated_mb is not None:
            print(f"GPU memory after load: {loaded.gpu_memory_allocated_mb:.1f} MB")
        summary.model_load_pass = True
    except Exception as exc:  # noqa: BLE001
        summary.errors.append(f"model load failed: {exc}")
        return summary

    try:
        dataset = build_dataset(config.reference_dataset_repo_id, loaded.policy.config, loaded.dataset_meta)
    except Exception as exc:  # noqa: BLE001
        summary.errors.append(f"chunked dataset build failed: {exc}")
        return summary

    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=config.batch_size, shuffle=True, num_workers=0, drop_last=True,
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
                batch[k] = v.to(device)
        return loaded.preprocessor(batch)

    forward_latencies_ms: list[float] = []

    try:
        batch = _next_batch()
        t0 = time.time()
        loss, _ = loaded.policy.forward(batch)
        forward_latencies_ms.append((time.time() - t0) * 1000)
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise ValueError(f"non-finite loss: {loss_value}")
        summary.initial_loss = loss_value
        summary.forward_pass = True
        print(f"\nForward smoke: loss={loss_value:.4f}  latency={forward_latencies_ms[0]:.1f}ms")
    except Exception as exc:  # noqa: BLE001
        summary.errors.append(f"forward pass failed: {exc}")
        return summary

    optimizer = torch.optim.AdamW(loaded.policy.parameters(), lr=1e-5)

    try:
        for step in range(config.backward_smoke_steps):
            batch = _next_batch()
            loss, _ = loaded.policy.forward(batch)
            if not math.isfinite(loss.item()):
                raise ValueError(f"non-finite loss at backward step {step}: {loss.item()}")
            optimizer.zero_grad()
            loss.backward()
            grad_norm = sum(
                p.grad.norm().item() for p in loaded.policy.parameters() if p.grad is not None
            )
            if grad_norm == 0.0:
                raise ValueError("zero total gradient norm -- gradients are not flowing")
            optimizer.step()
        summary.backward_pass = True
        print(f"Backward smoke: {config.backward_smoke_steps} steps, final grad_norm={grad_norm:.4f}")
    except Exception as exc:  # noqa: BLE001
        summary.errors.append(f"backward pass failed: {exc}")
        return summary

    training_log_path = output_dir / "training_log.csv"
    try:
        with training_log_path.open("w", encoding="utf-8") as f:
            f.write("step,loss,latency_ms\n")
            first_loss = None
            last_loss = None
            for step in range(config.smoke_steps):
                batch = _next_batch()
                t0 = time.time()
                loss, _ = loaded.policy.forward(batch)
                forward_latencies_ms.append((time.time() - t0) * 1000)
                loss_value = loss.item()
                if not math.isfinite(loss_value):
                    raise ValueError(f"non-finite loss at training step {step}: {loss_value}")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if first_loss is None:
                    first_loss = loss_value
                last_loss = loss_value
                f.write(f"{step},{loss_value},{forward_latencies_ms[-1]:.2f}\n")
        summary.training_steps = config.smoke_steps
        summary.initial_loss = first_loss
        summary.final_loss = last_loss
        summary.training_pass = True
        print(f"\nTraining smoke: {config.smoke_steps} steps, loss {first_loss:.4f} -> {last_loss:.4f}")
        print("(loss improvement here is informational only, not a claim of a useful policy)")
    except Exception as exc:  # noqa: BLE001
        summary.errors.append(f"training smoke failed: {exc}")
        return summary

    summary.median_forward_latency_ms = statistics.median(forward_latencies_ms)
    if device.type == "cuda":
        summary.peak_gpu_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    checkpoint_dir = output_dir / "checkpoint"
    try:
        loaded.policy.save_pretrained(checkpoint_dir)
        loaded.policy.config.save_pretrained(checkpoint_dir)
        loaded.preprocessor.save_pretrained(checkpoint_dir)
        loaded.postprocessor.save_pretrained(checkpoint_dir)
        summary.checkpoint_dir = str(checkpoint_dir)
        summary.checkpoint_save_pass = True
        print(f"\nCheckpoint saved: {checkpoint_dir}")
    except Exception as exc:  # noqa: BLE001
        summary.errors.append(f"checkpoint save failed: {exc}")
        return summary

    # Reload + inference happen via a *separate process* invocation
    # (scripts/vla_smoke_test.py --checkpoint ... --inference-only) for the
    # real end-to-end guarantee; run_inference_only below is what that
    # fresh process calls. We also smoke-test it once here in-process so a
    # single `--run` catches most problems immediately.
    try:
        inference_result = run_inference_only(checkpoint_dir, config.reference_dataset_repo_id, config)
        summary.checkpoint_reload_pass = True
        summary.inference_pass = True
        summary.inference_action_shape = inference_result["action_shape"]
        print(f"\nInference smoke (in-process): action shape={inference_result['action_shape']}, "
              f"latency={inference_result['latency_ms']:.1f}ms")
    except Exception as exc:  # noqa: BLE001
        summary.errors.append(f"checkpoint reload/inference failed: {exc}")
        return summary

    return summary


def run_inference_only(checkpoint_dir: Path, repo_id: str, config: VLAConfig) -> dict:
    """Load a checkpoint fresh (meant to be called from a new process) and
    run one inference step. Returns a dict with action shape/dtype/value
    and latency -- callers judge validity, not correctness of the action."""
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    device, _ = select_device(config)
    policy, preprocessor, postprocessor, load_time_s = reload_policy_for_inference(checkpoint_dir, device)

    dataset = LeRobotDataset(repo_id)
    sample = dataset[0]
    batch = {k: (v.unsqueeze(0).to(device) if hasattr(v, "to") else [v]) for k, v in sample.items()}
    batch = preprocessor(batch)

    t0 = time.time()
    with torch.no_grad():
        action = policy.select_action(batch)
    latency_ms = (time.time() - t0) * 1000

    if not torch.isfinite(action).all():
        raise ValueError(f"inference produced a non-finite action: {action.detach().cpu().tolist()}")
    action_list = action.detach().cpu().tolist()

    return {
        "action_shape": list(action.shape),
        "action_dtype": str(action.dtype),
        "example_action": action_list,
        "latency_ms": latency_ms,
        "load_time_s": load_time_s,
    }


def write_summary(summary: SmokeTestSummary, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(summary), indent=2) + "\n", encoding="utf-8")
