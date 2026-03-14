from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from dataclasses import asdict, is_dataclass
from typing import Any, Optional

import numpy as np
import torch
import torch.distributed as dist

from src.eval import compute_context_oracle_at_positions, sample_context_positions
from src.optim import Muon


def print0(*args, **kwargs) -> None:
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(*args, **kwargs)


def _peek_data_shard(filename: str) -> int:
    with open(filename, "rb") as f:
        header = np.frombuffer(f.read(256 * 4), dtype=np.int32)
    if header[0] != 20240520 or header[1] != 1:
        raise ValueError(f"Invalid shard header in {filename}")
    return int(header[2])


def _load_data_shard(filename: str) -> np.ndarray:
    with open(filename, "rb") as f:
        header = np.frombuffer(f.read(256 * 4), dtype=np.int32)
        if header[0] != 20240520 or header[1] != 1:
            raise ValueError(f"Invalid shard header in {filename}")
        num_tokens = int(header[2])
        tokens = np.frombuffer(f.read(), dtype=np.uint16)
    if len(tokens) != num_tokens:
        raise ValueError(f"Shard length mismatch in {filename}")
    return tokens


class DistributedDataLoader:
    def __init__(
        self,
        filename_pattern: str,
        batch_size: int,
        sequence_length: int,
        process_rank: int,
        num_processes: int,
    ) -> None:
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.process_rank = process_rank
        self.num_processes = num_processes
        self.files = sorted(glob.glob(filename_pattern))
        if not self.files:
            raise FileNotFoundError(
                f"No data shards match pattern {filename_pattern!r}"
            )
        self.ntok_total = sum(_peek_data_shard(path) for path in self.files)
        self.reset()

    def reset(self) -> None:
        self.current_shard = 0
        self.current_position = self.process_rank * self.batch_size * self.sequence_length
        self.tokens = _load_data_shard(self.files[self.current_shard])

    def advance(self) -> None:
        self.current_shard = (self.current_shard + 1) % len(self.files)
        self.current_position = self.process_rank * self.batch_size * self.sequence_length
        self.tokens = _load_data_shard(self.files[self.current_shard])

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        span = self.batch_size * self.sequence_length
        buf = self.tokens[self.current_position : self.current_position + span + 1]
        if len(buf) < span + 1:
            self.advance()
            return self.next_batch(device)
        buf = torch.tensor(buf.astype(np.int64), dtype=torch.long)
        x = buf[:-1].view(self.batch_size, self.sequence_length)
        y = buf[1:].view(self.batch_size, self.sequence_length)
        self.current_position += span * self.num_processes
        if self.current_position + span * self.num_processes + 1 > len(self.tokens):
            self.advance()
        return x.to(device), y.to(device)


def setup_distributed() -> tuple[torch.device, int, int, bool]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        dist.init_process_group(backend="nccl")
        return device, rank, world_size, rank == 0

    if torch.cuda.is_available():
        device = torch.device("cuda", 0)
    else:
        device = torch.device("cpu")
    return device, 0, 1, True


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def maybe_average(value: torch.Tensor) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(value, op=dist.ReduceOp.AVG)
    return value


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizers: list[torch.optim.Optimizer],
    step: int,
    metadata: dict[str, Any],
) -> None:
    checkpoint = {
        "step": step,
        "model": model.state_dict(),
        "optimizers": [opt.state_dict() for opt in optimizers],
        "metadata": metadata,
    }
    torch.save(checkpoint, path)


def build_optimizers(
    model: torch.nn.Module,
    optimizer_name: str,
    learning_rate: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.95),
    muon_lr_factor: float = 0.1,
    muon_momentum: float = 0.95,
    backbone_lr_factor: float = 1.0,
) -> list[torch.optim.Optimizer]:
    muon_params = []
    muon_backbone_params = []
    muon_param_ids = set()
    decay_params = []
    no_decay_params = []
    backbone_decay_params = []
    backbone_no_decay_params = []

    if optimizer_name == "muon":
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            lower_name = name.lower()
            if (
                param.ndim == 2
                and "wte" not in lower_name
                and "wpe" not in lower_name
                and "lm_head" not in lower_name
                and "embed" not in lower_name
            ):
                if name.startswith("backbone.") and backbone_lr_factor != 1.0:
                    muon_backbone_params.append(param)
                else:
                    muon_params.append(param)
                muon_param_ids.add(id(param))

    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in muon_param_ids:
            continue
        lower_name = name.lower()
        is_backbone = name.startswith("backbone.") and backbone_lr_factor != 1.0
        if param.ndim < 2 or lower_name.endswith("bias") or "norm" in lower_name or "ln_" in lower_name:
            if is_backbone:
                backbone_no_decay_params.append(param)
            else:
                no_decay_params.append(param)
        else:
            if is_backbone:
                backbone_decay_params.append(param)
            else:
                decay_params.append(param)

    fused = torch.cuda.is_available()
    adamw_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    if backbone_lr_factor != 1.0:
        backbone_lr = learning_rate * backbone_lr_factor
        if backbone_decay_params:
            adamw_groups.append({"params": backbone_decay_params, "weight_decay": weight_decay, "lr": backbone_lr, "_backbone": True})
        if backbone_no_decay_params:
            adamw_groups.append({"params": backbone_no_decay_params, "weight_decay": 0.0, "lr": backbone_lr, "_backbone": True})
    optimizers: list[torch.optim.Optimizer] = [
        torch.optim.AdamW(
            adamw_groups,
            lr=learning_rate,
            betas=betas,
            fused=fused,
        )
    ]
    if optimizer_name == "muon" and (muon_params or muon_backbone_params):
        muon_groups = []
        if muon_params:
            muon_groups.append({"params": muon_params, "lr": learning_rate * muon_lr_factor})
        if muon_backbone_params:
            muon_groups.append({"params": muon_backbone_params, "lr": learning_rate * muon_lr_factor * backbone_lr_factor, "_backbone": True})
        optimizers.append(
            Muon(
                muon_groups,
                lr=learning_rate * muon_lr_factor,
                momentum=muon_momentum,
            )
        )
    return optimizers


def apply_lr(
    optimizers: list[torch.optim.Optimizer],
    base_lr: float,
    optimizer_name: str,
    muon_lr_factor: float,
    muon_momentum: float,
    backbone_lr_factor: float = 1.0,
) -> None:
    for optimizer in optimizers:
        if optimizer_name == "muon" and optimizer.__class__.__name__ == "Muon":
            for group in optimizer.param_groups:
                is_backbone = group.get("_backbone", False)
                lr = base_lr * muon_lr_factor * (backbone_lr_factor if is_backbone else 1.0)
                group["lr"] = lr
                group["momentum"] = muon_momentum
        else:
            for group in optimizer.param_groups:
                is_backbone = group.get("_backbone", False)
                group["lr"] = base_lr * (backbone_lr_factor if is_backbone else 1.0)


class WandbLogger:
    def __init__(
        self,
        enabled: bool,
        config: Optional[dict[str, Any]] = None,
        *,
        project: str = "",
        entity: str = "",
        name: str = "",
        tags: Optional[list[str]] = None,
        mode: str = "online",
    ) -> None:
        self.enabled = enabled
        self.run = None
        if not enabled:
            return
        try:
            import wandb
        except ImportError as exc:
            raise ImportError("W&B logging requested but `wandb` is not installed.") from exc
        self.run = wandb.init(
            project=project or None,
            entity=entity or None,
            name=name or None,
            tags=tags or None,
            config=_serialize_config(config or {}),
            mode=mode,
        )

    def log(self, metrics: dict[str, Any], step: int) -> None:
        if self.run is not None:
            self.run.log(metrics, step=step)

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()


def _serialize_config(config: dict[str, Any]) -> dict[str, Any]:
    serialized = {}
    for key, value in config.items():
        if is_dataclass(value):
            serialized[key] = asdict(value)
        else:
            serialized[key] = value
    return serialized


@dataclass
class _ReplayBucket:
    features: torch.Tensor
    targets: torch.Tensor
    size: int = 0
    ptr: int = 0


class ContextOracleReplayBuffer:
    def __init__(
        self,
        buckets: tuple[int, ...],
        feature_dim: int,
        capacity: int,
        *,
        pin_memory: bool = False,
    ) -> None:
        if capacity <= 0:
            raise ValueError("ContextOracleReplayBuffer capacity must be positive")
        self.capacity = capacity
        self.feature_dim = feature_dim
        self.pin_memory = pin_memory
        self.storage = {
            bucket: _ReplayBucket(
                features=torch.empty(
                    (capacity, feature_dim),
                    dtype=torch.float32,
                    pin_memory=pin_memory,
                ),
                targets=torch.empty(
                    (capacity,),
                    dtype=torch.float32,
                    pin_memory=pin_memory,
                ),
            )
            for bucket in buckets
        }

    def add(
        self,
        bucket: int,
        features: torch.Tensor,
        targets: torch.Tensor,
    ) -> int:
        if bucket not in self.storage:
            return 0
        if features.numel() == 0:
            return 0
        if features.ndim != 2 or features.size(1) != self.feature_dim:
            raise ValueError("Replay features have unexpected shape")
        if targets.ndim != 1 or targets.size(0) != features.size(0):
            raise ValueError("Replay targets must match feature rows")
        slot = self.storage[bucket]
        n = min(features.size(0), self.capacity)
        features = features[-n:]
        targets = targets[-n:]
        end = slot.ptr + n
        if end <= self.capacity:
            slot.features[slot.ptr:end].copy_(features, non_blocking=False)
            slot.targets[slot.ptr:end].copy_(targets, non_blocking=False)
        else:
            first = self.capacity - slot.ptr
            slot.features[slot.ptr:].copy_(features[:first], non_blocking=False)
            slot.targets[slot.ptr:].copy_(targets[:first], non_blocking=False)
            remain = n - first
            slot.features[:remain].copy_(features[first:], non_blocking=False)
            slot.targets[:remain].copy_(targets[first:], non_blocking=False)
        slot.ptr = (slot.ptr + n) % self.capacity
        slot.size = min(slot.size + n, self.capacity)
        return n

    def sample(
        self,
        bucket: int,
        batch_size: int,
        device: torch.device,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        if bucket not in self.storage or batch_size <= 0:
            return None
        slot = self.storage[bucket]
        if slot.size == 0:
            return None
        sample_n = min(batch_size, slot.size)
        indices = torch.randint(0, slot.size, (sample_n,))
        features = slot.features[indices].to(device=device, non_blocking=self.pin_memory)
        targets = slot.targets[indices].to(device=device, non_blocking=self.pin_memory)
        return features, targets

    def sizes(self) -> dict[int, int]:
        return {bucket: slot.size for bucket, slot in self.storage.items()}


@torch.no_grad()
def refresh_context_oracle_replay(
    model,
    outputs,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    replay_buffer: ContextOracleReplayBuffer,
    *,
    sample_fraction: float,
    max_samples: int,
    horizon: int,
    gamma: float,
    chunk_size: int,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    aux_selection = outputs.aux_selection
    if aux_selection is None and (sample_fraction <= 0.0 or max_samples == 0):
        return metrics
    for lower, _upper in model.vertical_pairs:
        features = outputs.feature_tensors.get(lower)
        if features is None:
            continue
        if aux_selection is not None:
            batch_indices = aux_selection.batch_indices
            positions = aux_selection.positions
            replay_features = features
        else:
            batch_indices, positions = sample_context_positions(
                targets,
                sample_fraction=sample_fraction,
                max_samples=max_samples,
            )
            if batch_indices.numel() == 0:
                continue
            replay_features = features[batch_indices, positions]
        values = compute_context_oracle_at_positions(
            model.backbone,
            input_ids,
            targets,
            outputs.backbone,
            bucket=lower,
            batch_indices=batch_indices,
            positions=positions,
            horizon=horizon,
            gamma=gamma,
            chunk_size=chunk_size,
        )
        count = replay_buffer.add(
            lower,
            replay_features.detach().float().cpu(),
            values.detach().float().cpu(),
        )
        metrics[f"ctx_replay_added_b{lower}"] = float(count)
        metrics[f"ctx_replay_size_b{lower}"] = float(replay_buffer.sizes()[lower])
    return metrics


def compute_context_replay_loss(
    model,
    replay_buffer: ContextOracleReplayBuffer,
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[Optional[torch.Tensor], dict[str, float]]:
    if batch_size <= 0:
        return None, {}
    losses = []
    metrics: dict[str, float] = {}
    for lower, _upper in model.vertical_pairs:
        if str(lower) not in model.context_heads:
            continue
        sample = replay_buffer.sample(lower, batch_size, device)
        if sample is None:
            continue
        features, targets = sample
        prediction = model.context_heads[str(lower)](features)
        loss = torch.nn.functional.huber_loss(prediction, targets)
        losses.append(loss)
        metrics[f"loss_ctx_replay_b{lower}"] = float(loss.detach())
        metrics[f"ctx_replay_size_b{lower}"] = float(replay_buffer.sizes()[lower])
    if not losses:
        return None, metrics
    return torch.stack(losses).mean(), metrics
