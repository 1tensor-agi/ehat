from __future__ import annotations

import glob
import os
from dataclasses import asdict, is_dataclass
from typing import Any, Optional

import numpy as np
import torch
import torch.distributed as dist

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
) -> list[torch.optim.Optimizer]:
    muon_params = []
    muon_param_ids = set()
    decay_params = []
    no_decay_params = []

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
                muon_params.append(param)
                muon_param_ids.add(id(param))

    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in muon_param_ids:
            continue
        lower_name = name.lower()
        if param.ndim < 2 or lower_name.endswith("bias") or "norm" in lower_name or "ln_" in lower_name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    fused = torch.cuda.is_available()
    optimizers: list[torch.optim.Optimizer] = [
        torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=learning_rate,
            betas=betas,
            fused=fused,
        )
    ]
    if optimizer_name == "muon" and muon_params:
        optimizers.append(
            Muon(
                muon_params,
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
) -> None:
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["lr"] = base_lr
        if optimizer_name == "muon" and optimizer.__class__.__name__ == "Muon":
            for group in optimizer.param_groups:
                group["lr"] = base_lr * muon_lr_factor
                group["momentum"] = muon_momentum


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
