from __future__ import annotations

import argparse
import glob
import os
import time
import uuid
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from src.models import BucketedGPT, BucketedGPTConfig


def parse_bucket_exits(raw: str) -> tuple[int, ...]:
    if not raw:
        return ()
    return tuple(int(part) for part in raw.split(",") if part.strip())


def print0(*args, **kwargs) -> None:
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(*args, **kwargs)


def _peek_data_shard(filename: str) -> int:
    with open(filename, "rb") as f:
        header = np.frombuffer(f.read(256 * 4), dtype=np.int32)
    if header[0] != 20240520:
        raise ValueError(f"Unexpected magic number in {filename}")
    if header[1] != 1:
        raise ValueError(f"Unsupported shard version in {filename}")
    return int(header[2])


def _load_data_shard(filename: str) -> np.ndarray:
    with open(filename, "rb") as f:
        header = np.frombuffer(f.read(256 * 4), dtype=np.int32)
        if header[0] != 20240520 or header[1] != 1:
            raise ValueError(f"Bad shard header in {filename}")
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


@dataclass
class TrainingArgs:
    train_bin: str
    val_bin: str
    model: str
    output_dir: str
    sequence_length: int
    device_batch_size: int
    total_batch_size: int
    num_iterations: int
    learning_rate: float
    warmup_iters: int
    warmdown_iters: int
    weight_decay: float
    val_loss_every: int
    val_max_steps: int
    optimizer: str
    bucket_exits: tuple[int, ...]
    exit_loss_weight: float
    stochastic_depth_max_prob: float
    activation_checkpointing: bool
    compile_model: bool
    init_from_hf: str
    qk_norm: Optional[bool]
    activation: Optional[str]
    position_embedding_type: Optional[str]
    norm_type: Optional[str]
    muon_lr_factor: float
    muon_momentum: float
    save_every: int


def get_args() -> TrainingArgs:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-bin", default="data/fineweb10B/fineweb_train_*.bin")
    parser.add_argument("--val-bin", default="data/fineweb10B/fineweb_val_*.bin")
    parser.add_argument("--model", default="modern-125m")
    parser.add_argument("--output-dir", default="logs")
    parser.add_argument("--sequence-length", type=int, default=1024)
    parser.add_argument("--device-batch-size", type=int, default=8)
    parser.add_argument("--total-batch-size", type=int, default=8 * 8)
    parser.add_argument("--num-iterations", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-iters", type=int, default=0)
    parser.add_argument("--warmdown-iters", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--val-loss-every", type=int, default=250)
    parser.add_argument("--val-max-steps", type=int, default=20)
    parser.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw")
    parser.add_argument("--bucket-exits", default="")
    parser.add_argument("--exit-loss-weight", type=float, default=0.0)
    parser.add_argument("--stochastic-depth-max-prob", type=float, default=0.0)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--compile-model", action="store_true")
    parser.add_argument("--init-from-hf", default="")
    parser.add_argument(
        "--qk-norm",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--activation", choices=["gelu", "relu2"], default=None)
    parser.add_argument(
        "--position-embedding-type",
        choices=["learned", "rope"],
        default=None,
    )
    parser.add_argument(
        "--norm-type",
        choices=["layernorm", "rmsnorm"],
        default=None,
    )
    parser.add_argument("--muon-lr-factor", type=float, default=0.1)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--save-every", type=int, default=0)
    args = parser.parse_args()
    return TrainingArgs(
        train_bin=args.train_bin,
        val_bin=args.val_bin,
        model=args.model,
        output_dir=args.output_dir,
        sequence_length=args.sequence_length,
        device_batch_size=args.device_batch_size,
        total_batch_size=args.total_batch_size,
        num_iterations=args.num_iterations,
        learning_rate=args.learning_rate,
        warmup_iters=args.warmup_iters,
        warmdown_iters=args.warmdown_iters,
        weight_decay=args.weight_decay,
        val_loss_every=args.val_loss_every,
        val_max_steps=args.val_max_steps,
        optimizer=args.optimizer,
        bucket_exits=parse_bucket_exits(args.bucket_exits),
        exit_loss_weight=args.exit_loss_weight,
        stochastic_depth_max_prob=args.stochastic_depth_max_prob,
        activation_checkpointing=args.activation_checkpointing,
        compile_model=args.compile_model,
        init_from_hf=args.init_from_hf,
        qk_norm=args.qk_norm,
        activation=args.activation,
        position_embedding_type=args.position_embedding_type,
        norm_type=args.norm_type,
        muon_lr_factor=args.muon_lr_factor,
        muon_momentum=args.muon_momentum,
        save_every=args.save_every,
    )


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


def get_lr(step: int, args: TrainingArgs) -> float:
    if args.warmup_iters > 0 and step < args.warmup_iters:
        return args.learning_rate * (step + 1) / args.warmup_iters
    plateau_end = args.num_iterations - args.warmdown_iters
    if step < plateau_end:
        return args.learning_rate
    if args.warmdown_iters <= 0:
        return args.learning_rate
    ratio = max(0.0, (args.num_iterations - step) / args.warmdown_iters)
    return args.learning_rate * ratio


def apply_lr(optimizers: list[torch.optim.Optimizer], base_lr: float, args: TrainingArgs) -> None:
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["lr"] = base_lr
        if args.optimizer == "muon" and optimizer.__class__.__name__ == "Muon":
            for group in optimizer.param_groups:
                group["lr"] = base_lr * args.muon_lr_factor
                group["momentum"] = args.muon_momentum


def maybe_average(value: torch.Tensor) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(value, op=dist.ReduceOp.AVG)
    return value


def compute_exit_loss(
    exit_logits: dict[int, torch.Tensor],
    targets: torch.Tensor,
) -> torch.Tensor:
    if not exit_logits:
        return targets.new_zeros(())
    losses = []
    for logits in exit_logits.values():
        losses.append(
            torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-1,
            )
        )
    return torch.stack(losses).mean()


def save_checkpoint(
    path: str,
    raw_model: BucketedGPT,
    optimizers: list[torch.optim.Optimizer],
    step: int,
    args: TrainingArgs,
) -> None:
    checkpoint = {
        "step": step,
        "run_id": os.path.basename(path).replace(".pt", ""),
        "model": raw_model.state_dict(),
        "optimizers": [opt.state_dict() for opt in optimizers],
        "args": args.__dict__,
    }
    torch.save(checkpoint, path)


def main() -> None:
    args = get_args()
    device, rank, world_size, master_process = setup_distributed()
    try:
        def amp_context():
            if device.type == "cuda":
                return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if device.type == "cpu":
                return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
            return nullcontext()

        if args.init_from_hf:
            model = BucketedGPT.from_pretrained_hf(
                args.init_from_hf,
                bucket_exits=args.bucket_exits,
                stochastic_depth_max_prob=args.stochastic_depth_max_prob,
                activation_checkpointing=args.activation_checkpointing,
            )
            if args.sequence_length > model.config.block_size:
                raise ValueError(
                    f"sequence_length {args.sequence_length} exceeds pretrained block size "
                    f"{model.config.block_size}"
                )
            model.config.block_size = args.sequence_length
        else:
            overrides = dict(
                block_size=args.sequence_length,
                bucket_exits=args.bucket_exits,
                stochastic_depth_max_prob=args.stochastic_depth_max_prob,
                activation_checkpointing=args.activation_checkpointing,
            )
            if args.qk_norm is not None:
                overrides["qk_norm"] = args.qk_norm
            if args.activation is not None:
                overrides["activation"] = args.activation
            if args.position_embedding_type is not None:
                overrides["position_embedding_type"] = args.position_embedding_type
            if args.norm_type is not None:
                overrides["norm_type"] = args.norm_type
            model_cfg = BucketedGPTConfig.from_name(
                args.model,
                **overrides,
            )
            model = BucketedGPT(model_cfg)

        model = model.to(device)
        if args.compile_model and hasattr(torch, "compile"):
            model = torch.compile(model)

        ddp_model = (
            DDP(model, device_ids=[device.index]) if dist.is_initialized() else model
        )
        raw_model = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model

        if args.total_batch_size % (args.device_batch_size * world_size) != 0:
            raise ValueError("total_batch_size must divide by device_batch_size * world_size")
        grad_accum_steps = args.total_batch_size // (args.device_batch_size * world_size)
        optimizers = raw_model.configure_optimizers(
            optimizer_name=args.optimizer,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            muon_lr_factor=args.muon_lr_factor,
            muon_momentum=args.muon_momentum,
        )

        train_loader = DistributedDataLoader(
            args.train_bin,
            args.device_batch_size,
            args.sequence_length,
            rank,
            world_size,
        )
        val_loader = DistributedDataLoader(
            args.val_bin,
            args.device_batch_size,
            args.sequence_length,
            rank,
            world_size,
        )

        os.makedirs(args.output_dir, exist_ok=True)
        run_id = str(uuid.uuid4())
        checkpoint_prefix = os.path.join(args.output_dir, run_id)

        timings = []
        for step in range(args.num_iterations + 1):
            last_step = step == args.num_iterations

            should_validate = (
                last_step
                or (
                    args.val_loss_every > 0
                    and step % args.val_loss_every == 0
                )
            )
            if should_validate and args.val_max_steps > 0:
                ddp_model.eval()
                val_loader.reset()
                val_loss = torch.zeros((), device=device)
                with torch.no_grad():
                    for _ in range(args.val_max_steps):
                        x_val, y_val = val_loader.next_batch(device)
                        with amp_context():
                            outputs = ddp_model(
                                x_val,
                                y_val,
                                return_logits=False,
                                return_exit_logits=args.exit_loss_weight > 0,
                            )
                            loss = outputs.loss
                            if args.exit_loss_weight > 0:
                                loss = loss + args.exit_loss_weight * compute_exit_loss(
                                    outputs.exit_logits,
                                    y_val,
                                )
                        val_loss += loss.detach()
                val_loss = maybe_average(val_loss / args.val_max_steps)
                print0(f"step {step:5d} | val loss {val_loss.item():.4f}")
                ddp_model.train()

            if last_step:
                break

            t0 = time.time()
            ddp_model.train()
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)

            train_loss = torch.zeros((), device=device)
            for micro_step in range(grad_accum_steps):
                x, y = train_loader.next_batch(device)
                sync_context = (
                    ddp_model.no_sync()
                    if isinstance(ddp_model, DDP) and micro_step < grad_accum_steps - 1
                    else nullcontext()
                )
                with sync_context:
                    with amp_context():
                        outputs = ddp_model(
                            x,
                            y,
                            return_logits=False,
                            return_exit_logits=args.exit_loss_weight > 0,
                            return_bucket_hiddens=False,
                            stochastic_depth=args.stochastic_depth_max_prob > 0,
                        )
                        loss = outputs.loss
                        if args.exit_loss_weight > 0:
                            loss = loss + args.exit_loss_weight * compute_exit_loss(
                                outputs.exit_logits,
                                y,
                            )
                        train_loss = train_loss + loss.detach()
                        scaled_loss = loss / grad_accum_steps
                    scaled_loss.backward()

            lr = get_lr(step, args)
            apply_lr(optimizers, lr, args)
            for optimizer in optimizers:
                optimizer.step()

            if master_process and (
                args.save_every > 0 and (step + 1) % args.save_every == 0
            ):
                save_checkpoint(
                    f"{checkpoint_prefix}_step{step + 1:06d}.pt",
                    raw_model,
                    optimizers,
                    step + 1,
                    args,
                )

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = time.time() - t0
            timings.append(dt)
            tokens_per_second = (
                args.device_batch_size * args.sequence_length * world_size * grad_accum_steps
            ) / dt
            print0(
                f"step {step + 1:5d} | train loss {(train_loss / grad_accum_steps).item():.4f} "
                f"| lr {lr:.2e} | {dt * 1000:.2f} ms | {tokens_per_second:.0f} tok/s"
            )

        if master_process:
            save_checkpoint(
                f"{checkpoint_prefix}_final.pt",
                raw_model,
                optimizers,
                args.num_iterations,
                args,
            )
            if timings:
                print0(f"final avg step time: {1000 * sum(timings) / len(timings):.2f} ms")
    finally:
        cleanup_distributed()
if __name__ == "__main__":
    main()
