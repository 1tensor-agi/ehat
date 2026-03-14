from __future__ import annotations

import argparse
import os
import time
import uuid
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Optional

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from src.eval import sample_context_positions
from src.models import AuxTokenSelection, BucketedGPT, BucketedGPTConfig, EHATModel, EHATModelConfig
from src.train import EHATLossConfig, compute_ehat_losses, get_ablation_spec, linear_anneal, list_ablation_names
from src.train.common import (
    ContextOracleReplayBuffer,
    DistributedDataLoader,
    WandbLogger,
    apply_lr,
    build_optimizers,
    cleanup_distributed,
    compute_context_replay_loss,
    maybe_average,
    print0,
    refresh_context_oracle_replay,
    save_checkpoint,
    setup_distributed,
)


def parse_csv_ints(raw: str) -> tuple[int, ...]:
    if not raw:
        return ()
    return tuple(int(part) for part in raw.split(",") if part.strip())


def default_bucket_exits(n_layer: int) -> tuple[int, ...]:
    a = max(1, round(0.3 * n_layer))
    b = max(a + 1, round(0.7 * n_layer))
    return tuple(sorted({a, b, n_layer}))


@dataclass
class TrainEHATArgs:
    train_bin: str
    val_bin: str
    backbone_model: str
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
    compile_model: bool
    init_from_hf: str
    bucket_exits: tuple[int, ...]
    draft_buckets: tuple[int, ...]
    latent_dim: int
    packet_dim: int
    event_dim: int
    event_time_dim: int
    max_horizon: int
    context_horizon: int
    event_threshold: float
    mtp_horizon: int
    teacher_force_start: float
    teacher_force_end: float
    ablation: str
    stochastic_depth_max_prob: float
    activation_checkpointing: bool
    qk_norm: Optional[bool]
    activation: Optional[str]
    position_embedding_type: Optional[str]
    norm_type: Optional[str]
    muon_lr_factor: float
    muon_momentum: float
    save_every: int
    wandb: bool
    wandb_project: str
    wandb_entity: str
    wandb_name: str
    wandb_tags: list[str]
    wandb_mode: str
    context_target_mode: str
    context_oracle_fraction: float
    context_oracle_max_samples: int
    context_oracle_horizon: int
    context_oracle_chunk_size: int
    context_oracle_replay_capacity: int
    context_oracle_replay_batch_size: int
    context_oracle_replay_refresh_every: int
    context_oracle_replay_weight: float
    aux_loss_fraction: float
    aux_loss_max_samples: int
    rollout_row_chunk_size: int
    detach_aux_backbone: bool
    aux_warmup_steps: int
    init_from_checkpoint: str
    freeze_backbone: bool
    backbone_lr_factor: float
    lambda_exit: Optional[float]
    lambda_self: Optional[float]
    lambda_spec: Optional[float]
    lambda_state: Optional[float]
    lambda_ov: Optional[float]
    lambda_utility: Optional[float]
    lambda_vert: Optional[float]
    lambda_pkt: Optional[float]
    lambda_mtp: Optional[float]


def get_args() -> TrainEHATArgs:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-bin", default="data/fineweb10B/fineweb_train_*.bin")
    parser.add_argument("--val-bin", default="data/fineweb10B/fineweb_val_*.bin")
    parser.add_argument("--backbone-model", default="modern-125m")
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
    parser.add_argument("--compile-model", action="store_true")
    parser.add_argument("--init-from-hf", default="")
    parser.add_argument("--bucket-exits", default="")
    parser.add_argument("--draft-buckets", default="")
    parser.add_argument("--latent-dim", type=int, default=0)
    parser.add_argument("--packet-dim", type=int, default=128)
    parser.add_argument("--event-dim", type=int, default=256)
    parser.add_argument("--event-time-dim", type=int, default=32)
    parser.add_argument("--max-horizon", type=int, default=4)
    parser.add_argument("--context-horizon", type=int, default=8)
    parser.add_argument("--event-threshold", type=float, default=0.5)
    parser.add_argument("--mtp-horizon", type=int, default=4)
    parser.add_argument("--teacher-force-start", type=float, default=1.0)
    parser.add_argument("--teacher-force-end", type=float, default=0.3)
    parser.add_argument("--ablation", choices=list_ablation_names(), default="stage_a_fixed")
    parser.add_argument("--stochastic-depth-max-prob", type=float, default=0.1)
    parser.add_argument("--activation-checkpointing", action="store_true")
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
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="ehat")
    parser.add_argument("--wandb-entity", default="")
    parser.add_argument("--wandb-name", default="")
    parser.add_argument("--wandb-tags", default="")
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    parser.add_argument(
        "--context-target-mode",
        choices=["proxy", "oracle", "hybrid"],
        default="proxy",
    )
    parser.add_argument("--context-oracle-fraction", type=float, default=0.0)
    parser.add_argument("--context-oracle-max-samples", type=int, default=0)
    parser.add_argument("--context-oracle-horizon", type=int, default=8)
    parser.add_argument("--context-oracle-chunk-size", type=int, default=16)
    parser.add_argument("--context-oracle-replay-capacity", type=int, default=0)
    parser.add_argument("--context-oracle-replay-batch-size", type=int, default=0)
    parser.add_argument("--context-oracle-replay-refresh-every", type=int, default=0)
    parser.add_argument("--context-oracle-replay-weight", type=float, default=1.0)
    parser.add_argument("--aux-loss-fraction", type=float, default=0.25)
    parser.add_argument("--aux-loss-max-samples", type=int, default=0)
    parser.add_argument("--rollout-row-chunk-size", type=int, default=256)
    parser.add_argument("--detach-aux-backbone", action="store_true")
    parser.add_argument("--aux-warmup-steps", type=int, default=0)
    parser.add_argument("--lambda-exit", type=float, default=None)
    parser.add_argument("--lambda-self", type=float, default=None)
    parser.add_argument("--lambda-spec", type=float, default=None)
    parser.add_argument("--lambda-state", type=float, default=None)
    parser.add_argument("--lambda-ov", type=float, default=None)
    parser.add_argument("--lambda-utility", type=float, default=None)
    parser.add_argument("--lambda-vert", type=float, default=None)
    parser.add_argument("--lambda-pkt", type=float, default=None)
    parser.add_argument("--lambda-mtp", type=float, default=None)
    parser.add_argument("--init-from-checkpoint", default="", help="Path to a training checkpoint to load backbone weights from")
    parser.add_argument("--freeze-backbone", action="store_true", help="Freeze backbone parameters, only train EHAT modules")
    parser.add_argument("--backbone-lr-factor", type=float, default=1.0, help="LR multiplier for backbone params (e.g. 0.1 for Phase A3)")
    args = parser.parse_args()
    return TrainEHATArgs(
        train_bin=args.train_bin,
        val_bin=args.val_bin,
        backbone_model=args.backbone_model,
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
        compile_model=args.compile_model,
        init_from_hf=args.init_from_hf,
        bucket_exits=parse_csv_ints(args.bucket_exits),
        draft_buckets=parse_csv_ints(args.draft_buckets),
        latent_dim=args.latent_dim,
        packet_dim=args.packet_dim,
        event_dim=args.event_dim,
        event_time_dim=args.event_time_dim,
        max_horizon=args.max_horizon,
        context_horizon=args.context_horizon,
        event_threshold=args.event_threshold,
        mtp_horizon=args.mtp_horizon,
        teacher_force_start=args.teacher_force_start,
        teacher_force_end=args.teacher_force_end,
        ablation=args.ablation,
        stochastic_depth_max_prob=args.stochastic_depth_max_prob,
        activation_checkpointing=args.activation_checkpointing,
        qk_norm=args.qk_norm,
        activation=args.activation,
        position_embedding_type=args.position_embedding_type,
        norm_type=args.norm_type,
        muon_lr_factor=args.muon_lr_factor,
        muon_momentum=args.muon_momentum,
        save_every=args.save_every,
        wandb=args.wandb,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_name=args.wandb_name,
        wandb_tags=[tag for tag in args.wandb_tags.split(",") if tag],
        wandb_mode=args.wandb_mode,
        context_target_mode=args.context_target_mode,
        context_oracle_fraction=args.context_oracle_fraction,
        context_oracle_max_samples=args.context_oracle_max_samples,
        context_oracle_horizon=args.context_oracle_horizon,
        context_oracle_chunk_size=args.context_oracle_chunk_size,
        context_oracle_replay_capacity=args.context_oracle_replay_capacity,
        context_oracle_replay_batch_size=args.context_oracle_replay_batch_size,
        context_oracle_replay_refresh_every=args.context_oracle_replay_refresh_every,
        context_oracle_replay_weight=args.context_oracle_replay_weight,
        aux_loss_fraction=args.aux_loss_fraction,
        aux_loss_max_samples=args.aux_loss_max_samples,
        rollout_row_chunk_size=args.rollout_row_chunk_size,
        detach_aux_backbone=args.detach_aux_backbone,
        aux_warmup_steps=args.aux_warmup_steps,
        init_from_checkpoint=args.init_from_checkpoint,
        freeze_backbone=args.freeze_backbone,
        backbone_lr_factor=args.backbone_lr_factor,
        lambda_exit=args.lambda_exit,
        lambda_self=args.lambda_self,
        lambda_spec=args.lambda_spec,
        lambda_state=args.lambda_state,
        lambda_ov=args.lambda_ov,
        lambda_utility=args.lambda_utility,
        lambda_vert=args.lambda_vert,
        lambda_pkt=args.lambda_pkt,
        lambda_mtp=args.lambda_mtp,
    )


def get_lr(step: int, args: TrainEHATArgs) -> float:
    if args.warmup_iters > 0 and step < args.warmup_iters:
        return args.learning_rate * (step + 1) / args.warmup_iters
    plateau_end = args.num_iterations - args.warmdown_iters
    if step < plateau_end:
        return args.learning_rate
    if args.warmdown_iters <= 0:
        return args.learning_rate
    ratio = max(0.0, (args.num_iterations - step) / args.warmdown_iters)
    return args.learning_rate * ratio


def build_backbone_and_ehat(args: TrainEHATArgs) -> tuple[BucketedGPT, EHATModel]:
    ablation = get_ablation_spec(args.ablation)
    if args.init_from_hf:
        if args.bucket_exits:
            bucket_exits = args.bucket_exits
        elif args.init_from_hf == "gpt2":
            bucket_exits = (4, 8, 12)
        elif "medium" in args.init_from_hf:
            bucket_exits = (8, 17, 24)
        else:
            raise ValueError("Pass --bucket-exits when loading an unknown HF model")
        backbone = BucketedGPT.from_pretrained_hf(
            args.init_from_hf,
            bucket_exits=bucket_exits,
            stochastic_depth_max_prob=args.stochastic_depth_max_prob,
            activation_checkpointing=args.activation_checkpointing,
        )
        if args.sequence_length > backbone.config.block_size:
            raise ValueError(
                f"sequence_length {args.sequence_length} exceeds pretrained block size "
                f"{backbone.config.block_size}"
            )
        backbone.config.block_size = args.sequence_length
    else:
        overrides = {
            "block_size": args.sequence_length,
            "bucket_exits": args.bucket_exits or (),
            "stochastic_depth_max_prob": args.stochastic_depth_max_prob,
            "activation_checkpointing": args.activation_checkpointing,
        }
        if args.qk_norm is not None:
            overrides["qk_norm"] = args.qk_norm
        if args.activation is not None:
            overrides["activation"] = args.activation
        if args.position_embedding_type is not None:
            overrides["position_embedding_type"] = args.position_embedding_type
        if args.norm_type is not None:
            overrides["norm_type"] = args.norm_type
        backbone_cfg = BucketedGPTConfig.from_name(args.backbone_model, **overrides)
        if not backbone_cfg.bucket_exits:
            backbone_cfg.bucket_exits = default_bucket_exits(backbone_cfg.n_layer)
        backbone = BucketedGPT(backbone_cfg)

    bucket_exits = backbone.bucket_exits or default_bucket_exits(backbone.config.n_layer)
    if not backbone.bucket_exits:
        backbone.config.bucket_exits = bucket_exits
    draft_buckets = args.draft_buckets or bucket_exits[:-1]
    if not ablation.utility_based_bucket_choice:
        middle = bucket_exits[-2]
        draft_buckets = (middle,)
    ehat_cfg = EHATModelConfig(
        bucket_exits=bucket_exits,
        draft_buckets=draft_buckets,
        latent_dim=args.latent_dim or backbone.config.n_embd,
        packet_dim=args.packet_dim,
        max_horizon=max(args.max_horizon, args.mtp_horizon if ablation.enable_mtp_baseline else args.max_horizon),
        context_horizon=args.context_horizon,
        event_dim=args.event_dim,
        event_time_dim=args.event_time_dim,
        event_threshold=args.event_threshold,
        mtp_horizon=args.mtp_horizon if ablation.enable_mtp_baseline else 0,
    )
    return backbone, EHATModel(backbone, ehat_cfg)


def build_aux_selection(
    targets: torch.Tensor,
    args: TrainEHATArgs,
    ablation,
) -> Optional[AuxTokenSelection]:
    if not (ablation.enable_stage_a or ablation.enable_stage_b) or ablation.enable_stage_c:
        return None
    if args.aux_loss_fraction >= 1.0 and args.aux_loss_max_samples == 0:
        return None
    batch_indices, positions = sample_context_positions(
        targets,
        sample_fraction=args.aux_loss_fraction,
        max_samples=args.aux_loss_max_samples,
    )
    if batch_indices.numel() == 0:
        return None
    return AuxTokenSelection(batch_indices=batch_indices, positions=positions)


def main() -> None:
    args = get_args()
    ablation = get_ablation_spec(args.ablation)
    loss_overrides = {}
    for lname in ["exit", "self", "spec", "state", "ov", "utility", "vert", "pkt", "mtp"]:
        val = getattr(args, f"lambda_{lname}", None)
        if val is not None:
            loss_overrides[f"lambda_{lname}"] = val
    loss_cfg = EHATLossConfig(
        context_target_mode=args.context_target_mode,
        context_oracle_fraction=args.context_oracle_fraction,
        context_oracle_max_samples=args.context_oracle_max_samples,
        context_oracle_horizon=args.context_oracle_horizon,
        context_oracle_chunk_size=args.context_oracle_chunk_size,
        rollout_row_chunk_size=args.rollout_row_chunk_size,
        detach_aux_backbone=args.detach_aux_backbone,
        aux_warmup_steps=args.aux_warmup_steps,
        **loss_overrides,
    )
    device, rank, world_size, master_process = setup_distributed()
    try:
        def amp_context():
            if device.type == "cuda":
                return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if device.type == "cpu":
                return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
            return nullcontext()

        backbone, model = build_backbone_and_ehat(args)

        # Load backbone weights from a pretrained checkpoint
        if args.init_from_checkpoint:
            ckpt = torch.load(args.init_from_checkpoint, map_location="cpu", weights_only=False)
            ckpt_state = ckpt["model"]
            # Strip _orig_mod. prefix from compiled model checkpoints
            cleaned = {}
            for k, v in ckpt_state.items():
                clean_key = k.replace("_orig_mod.", "")
                cleaned[clean_key] = v
            # Filter out keys with shape mismatches before loading
            current_state = model.state_dict()
            filtered = {}
            skipped = []
            for k, v in cleaned.items():
                if k in current_state and current_state[k].shape != v.shape:
                    skipped.append(k)
                else:
                    filtered[k] = v
            missing, unexpected = model.load_state_dict(filtered, strict=False)
            loaded_count = len(filtered) - len(unexpected)
            if master_process:
                print(f"Loaded {loaded_count}/{len(cleaned)} params from {args.init_from_checkpoint}")
                if skipped:
                    print(f"  Skipped {len(skipped)} shape-mismatched keys: {skipped[:5]}")
                if missing:
                    print(f"  Missing keys ({len(missing)}): {missing[:5]}...")
                if unexpected:
                    print(f"  Unexpected keys ({len(unexpected)}): {unexpected[:5]}...")

        # Freeze backbone parameters if requested
        if args.freeze_backbone:
            for name, param in model.named_parameters():
                if name.startswith("backbone."):
                    param.requires_grad = False
            if master_process:
                trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                total = sum(p.numel() for p in model.parameters())
                print(f"Frozen backbone. Trainable: {trainable:,} / {total:,} params")

        model.configure_runtime(ablation)
        model = model.to(device)
        if args.compile_model and hasattr(torch, "compile"):
            model = torch.compile(model)

        ddp_model = DDP(model, device_ids=[device.index], find_unused_parameters=True) if torch.distributed.is_initialized() else model
        if isinstance(ddp_model, DDP):
            ddp_model._set_static_graph()
        raw_model = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model

        if args.total_batch_size % (args.device_batch_size * world_size) != 0:
            raise ValueError("total_batch_size must divide by device_batch_size * world_size")
        grad_accum_steps = args.total_batch_size // (args.device_batch_size * world_size)

        optimizers = build_optimizers(
            raw_model,
            optimizer_name=args.optimizer,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            muon_lr_factor=args.muon_lr_factor,
            muon_momentum=args.muon_momentum,
            backbone_lr_factor=args.backbone_lr_factor,
        )
        context_replay = None
        if (
            ablation.enable_context_head
            and args.context_oracle_replay_capacity > 0
            and args.context_oracle_replay_batch_size > 0
        ):
            context_replay = ContextOracleReplayBuffer(
                buckets=tuple(lower for lower, _ in raw_model.vertical_pairs),
                feature_dim=raw_model.feature_dim,
                capacity=args.context_oracle_replay_capacity,
                pin_memory=device.type == "cuda",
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
        wandb_logger = WandbLogger(
            enabled=args.wandb and master_process and args.wandb_mode != "disabled",
            config={
                "args": asdict(args),
                "ablation": asdict(ablation),
                "loss": asdict(loss_cfg),
                "bucket_exits": raw_model.bucket_exits,
                "draft_buckets": raw_model.draft_buckets,
            },
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_name or run_id,
            tags=args.wandb_tags,
            mode=args.wandb_mode,
        )

        timings = []
        for step in range(args.num_iterations + 1):
            last_step = step == args.num_iterations
            should_validate = last_step or (
                args.val_loss_every > 0 and step % args.val_loss_every == 0
            )

            teacher_force_ratio = linear_anneal(
                step,
                args.num_iterations + 1,
                args.teacher_force_start,
                args.teacher_force_end,
            )

            if should_validate and args.val_max_steps > 0:
                ddp_model.eval()
                val_loader.reset()
                val_metrics = {}
                val_total = torch.zeros((), device=device)
                with torch.no_grad():
                    for _ in range(args.val_max_steps):
                        x_val, y_val = val_loader.next_batch(device)
                        aux_selection = build_aux_selection(y_val, args, ablation)
                        with amp_context():
                            outputs = ddp_model(
                                x_val,
                                y_val,
                                teacher_force_ratio=teacher_force_ratio,
                                stochastic_depth=False,
                                aux_selection=aux_selection,
                            )
                            loss, metrics = compute_ehat_losses(
                                raw_model,
                                outputs,
                                x_val,
                                y_val,
                                ablation,
                                loss_cfg,
                                collect_metrics=master_process,
                            )
                        if master_process and aux_selection is not None:
                            val_metrics["aux_tokens"] = val_metrics.get("aux_tokens", 0.0) + float(aux_selection.num_tokens)
                        val_total += loss.detach()
                        for key, value in metrics.items():
                            val_metrics[key] = val_metrics.get(key, 0.0) + float(value)
                val_total = maybe_average(val_total / args.val_max_steps)
                for key in list(val_metrics):
                    val_metrics[key] /= args.val_max_steps
                val_lm_str = f" | val lm {val_metrics.get('loss_lm', 0.0):.4f}" if 'loss_lm' in val_metrics else ""
                print0(f"step {step:5d} | val loss {val_total.item():.4f}{val_lm_str}")
                if master_process:
                    wandb_logger.log(
                        {"val/loss": val_total.item(), **{f"val/{k}": v for k, v in val_metrics.items()}},
                        step=step,
                    )
                ddp_model.train()

            if last_step:
                break

            t0 = time.time()
            ddp_model.train()
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)

            train_metrics_accum = {}
            train_loss_value = torch.zeros((), device=device)
            for micro_step in range(grad_accum_steps):
                x, y = train_loader.next_batch(device)
                aux_selection = build_aux_selection(y, args, ablation)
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
                            teacher_force_ratio=teacher_force_ratio,
                            stochastic_depth=ablation.enable_depth_dropout,
                            aux_selection=aux_selection,
                            detach_aux_backbone=args.detach_aux_backbone,
                        )
                        loss, train_metrics = compute_ehat_losses(
                            raw_model,
                            outputs,
                            x,
                            y,
                            ablation,
                            loss_cfg,
                            collect_metrics=master_process,
                            step=step,
                        )
                        if context_replay is not None:
                            replay_loss, replay_metrics = compute_context_replay_loss(
                                raw_model,
                                context_replay,
                                batch_size=args.context_oracle_replay_batch_size,
                                device=device,
                            )
                            if replay_loss is not None:
                                loss = loss + (
                                    loss_cfg.lambda_res
                                    * args.context_oracle_replay_weight
                                    * replay_loss
                                )
                            if master_process:
                                train_metrics.update(replay_metrics)
                        if master_process and aux_selection is not None:
                            train_metrics["aux_tokens"] = float(aux_selection.num_tokens)
                        train_loss_value = train_loss_value + loss.detach()
                        scaled_loss = loss / grad_accum_steps
                    scaled_loss.backward()
                    if (
                        context_replay is not None
                        and args.context_oracle_replay_refresh_every > 0
                        and micro_step == grad_accum_steps - 1
                        and (step + 1) % args.context_oracle_replay_refresh_every == 0
                    ):
                        with amp_context():
                            replay_refresh_metrics = refresh_context_oracle_replay(
                                raw_model,
                                outputs,
                                x,
                                y,
                                context_replay,
                                sample_fraction=args.context_oracle_fraction,
                                max_samples=args.context_oracle_max_samples,
                                horizon=args.context_oracle_horizon,
                                gamma=loss_cfg.context_gamma,
                                chunk_size=args.context_oracle_chunk_size,
                            )
                        if master_process:
                            train_metrics_accum.update(
                                {
                                    key: train_metrics_accum.get(key, 0.0) + value
                                    for key, value in replay_refresh_metrics.items()
                                }
                            )
                for key, value in train_metrics.items():
                    train_metrics_accum[key] = train_metrics_accum.get(key, 0.0) + float(value)

            lr = get_lr(step, args)
            apply_lr(
                optimizers,
                base_lr=lr,
                optimizer_name=args.optimizer,
                muon_lr_factor=args.muon_lr_factor,
                muon_momentum=args.muon_momentum,
                backbone_lr_factor=args.backbone_lr_factor,
            )
            for optimizer in optimizers:
                optimizer.step()

            if master_process and args.save_every > 0 and (step + 1) % args.save_every == 0:
                save_checkpoint(
                    f"{checkpoint_prefix}_step{step + 1:06d}.pt",
                    raw_model,
                    optimizers,
                    step + 1,
                    metadata={"args": asdict(args), "ablation": asdict(ablation), "loss": asdict(loss_cfg)},
                )

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = time.time() - t0
            timings.append(dt)
            tokens_per_second = (
                args.device_batch_size * args.sequence_length * world_size * grad_accum_steps
            ) / dt
            reduced_loss = maybe_average(train_loss_value / grad_accum_steps)
            train_metrics_accum = {
                k: v / grad_accum_steps for k, v in train_metrics_accum.items()
            }
            print0(
                f"step {step + 1:5d} | train loss {reduced_loss.item():.4f} "
                f"| lr {lr:.2e} | tf {teacher_force_ratio:.2f} | {dt * 1000:.2f} ms | {tokens_per_second:.0f} tok/s"
            )
            if master_process:
                wandb_logger.log(
                    {
                        "train/loss": reduced_loss.item(),
                        "train/lr": lr,
                        "train/teacher_force_ratio": teacher_force_ratio,
                        "train/tokens_per_second": tokens_per_second,
                        **{f"train/{k}": v for k, v in train_metrics_accum.items()},
                    },
                    step=step + 1,
                )

        if master_process:
            save_checkpoint(
                f"{checkpoint_prefix}_final.pt",
                raw_model,
                optimizers,
                args.num_iterations,
                metadata={"args": asdict(args), "ablation": asdict(ablation), "loss": asdict(loss_cfg)},
            )
            if timings:
                print0(f"final avg step time: {1000 * sum(timings) / len(timings):.2f} ms")
        wandb_logger.finish()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
