from __future__ import annotations

import argparse
import json
import os
import uuid
from dataclasses import asdict, dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from src.eval import compute_context_oracle_at_positions, sample_context_positions
from src.models import BucketedGPT, BucketedGPTConfig
from src.train.common import DistributedDataLoader, WandbLogger


def parse_csv_ints(raw: str) -> tuple[int, ...]:
    if not raw:
        return ()
    return tuple(int(part) for part in raw.split(",") if part.strip())


def default_bucket_exits(n_layer: int) -> tuple[int, ...]:
    a = max(1, round(0.3 * n_layer))
    b = max(a + 1, round(0.7 * n_layer))
    return tuple(sorted({a, b, n_layer}))


def _token_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits.flatten(0, 1),
        targets.reshape(-1),
        reduction="none",
        ignore_index=-1,
    ).view_as(targets)


def compute_rollout_acceptance(
    rollout_logits: list[torch.Tensor],
    final_logits: torch.Tensor,
) -> torch.Tensor:
    if not rollout_logits:
        return final_logits.new_zeros(final_logits.shape[:2], dtype=torch.float32)
    final_argmax = final_logits.argmax(dim=-1)
    accepted = final_argmax.new_zeros(final_argmax.shape, dtype=torch.float32)
    alive = final_argmax.new_ones(final_argmax.shape, dtype=torch.float32)
    for step_idx, logits in enumerate(rollout_logits):
        compare = (
            logits.argmax(dim=-1)
            == final_argmax[:, step_idx : step_idx + logits.size(1)]
        ).float()
        current = alive[:, : logits.size(1)] * compare
        accepted[:, : logits.size(1)] += current
        alive[:, : logits.size(1)] = current
    return accepted


class LatentAdvanceProbe(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return latent + self.net(latent)


@dataclass
class Stage0Args:
    train_bin: str
    val_bin: str
    backbone_model: str
    checkpoint: str
    init_from_hf: str
    output_dir: str
    sequence_length: int
    device_batch_size: int
    bucket_exits: tuple[int, ...]
    qk_norm: Optional[bool]
    activation: Optional[str]
    position_embedding_type: Optional[str]
    norm_type: Optional[str]
    stochastic_depth_max_prob: float
    self_batches: int
    probe_train_steps: int
    probe_eval_batches: int
    probe_hidden_dim: int
    probe_lr: float
    oracle_batches: int
    oracle_horizon: int
    oracle_gamma: float
    oracle_max_samples: int
    oracle_chunk_size: int
    draft_horizons: tuple[int, ...]
    wandb: bool
    wandb_project: str
    wandb_entity: str
    wandb_name: str
    wandb_tags: list[str]
    wandb_mode: str


def get_args() -> Stage0Args:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-bin", default="data/fineweb10B/fineweb_train_*.bin")
    parser.add_argument("--val-bin", default="data/fineweb10B/fineweb_val_*.bin")
    parser.add_argument("--backbone-model", default="modern-125m")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--init-from-hf", default="")
    parser.add_argument("--output-dir", default="logs/stage0")
    parser.add_argument("--sequence-length", type=int, default=1024)
    parser.add_argument("--device-batch-size", type=int, default=4)
    parser.add_argument("--bucket-exits", default="")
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
    parser.add_argument("--stochastic-depth-max-prob", type=float, default=0.0)
    parser.add_argument("--self-batches", type=int, default=8)
    parser.add_argument("--probe-train-steps", type=int, default=200)
    parser.add_argument("--probe-eval-batches", type=int, default=8)
    parser.add_argument("--probe-hidden-dim", type=int, default=1024)
    parser.add_argument("--probe-lr", type=float, default=1e-3)
    parser.add_argument("--oracle-batches", type=int, default=4)
    parser.add_argument("--oracle-horizon", type=int, default=8)
    parser.add_argument("--oracle-gamma", type=float, default=1.0)
    parser.add_argument("--oracle-max-samples", type=int, default=256)
    parser.add_argument("--oracle-chunk-size", type=int, default=16)
    parser.add_argument("--draft-horizons", default="1,2,4")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="ehat")
    parser.add_argument("--wandb-entity", default="")
    parser.add_argument("--wandb-name", default="")
    parser.add_argument("--wandb-tags", default="")
    parser.add_argument(
        "--wandb-mode",
        choices=["online", "offline", "disabled"],
        default="online",
    )
    args = parser.parse_args()
    return Stage0Args(
        train_bin=args.train_bin,
        val_bin=args.val_bin,
        backbone_model=args.backbone_model,
        checkpoint=args.checkpoint,
        init_from_hf=args.init_from_hf,
        output_dir=args.output_dir,
        sequence_length=args.sequence_length,
        device_batch_size=args.device_batch_size,
        bucket_exits=parse_csv_ints(args.bucket_exits),
        qk_norm=args.qk_norm,
        activation=args.activation,
        position_embedding_type=args.position_embedding_type,
        norm_type=args.norm_type,
        stochastic_depth_max_prob=args.stochastic_depth_max_prob,
        self_batches=args.self_batches,
        probe_train_steps=args.probe_train_steps,
        probe_eval_batches=args.probe_eval_batches,
        probe_hidden_dim=args.probe_hidden_dim,
        probe_lr=args.probe_lr,
        oracle_batches=args.oracle_batches,
        oracle_horizon=args.oracle_horizon,
        oracle_gamma=args.oracle_gamma,
        oracle_max_samples=args.oracle_max_samples,
        oracle_chunk_size=args.oracle_chunk_size,
        draft_horizons=parse_csv_ints(args.draft_horizons),
        wandb=args.wandb,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_name=args.wandb_name,
        wandb_tags=[tag for tag in args.wandb_tags.split(",") if tag],
        wandb_mode=args.wandb_mode,
    )


def _checkpoint_args(checkpoint: dict) -> dict:
    metadata = checkpoint.get("metadata", {})
    args = metadata.get("args", {})
    return args if isinstance(args, dict) else {}


def _build_backbone_from_args(args: Stage0Args) -> BucketedGPT:
    checkpoint_args = {}
    checkpoint_state = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        checkpoint_args = _checkpoint_args(checkpoint)
        checkpoint_state = checkpoint.get("model", checkpoint)

    model_name = (
        checkpoint_args.get("backbone_model")
        or checkpoint_args.get("model")
        or args.backbone_model
    )
    bucket_exits = args.bucket_exits or tuple(checkpoint_args.get("bucket_exits") or ())

    if args.init_from_hf:
        if not bucket_exits:
            if args.init_from_hf == "gpt2":
                bucket_exits = (4, 8, 12)
            else:
                raise ValueError("Pass --bucket-exits when loading an HF model without a default bucket split")
        backbone = BucketedGPT.from_pretrained_hf(
            args.init_from_hf,
            bucket_exits=bucket_exits,
            stochastic_depth_max_prob=args.stochastic_depth_max_prob,
        )
    else:
        overrides = {
            "block_size": args.sequence_length,
            "bucket_exits": bucket_exits,
            "stochastic_depth_max_prob": args.stochastic_depth_max_prob,
        }
        qk_norm = args.qk_norm
        if qk_norm is None and "qk_norm" in checkpoint_args:
            qk_norm = checkpoint_args["qk_norm"]
        activation = args.activation or checkpoint_args.get("activation")
        position_embedding_type = (
            args.position_embedding_type
            or checkpoint_args.get("position_embedding_type")
        )
        norm_type = args.norm_type or checkpoint_args.get("norm_type")
        if qk_norm is not None:
            overrides["qk_norm"] = qk_norm
        if activation is not None:
            overrides["activation"] = activation
        if position_embedding_type is not None:
            overrides["position_embedding_type"] = position_embedding_type
        if norm_type is not None:
            overrides["norm_type"] = norm_type
        backbone_cfg = BucketedGPTConfig.from_name(model_name, **overrides)
        if not backbone_cfg.bucket_exits:
            backbone_cfg.bucket_exits = default_bucket_exits(backbone_cfg.n_layer)
        backbone = BucketedGPT(backbone_cfg)

    if args.sequence_length > backbone.config.block_size:
        raise ValueError(
            f"sequence_length {args.sequence_length} exceeds model block size {backbone.config.block_size}"
        )
    backbone.config.block_size = args.sequence_length

    if checkpoint_state is not None:
        if any(key.startswith("backbone.") for key in checkpoint_state):
            checkpoint_state = {
                key[len("backbone.") :]: value
                for key, value in checkpoint_state.items()
                if key.startswith("backbone.")
            }
        backbone.load_state_dict(checkpoint_state, strict=True)
    return backbone


def compute_self_settling(
    backbone: BucketedGPT,
    loader: DistributedDataLoader,
    device: torch.device,
    num_batches: int,
) -> tuple[dict[int, torch.Tensor], dict[str, dict[str, float]]]:
    per_bucket: dict[int, list[torch.Tensor]] = {bucket: [] for bucket in backbone.bucket_exits}
    with torch.no_grad():
        loader.reset()
        for _ in range(num_batches):
            x, y = loader.next_batch(device)
            out = backbone(
                x,
                y,
                return_logits=True,
                return_bucket_hiddens=False,
                return_exit_logits=True,
                stochastic_depth=False,
            )
            full_ce = _token_ce(out.logits, y).float()
            valid = y.ne(-1)
            for bucket in backbone.bucket_exits:
                delta = (_token_ce(out.exit_logits[bucket], y).float() - full_ce)[valid]
                per_bucket[bucket].append(delta.cpu())

    summary: dict[str, dict[str, float]] = {}
    merged: dict[int, torch.Tensor] = {}
    for bucket, chunks in per_bucket.items():
        values = torch.cat(chunks, dim=0) if chunks else torch.empty(0)
        merged[bucket] = values
        if values.numel() == 0:
            summary[str(bucket)] = {}
            continue
        summary[str(bucket)] = {
            "mean": float(values.mean()),
            "median": float(values.median()),
            "good_enough_0.05": float((values <= 0.05).float().mean()),
            "good_enough_0.1": float((values <= 0.1).float().mean()),
            "good_enough_0.2": float((values <= 0.2).float().mean()),
            "negative_frac": float((values < 0.0).float().mean()),
        }
    return merged, summary


def train_probe_for_bucket(
    backbone: BucketedGPT,
    bucket: int,
    loader: DistributedDataLoader,
    device: torch.device,
    *,
    steps: int,
    hidden_dim: int,
    learning_rate: float,
) -> tuple[LatentAdvanceProbe, list[float]]:
    probe = LatentAdvanceProbe(backbone.config.n_embd, hidden_dim).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=learning_rate, weight_decay=0.0)
    history: list[float] = []
    probe.train()
    loader.reset()
    for _ in range(steps):
        x, _ = loader.next_batch(device)
        with torch.no_grad():
            out = backbone(
                x,
                None,
                return_logits=False,
                return_bucket_hiddens=True,
                return_exit_logits=False,
                stochastic_depth=False,
            )
            latent = out.exit_hidden_states[bucket].detach()
        if latent.size(1) < 2:
            continue
        pred = probe(latent[:, :-1])
        target = latent[:, 1:]
        loss = F.mse_loss(pred, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    probe.eval()
    return probe, history


def evaluate_probe_and_bucket_sweep(
    backbone: BucketedGPT,
    bucket: int,
    probe: LatentAdvanceProbe,
    loader: DistributedDataLoader,
    device: torch.device,
    *,
    num_batches: int,
    horizons: tuple[int, ...],
) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    max_horizon = max(horizons) if horizons else 1
    metrics: dict[str, float] = {
        "state_cosine": 0.0,
        "accepted_prefix_mean": 0.0,
    }
    counts: dict[str, float] = {
        "state_cosine": 0.0,
        "accepted_prefix_mean": 0.0,
    }
    for horizon in horizons:
        metrics[f"token_acc_h{horizon}"] = 0.0
        metrics[f"greedy_agreement_h{horizon}"] = 0.0
        counts[f"token_acc_h{horizon}"] = 0.0
        counts[f"greedy_agreement_h{horizon}"] = 0.0

    acceptance_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        loader.reset()
        for _ in range(num_batches):
            x, y = loader.next_batch(device)
            out = backbone(
                x,
                y,
                return_logits=True,
                return_bucket_hiddens=True,
                return_exit_logits=True,
                stochastic_depth=False,
            )
            latent = out.exit_hidden_states[bucket]
            rollout_logits = [out.exit_logits[bucket]]
            if latent.size(1) > 1:
                pred_next = probe(latent[:, :-1])
                target_next = latent[:, 1:]
                cosine = F.cosine_similarity(
                    pred_next.float(),
                    target_next.float(),
                    dim=-1,
                )
                metrics["state_cosine"] += float(cosine.sum())
                counts["state_cosine"] += float(cosine.numel())
                rollout_logits.append(backbone.project_exit_logits(pred_next))
                latent_step = pred_next
                for _step in range(2, max_horizon):
                    if latent_step.size(1) <= 1:
                        break
                    latent_step = probe(latent_step[:, :-1])
                    rollout_logits.append(backbone.project_exit_logits(latent_step))

            acceptance = compute_rollout_acceptance(
                rollout_logits[:max_horizon],
                out.logits,
            )
            acceptance_chunks.append(acceptance.cpu())
            metrics["accepted_prefix_mean"] += float(acceptance.sum())
            counts["accepted_prefix_mean"] += float(acceptance.numel())

            final_argmax = out.logits.argmax(dim=-1)
            for horizon in horizons:
                step_idx = horizon - 1
                if step_idx >= len(rollout_logits):
                    continue
                logits = rollout_logits[step_idx]
                target = y[:, step_idx : step_idx + logits.size(1)]
                valid = target.ne(-1)
                if valid.any():
                    correct = logits.argmax(dim=-1).eq(target) & valid
                    metrics[f"token_acc_h{horizon}"] += float(correct.sum())
                    counts[f"token_acc_h{horizon}"] += float(valid.sum())
                agreement_target = final_argmax[:, step_idx : step_idx + logits.size(1)]
                agreement = logits.argmax(dim=-1).eq(agreement_target)
                metrics[f"greedy_agreement_h{horizon}"] += float(agreement.sum())
                counts[f"greedy_agreement_h{horizon}"] += float(agreement.numel())

    summary = {
        key: (metrics[key] / counts[key] if counts[key] > 0 else 0.0)
        for key in metrics
    }
    raw = {
        "accepted_prefix": torch.cat(acceptance_chunks, dim=0)
        if acceptance_chunks
        else torch.empty(0)
    }
    return summary, raw


def compute_context_oracle_summary(
    backbone: BucketedGPT,
    loader: DistributedDataLoader,
    device: torch.device,
    *,
    num_batches: int,
    max_samples: int,
    horizon: int,
    gamma: float,
    chunk_size: int,
) -> tuple[dict[int, dict[str, torch.Tensor]], dict[str, dict[str, float]]]:
    scatter_data: dict[int, dict[str, list[torch.Tensor]]] = {
        bucket: {"delta_self": [], "delta_ctx": []}
        for bucket in backbone.bucket_exits[:-1]
    }
    with torch.no_grad():
        loader.reset()
        for _ in range(num_batches):
            x, y = loader.next_batch(device)
            out = backbone(
                x,
                y,
                return_logits=True,
                return_bucket_hiddens=True,
                return_exit_logits=True,
                stochastic_depth=False,
            )
            full_ce = _token_ce(out.logits, y).float()
            for bucket in backbone.bucket_exits[:-1]:
                batch_idx, positions = sample_context_positions(
                    y,
                    sample_fraction=1.0,
                    max_samples=max_samples,
                )
                if batch_idx.numel() == 0:
                    continue
                delta_ctx = compute_context_oracle_at_positions(
                    backbone,
                    x,
                    y,
                    out,
                    bucket=bucket,
                    batch_indices=batch_idx,
                    positions=positions,
                    horizon=horizon,
                    gamma=gamma,
                    chunk_size=chunk_size,
                )
                delta_self = (
                    _token_ce(out.exit_logits[bucket], y).float() - full_ce
                )[batch_idx, positions]
                scatter_data[bucket]["delta_self"].append(delta_self.cpu())
                scatter_data[bucket]["delta_ctx"].append(delta_ctx.cpu())

    merged: dict[int, dict[str, torch.Tensor]] = {}
    summary: dict[str, dict[str, float]] = {}
    for bucket, values in scatter_data.items():
        delta_self = torch.cat(values["delta_self"], dim=0) if values["delta_self"] else torch.empty(0)
        delta_ctx = torch.cat(values["delta_ctx"], dim=0) if values["delta_ctx"] else torch.empty(0)
        merged[bucket] = {
            "delta_self": delta_self,
            "delta_ctx": delta_ctx,
        }
        if delta_ctx.numel() == 0:
            summary[str(bucket)] = {}
            continue
        if delta_ctx.numel() >= 2:
            corr = torch.corrcoef(
                torch.stack([delta_self.float(), delta_ctx.float()], dim=0)
            )[0, 1]
        else:
            corr = delta_ctx.new_tensor(0.0)
        summary[str(bucket)] = {
            "delta_ctx_mean": float(delta_ctx.mean()),
            "delta_ctx_positive_frac": float((delta_ctx > 0.0).float().mean()),
            "lowself_highctx_tau0.05": float(
                ((delta_self <= 0.05) & (delta_ctx > 0.05)).float().mean()
            ),
            "lowself_highctx_tau0.1": float(
                ((delta_self <= 0.1) & (delta_ctx > 0.1)).float().mean()
            ),
            "corr_self_ctx": float(corr) if torch.isfinite(corr) else 0.0,
            "num_samples": float(delta_ctx.numel()),
        }
    return merged, summary


def flatten_for_wandb(prefix: str, data: dict) -> dict[str, float]:
    flat: dict[str, float] = {}
    for key, value in data.items():
        if isinstance(value, dict):
            flat.update(flatten_for_wandb(f"{prefix}/{key}", value))
        elif isinstance(value, (int, float)):
            flat[f"{prefix}/{key}"] = float(value)
    return flat


def main() -> None:
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    backbone = _build_backbone_from_args(args).to(device)
    backbone.eval()

    train_loader = DistributedDataLoader(
        args.train_bin,
        args.device_batch_size,
        args.sequence_length,
        0,
        1,
    )
    val_loader = DistributedDataLoader(
        args.val_bin,
        args.device_batch_size,
        args.sequence_length,
        0,
        1,
    )

    run_name = args.wandb_name or f"stage0-{uuid.uuid4().hex[:8]}"
    wandb_logger = WandbLogger(
        enabled=args.wandb and args.wandb_mode != "disabled",
        config={"args": asdict(args), "bucket_exits": backbone.bucket_exits},
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=run_name,
        tags=args.wandb_tags,
        mode=args.wandb_mode,
    )

    print("running self-settling diagnostics")
    self_raw, self_summary = compute_self_settling(
        backbone,
        val_loader,
        device,
        num_batches=args.self_batches,
    )

    probe_summaries: dict[str, dict[str, float]] = {}
    bucket_sweep_raw: dict[int, dict[str, torch.Tensor]] = {}
    probe_train_history: dict[int, list[float]] = {}
    for bucket in backbone.bucket_exits[:-1]:
        print(f"training rollability probe for bucket {bucket}")
        probe, history = train_probe_for_bucket(
            backbone,
            bucket,
            train_loader,
            device,
            steps=args.probe_train_steps,
            hidden_dim=args.probe_hidden_dim,
            learning_rate=args.probe_lr,
        )
        probe_train_history[bucket] = history
        summary, raw = evaluate_probe_and_bucket_sweep(
            backbone,
            bucket,
            probe,
            val_loader,
            device,
            num_batches=args.probe_eval_batches,
            horizons=args.draft_horizons,
        )
        probe_summaries[str(bucket)] = summary
        bucket_sweep_raw[bucket] = raw

    print("running exact freeze-after-bucket oracle")
    context_raw, context_summary = compute_context_oracle_summary(
        backbone,
        val_loader,
        device,
        num_batches=args.oracle_batches,
        max_samples=args.oracle_max_samples,
        horizon=args.oracle_horizon,
        gamma=args.oracle_gamma,
        chunk_size=args.oracle_chunk_size,
    )

    summary = {
        "model": {
            "backbone_model": args.backbone_model,
            "init_from_hf": args.init_from_hf,
            "checkpoint": args.checkpoint,
            "bucket_exits": list(backbone.bucket_exits),
        },
        "self_settling": self_summary,
        "rollability_and_bucket_sweep": probe_summaries,
        "context_oracle": context_summary,
    }

    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    torch.save(self_raw, os.path.join(args.output_dir, "self_settling.pt"))
    torch.save(
        {
            "history": probe_train_history,
            "accepted_prefix": bucket_sweep_raw,
        },
        os.path.join(args.output_dir, "rollability_and_bucket_sweep.pt"),
    )
    torch.save(context_raw, os.path.join(args.output_dir, "context_oracle.pt"))

    wandb_logger.log(
        {
            **flatten_for_wandb("stage0/self", self_summary),
            **flatten_for_wandb("stage0/rollability", probe_summaries),
            **flatten_for_wandb("stage0/context", context_summary),
        },
        step=0,
    )
    wandb_logger.finish()

    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"saved diagnostics to {summary_path}")


if __name__ == "__main__":
    main()
