from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from .bucketed_backbone import BucketedGPT, BucketedTransformerOutput


def _init_identityish(linear: nn.Linear) -> None:
    nn.init.zeros_(linear.bias)
    if linear.weight.shape[0] == linear.weight.shape[1]:
        nn.init.eye_(linear.weight)
    else:
        nn.init.xavier_uniform_(linear.weight)


class IdentityOrLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.linear = None
        if in_dim != out_dim:
            self.linear = nn.Linear(in_dim, out_dim)
            nn.init.xavier_uniform_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.linear is None:
            return x
        return self.linear(x)


class ReadoutHead(nn.Module):
    def __init__(self, latent_dim: int, model_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(latent_dim)
        self.proj = nn.Linear(latent_dim, model_dim)
        _init_identityish(self.proj)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(latent))


class AdvanceAdapter(nn.Module):
    """
    GRU-like latent advance operator with relative-position embeddings.
    """

    def __init__(
        self,
        latent_dim: int,
        token_dim: int,
        relpos_dim: int,
        max_horizon: int,
    ) -> None:
        super().__init__()
        self.latent_norm = nn.LayerNorm(latent_dim)
        self.token_norm = nn.LayerNorm(token_dim)
        self.relpos = nn.Embedding(max_horizon + 2, relpos_dim)
        hidden_dim = latent_dim + token_dim + relpos_dim
        self.z_proj = nn.Linear(hidden_dim, latent_dim)
        self.r_proj = nn.Linear(hidden_dim, latent_dim)
        self.h_proj = nn.Linear(hidden_dim, latent_dim)
        nn.init.zeros_(self.z_proj.bias)
        nn.init.zeros_(self.r_proj.bias)
        nn.init.zeros_(self.h_proj.bias)

    def forward(
        self,
        latent: torch.Tensor,
        token_emb: torch.Tensor,
        relpos_index: int,
    ) -> torch.Tensor:
        relpos_index = min(relpos_index, self.relpos.num_embeddings - 1)
        relpos = self.relpos.weight[relpos_index].view(1, 1, -1).expand(
            latent.size(0),
            latent.size(1),
            -1,
        )
        latent_norm = self.latent_norm(latent)
        token_norm = self.token_norm(token_emb)
        base = torch.cat([latent_norm, token_norm, relpos], dim=-1)
        z = torch.sigmoid(self.z_proj(base))
        r = torch.sigmoid(self.r_proj(base))
        candidate = torch.tanh(
            self.h_proj(
                torch.cat([r * latent_norm, token_norm, relpos], dim=-1)
            )
        )
        return latent + z * (candidate - latent)


class ScalarHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


class VerticalTransport(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.net(latent)


class PacketEncoder(nn.Module):
    def __init__(self, input_dim: int, packet_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, packet_dim),
        )
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class PacketDecoder(nn.Module):
    def __init__(self, packet_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(packet_dim, latent_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, packet: torch.Tensor) -> torch.Tensor:
        return self.proj(packet)


class EventCore(nn.Module):
    def __init__(
        self,
        packet_dim: int,
        event_dim: int,
        time_dim: int,
        latent_dim: int,
        max_gap: int = 512,
    ) -> None:
        super().__init__()
        self.max_gap = max_gap
        self.gap_embed = nn.Embedding(max_gap + 1, time_dim)
        self.gru = nn.GRUCell(packet_dim + time_dim, event_dim)
        self.readout = nn.Linear(event_dim, latent_dim)
        nn.init.zeros_(self.readout.bias)

    def forward(
        self,
        packet_seq: torch.Tensor,
        event_scores: torch.Tensor,
        threshold: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, _ = packet_seq.shape
        hidden = packet_seq.new_zeros(batch, self.gru.hidden_size)
        contexts = []
        event_mask = []
        last_event_idx = torch.zeros(batch, dtype=torch.long, device=packet_seq.device)
        for t in range(seq_len):
            score_t = event_scores[:, t]
            mask_t = score_t > threshold
            gaps = torch.clamp(
                t - last_event_idx,
                min=0,
                max=self.max_gap,
            )
            gap_emb = self.gap_embed(gaps)
            event_in = torch.cat([packet_seq[:, t], gap_emb], dim=-1)
            new_hidden = self.gru(event_in, hidden)
            hidden = torch.where(mask_t[:, None], new_hidden, hidden)
            last_event_idx = torch.where(
                mask_t,
                torch.full_like(last_event_idx, t),
                last_event_idx,
            )
            contexts.append(self.readout(hidden))
            event_mask.append(mask_t)
        return torch.stack(contexts, dim=1), torch.stack(event_mask, dim=1)


class MTPHead(nn.Module):
    def __init__(self, model_dim: int, horizon: int) -> None:
        super().__init__()
        self.horizon = horizon
        self.heads = nn.ModuleList(
            [nn.Linear(model_dim, model_dim) for _ in range(max(horizon - 1, 0))]
        )
        for head in self.heads:
            _init_identityish(head)

    def forward(self, hidden: torch.Tensor) -> list[torch.Tensor]:
        outputs = []
        for head in self.heads:
            outputs.append(head(hidden))
        return outputs


@dataclass
class EHATModelConfig:
    bucket_exits: tuple[int, ...]
    draft_buckets: tuple[int, ...] = ()
    latent_dim: Optional[int] = None
    packet_dim: int = 128
    feature_hidden_dim: int = 256
    max_horizon: int = 4
    context_horizon: int = 8
    event_dim: int = 256
    event_time_dim: int = 32
    event_threshold: float = 0.5
    event_lower_bucket: Optional[int] = None
    mtp_horizon: int = 0

    def __post_init__(self) -> None:
        self.bucket_exits = tuple(sorted(set(self.bucket_exits)))
        if len(self.bucket_exits) < 2:
            raise ValueError("EHATModel requires at least two bucket exits")
        if not self.draft_buckets:
            self.draft_buckets = self.bucket_exits[:-1]
        else:
            self.draft_buckets = tuple(sorted(set(self.draft_buckets)))
        if self.event_lower_bucket is None:
            self.event_lower_bucket = self.bucket_exits[-2]


@dataclass
class RolloutSequence:
    latents: list[torch.Tensor] = field(default_factory=list)
    logits: list[torch.Tensor] = field(default_factory=list)
    batch_indices: list[torch.Tensor] = field(default_factory=list)
    positions: list[torch.Tensor] = field(default_factory=list)
    sample_indices: list[torch.Tensor] = field(default_factory=list)


@dataclass(frozen=True)
class AuxTokenSelection:
    batch_indices: torch.Tensor
    positions: torch.Tensor

    @property
    def num_tokens(self) -> int:
        return int(self.batch_indices.numel())


@dataclass(frozen=True)
class EHATForwardPlan:
    bucket_hidden_layers: tuple[int, ...] = ()
    exit_logit_layers: tuple[int, ...] = ()
    rollout_buckets: tuple[int, ...] = ()
    feature_buckets: tuple[int, ...] = ()
    transport_pairs: tuple[tuple[int, int], ...] = ()
    packet_pairs: tuple[tuple[int, int], ...] = ()
    context_buckets: tuple[int, ...] = ()
    active_draft_buckets: tuple[int, ...] = ()
    compute_self_values: bool = False
    compute_utility_values: bool = False
    compute_event_core: bool = False
    compute_mtp: bool = False
    store_rollout_logits: bool = False

    @property
    def needs_bucket_hiddens(self) -> bool:
        return bool(self.bucket_hidden_layers)

    @property
    def needs_exit_logits(self) -> bool:
        return bool(self.exit_logit_layers)


@dataclass
class EHATForwardOutput:
    backbone: BucketedTransformerOutput
    latents: dict[int, torch.Tensor]
    rollout: dict[int, RolloutSequence]
    aux_selection: Optional[AuxTokenSelection]
    self_values: dict[int, torch.Tensor]
    utility_values: dict[int, torch.Tensor]
    feature_tensors: dict[int, torch.Tensor]
    transport_predictions: dict[tuple[int, int], torch.Tensor]
    packet_codes: dict[tuple[int, int], torch.Tensor]
    packet_residuals: dict[tuple[int, int], torch.Tensor]
    context_values: dict[int, torch.Tensor]
    event_context: Optional[torch.Tensor]
    event_mask: Optional[torch.Tensor]
    event_logits: Optional[torch.Tensor]
    chunk_prediction: Optional[torch.Tensor]
    mtp_hidden_states: list[torch.Tensor]


class EHATModel(nn.Module):
    def __init__(self, backbone: BucketedGPT, config: EHATModelConfig) -> None:
        super().__init__()
        self.backbone = backbone
        self.config = config
        self.latent_dim = config.latent_dim or backbone.config.n_embd
        self.model_dim = backbone.config.n_embd
        self.bucket_exits = config.bucket_exits
        self.draft_buckets = config.draft_buckets
        self.vertical_pairs = list(zip(self.bucket_exits[:-1], self.bucket_exits[1:]))

        self.projectors = nn.ModuleDict()
        self.readouts = nn.ModuleDict()
        self.advance_adapters = nn.ModuleDict()
        self.self_heads = nn.ModuleDict()
        self.utility_heads = nn.ModuleDict()
        self.vertical_transports = nn.ModuleDict()
        self.packet_encoders = nn.ModuleDict()
        self.packet_decoders = nn.ModuleDict()
        self.context_heads = nn.ModuleDict()

        feature_dim = self.latent_dim + 4
        self.feature_dim = feature_dim

        for bucket in self.bucket_exits:
            key = str(bucket)
            self.projectors[key] = IdentityOrLinear(self.model_dim, self.latent_dim)
            self.readouts[key] = ReadoutHead(self.latent_dim, self.model_dim)
            self.advance_adapters[key] = AdvanceAdapter(
                latent_dim=self.latent_dim,
                token_dim=self.model_dim,
                relpos_dim=min(self.model_dim, 128),
                max_horizon=self.config.max_horizon,
            )
            if bucket in self.draft_buckets:
                self.self_heads[key] = ScalarHead(feature_dim, config.feature_hidden_dim)
                self.utility_heads[key] = ScalarHead(feature_dim, config.feature_hidden_dim)

        for lower, upper in self.vertical_pairs:
            pair_key = self._pair_key(lower, upper)
            self.vertical_transports[pair_key] = VerticalTransport(
                self.latent_dim,
                config.feature_hidden_dim,
            )
            self.packet_encoders[pair_key] = PacketEncoder(
                feature_dim,
                config.packet_dim,
                config.feature_hidden_dim,
            )
            self.packet_decoders[pair_key] = PacketDecoder(
                config.packet_dim,
                self.latent_dim,
            )
            self.context_heads[str(lower)] = ScalarHead(feature_dim, config.feature_hidden_dim)

        self.event_core = EventCore(
            packet_dim=config.packet_dim,
            event_dim=config.event_dim,
            time_dim=config.event_time_dim,
            latent_dim=self.latent_dim,
        )
        self.event_to_hidden = ReadoutHead(self.latent_dim, self.model_dim)
        self.chunk_projector = nn.Sequential(
            nn.LayerNorm(self.latent_dim),
            nn.Linear(self.latent_dim, self.latent_dim),
        )
        nn.init.zeros_(self.chunk_projector[-1].bias)
        self.mtp_head = MTPHead(self.model_dim, config.mtp_horizon)
        self.runtime_plan = EHATForwardPlan(
            bucket_hidden_layers=self.bucket_exits,
            exit_logit_layers=self.bucket_exits,
            rollout_buckets=self.draft_buckets,
            feature_buckets=tuple(lower for lower, _ in self.vertical_pairs) + self.draft_buckets,
            transport_pairs=tuple(self.vertical_pairs),
            packet_pairs=tuple(self.vertical_pairs),
            context_buckets=tuple(lower for lower, _ in self.vertical_pairs),
            active_draft_buckets=self.draft_buckets,
            compute_self_values=True,
            compute_utility_values=True,
            compute_event_core=bool(self.vertical_pairs),
            compute_mtp=config.mtp_horizon > 0,
        )

    @staticmethod
    def _pair_key(lower: int, upper: int) -> str:
        return f"{lower}->{upper}"

    def make_forward_plan(self, ablation) -> EHATForwardPlan:
        active_draft_buckets = (
            self.draft_buckets
            if ablation.utility_based_bucket_choice
            else (self.config.event_lower_bucket,)
        )
        bucket_hidden_layers = set()
        exit_logit_layers = set()
        feature_buckets = set()
        transport_pairs: tuple[tuple[int, int], ...] = ()
        packet_pairs: tuple[tuple[int, int], ...] = ()
        context_buckets: tuple[int, ...] = ()

        if ablation.enable_exit_loss:
            exit_logit_layers.update(self.bucket_exits)

        if ablation.enable_stage_a or ablation.enable_stage_b or ablation.enable_stage_c:
            bucket_hidden_layers.update(active_draft_buckets)
            exit_logit_layers.update(active_draft_buckets)
            feature_buckets.update(active_draft_buckets)

        if ablation.enable_stage_b or ablation.enable_stage_c:
            transport_pairs = tuple(self.vertical_pairs)
            packet_pairs = (
                tuple(self.vertical_pairs)
                if ablation.enable_packets or ablation.enable_stage_c
                else ()
            )
            context_buckets = (
                tuple(lower for lower, _ in self.vertical_pairs)
                if ablation.enable_context_head or ablation.enable_stage_c
                else ()
            )
            for lower, upper in self.vertical_pairs:
                bucket_hidden_layers.add(lower)
                bucket_hidden_layers.add(upper)
                exit_logit_layers.add(lower)
                feature_buckets.add(lower)

        if ablation.enable_stage_c:
            bucket_hidden_layers.add(self.bucket_exits[-1])
            bucket_hidden_layers.add(self.config.event_lower_bucket)
            feature_buckets.add(self.config.event_lower_bucket)

        return EHATForwardPlan(
            bucket_hidden_layers=tuple(sorted(bucket_hidden_layers)),
            exit_logit_layers=tuple(sorted(exit_logit_layers)),
            rollout_buckets=tuple(active_draft_buckets),
            feature_buckets=tuple(sorted(feature_buckets)),
            transport_pairs=transport_pairs,
            packet_pairs=packet_pairs,
            context_buckets=context_buckets,
            active_draft_buckets=tuple(active_draft_buckets),
            compute_self_values=ablation.enable_stage_a or ablation.enable_stage_b or ablation.enable_stage_c,
            compute_utility_values=ablation.enable_utility_head,
            compute_event_core=ablation.enable_stage_c,
            compute_mtp=ablation.enable_mtp_baseline,
            store_rollout_logits=False,
        )

    def configure_runtime(self, ablation) -> EHATForwardPlan:
        self.runtime_plan = self.make_forward_plan(ablation)
        return self.runtime_plan

    def build_features(
        self,
        latent: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        # Chunked computation to avoid materializing full (B*T, V) softmax at once
        orig_shape = logits.shape[:-1]  # (B, T)
        flat_logits = logits.view(-1, logits.size(-1))  # (B*T, V)
        chunk_size = max(1, min(256, flat_logits.size(0)))
        entropy_parts = []
        max_prob_parts = []
        margin_parts = []
        for i in range(0, flat_logits.size(0), chunk_size):
            chunk = flat_logits[i : i + chunk_size].float()
            lp = chunk.log_softmax(dim=-1)
            ent = -(lp.exp() * lp).sum(dim=-1, keepdim=True)
            entropy_parts.append(ent.to(latent.dtype))
            topk_vals, topk_idx = chunk.topk(k=2, dim=-1)
            topk_lp = torch.gather(lp, -1, topk_idx)
            topk_p = topk_lp.exp()
            max_prob_parts.append(topk_p[:, :1].to(latent.dtype))
            margin_parts.append((topk_p[:, :1] - topk_p[:, 1:2]).to(latent.dtype))
        entropy = torch.cat(entropy_parts, dim=0).view(*orig_shape, 1)
        max_prob = torch.cat(max_prob_parts, dim=0).view(*orig_shape, 1)
        margin = torch.cat(margin_parts, dim=0).view(*orig_shape, 1)
        latent_norm = latent.norm(dim=-1, keepdim=True)
        return torch.cat([latent, entropy, max_prob, margin, latent_norm], dim=-1)

    @staticmethod
    def gather_token_rows(
        values: torch.Tensor,
        selection: AuxTokenSelection,
    ) -> torch.Tensor:
        return values[selection.batch_indices, selection.positions]

    def project_latents(
        self,
        backbone_out: BucketedTransformerOutput,
        buckets: tuple[int, ...],
    ) -> dict[int, torch.Tensor]:
        latents = {}
        for bucket in buckets:
            if bucket not in backbone_out.exit_hidden_states:
                continue
            key = str(bucket)
            latents[bucket] = self.projectors[key](backbone_out.exit_hidden_states[bucket])
        return latents

    def mixed_teacher_embedding(
        self,
        target_tokens: Optional[torch.Tensor],
        prev_logits: torch.Tensor,
        teacher_force_ratio: float,
    ) -> torch.Tensor:
        if target_tokens is not None and teacher_force_ratio >= 1.0:
            return self.backbone.embed_tokens(target_tokens)
        pred_tokens = prev_logits.argmax(dim=-1)
        pred_emb = self.backbone.embed_tokens(pred_tokens)
        if teacher_force_ratio <= 0.0 or target_tokens is None:
            return pred_emb
        if target_tokens is None:
            return pred_emb
        teacher_emb = self.backbone.embed_tokens(target_tokens)
        return teacher_force_ratio * teacher_emb + (1.0 - teacher_force_ratio) * pred_emb

    def rollout_bucket(
        self,
        bucket: int,
        latent0: torch.Tensor,
        targets: Optional[torch.Tensor],
        teacher_force_ratio: float,
        store_logits: bool,
    ) -> RolloutSequence:
        seq = RolloutSequence()
        adapter = self.advance_adapters[str(bucket)]
        readout = self.readouts[str(bucket)]
        latent = latent0
        for step in range(self.config.max_horizon):
            logits = None
            need_pred_logits = targets is None or teacher_force_ratio < 1.0
            if store_logits or need_pred_logits:
                hidden = readout(latent)
                logits = self.backbone.project_exit_logits(hidden)
            seq.latents.append(latent)
            if store_logits and logits is not None:
                seq.logits.append(logits)
            next_len = latent.size(1) - 1
            if next_len <= 0 or step + 1 >= self.config.max_horizon:
                break
            if targets is not None:
                teacher_tokens = targets[:, step : step + next_len]
            else:
                teacher_tokens = None
            token_emb = self.mixed_teacher_embedding(
                teacher_tokens,
                logits[:, :next_len] if logits is not None else latent.new_empty(0),
                teacher_force_ratio=teacher_force_ratio,
            )
            latent = adapter(latent[:, :next_len], token_emb, relpos_index=step + 1)
        return seq

    def rollout_bucket_sparse(
        self,
        bucket: int,
        latent0: torch.Tensor,
        selection: AuxTokenSelection,
        targets: Optional[torch.Tensor],
        teacher_force_ratio: float,
        store_logits: bool,
    ) -> RolloutSequence:
        seq = RolloutSequence()
        adapter = self.advance_adapters[str(bucket)]
        readout = self.readouts[str(bucket)]
        latent = latent0
        active_batch = selection.batch_indices
        active_positions = selection.positions
        active_sample_indices = torch.arange(
            selection.num_tokens,
            device=selection.batch_indices.device,
        )

        for step in range(self.config.max_horizon):
            if latent.numel() == 0:
                break
            logits = None
            need_pred_logits = targets is None or teacher_force_ratio < 1.0
            if store_logits or need_pred_logits:
                hidden = readout(latent)
                logits = self.backbone.project_exit_logits(hidden)
            seq.latents.append(latent)
            if store_logits and logits is not None:
                seq.logits.append(logits)
            seq.batch_indices.append(active_batch)
            seq.positions.append(active_positions)
            seq.sample_indices.append(active_sample_indices)
            if step + 1 >= self.config.max_horizon:
                break
            next_positions = active_positions + 1
            alive = next_positions < self.backbone.config.block_size
            if targets is not None:
                alive = alive & (next_positions < targets.size(1))
            if not alive.any():
                break
            if targets is not None:
                teacher_tokens = targets[active_batch[alive], active_positions[alive]].unsqueeze(1)
            else:
                teacher_tokens = None
            token_emb = self.mixed_teacher_embedding(
                teacher_tokens,
                logits[alive].unsqueeze(1) if logits is not None else latent.new_empty(0),
                teacher_force_ratio=teacher_force_ratio,
            )
            latent = adapter(
                latent[alive].unsqueeze(1),
                token_emb,
                relpos_index=step + 1,
            ).squeeze(1)
            active_batch = active_batch[alive]
            active_positions = next_positions[alive]
            active_sample_indices = active_sample_indices[alive]
        return seq

    def compute_event_logits(
        self,
        lower_latent: torch.Tensor,
        event_context: torch.Tensor,
    ) -> torch.Tensor:
        lower_hidden = self.readouts[str(self.config.event_lower_bucket)](lower_latent)
        fused = lower_hidden + self.event_to_hidden(event_context)
        return self.backbone.project_exit_logits(fused)

    @torch.no_grad()
    def sparse_student_logits(
        self,
        input_ids: torch.Tensor,
        *,
        event_threshold: Optional[float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lower_bucket = self.config.event_lower_bucket
        sparse_backbone = self.backbone(
            input_ids,
            None,
            return_logits=False,
            return_bucket_hiddens=True,
            return_exit_logits=True,
            stochastic_depth=False,
            stop_at_layer=lower_bucket,
        )
        lower_latent = self.projectors[str(lower_bucket)](
            sparse_backbone.exit_hidden_states[lower_bucket]
        )
        features = self.build_features(
            lower_latent,
            sparse_backbone.exit_logits[lower_bucket],
        )
        next_bucket = self.bucket_exits[self.bucket_exits.index(lower_bucket) + 1]
        pair_key = self._pair_key(lower_bucket, next_bucket)
        packet_code = self.packet_encoders[pair_key](features)
        event_scores = self.context_heads[str(lower_bucket)](features)
        event_context, event_mask = self.event_core(
            packet_code,
            event_scores,
            threshold=self.config.event_threshold if event_threshold is None else event_threshold,
        )
        return self.compute_event_logits(lower_latent, event_context), event_mask

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        *,
        teacher_force_ratio: float = 1.0,
        stochastic_depth: bool = False,
        event_threshold: Optional[float] = None,
        forward_plan: Optional[EHATForwardPlan] = None,
        aux_selection: Optional[AuxTokenSelection] = None,
        detach_aux_backbone: bool = False,
    ) -> EHATForwardOutput:
        plan = self.runtime_plan if forward_plan is None else forward_plan
        if plan.compute_event_core:
            aux_selection = None
        if targets is None:
            store_rollout_logits = True
        else:
            store_rollout_logits = plan.store_rollout_logits
        backbone_out = self.backbone(
            input_ids,
            targets,
            return_logits=True,
            return_bucket_hiddens=plan.needs_bucket_hiddens,
            return_exit_logits=plan.needs_exit_logits,
            stochastic_depth=stochastic_depth,
            bucket_hidden_layers=plan.bucket_hidden_layers,
            exit_logit_layers=plan.exit_logit_layers,
        )
        latents = self.project_latents(backbone_out, plan.bucket_hidden_layers)
        if detach_aux_backbone:
            latents = {k: v.detach() for k, v in latents.items()}
        rollout = {}
        self_values = {}
        utility_values = {}
        feature_tensors = {}
        for bucket in plan.feature_buckets:
            if bucket not in latents or bucket not in backbone_out.exit_logits:
                continue
            bucket_latent = latents[bucket]
            bucket_logits = backbone_out.exit_logits[bucket].detach() if detach_aux_backbone else backbone_out.exit_logits[bucket]
            if aux_selection is not None:
                bucket_latent = self.gather_token_rows(bucket_latent, aux_selection)
                bucket_logits = self.gather_token_rows(bucket_logits, aux_selection)
            feature_tensors[bucket] = self.build_features(bucket_latent, bucket_logits)

        for bucket in plan.rollout_buckets:
            if bucket not in latents:
                continue
            if aux_selection is None:
                seq = self.rollout_bucket(
                    bucket=bucket,
                    latent0=latents[bucket],
                    targets=targets,
                    teacher_force_ratio=teacher_force_ratio,
                    store_logits=store_rollout_logits,
                )
            else:
                seq = self.rollout_bucket_sparse(
                    bucket=bucket,
                    latent0=self.gather_token_rows(latents[bucket], aux_selection),
                    selection=aux_selection,
                    targets=targets,
                    teacher_force_ratio=teacher_force_ratio,
                    store_logits=store_rollout_logits,
                )
            rollout[bucket] = seq
            if plan.compute_self_values and bucket in feature_tensors:
                self_values[bucket] = self.self_heads[str(bucket)](feature_tensors[bucket])
            if plan.compute_utility_values and bucket in feature_tensors:
                utility_values[bucket] = self.utility_heads[str(bucket)](feature_tensors[bucket])

        transport_predictions = {}
        packet_codes = {}
        packet_residuals = {}
        context_values = {}
        for lower, upper in plan.transport_pairs:
            if lower not in latents or upper not in latents:
                continue
            pair_key = self._pair_key(lower, upper)
            lower_latent = latents[lower]
            if aux_selection is not None:
                lower_latent = self.gather_token_rows(lower_latent, aux_selection)
            vert_pred = self.vertical_transports[pair_key](lower_latent)
            transport_predictions[(lower, upper)] = vert_pred
            if (lower, upper) in plan.packet_pairs:
                lower_features = feature_tensors[lower]
                packet_code = self.packet_encoders[pair_key](lower_features)
                packet_resid = self.packet_decoders[pair_key](packet_code)
                packet_codes[(lower, upper)] = packet_code
                packet_residuals[(lower, upper)] = packet_resid
            if lower in plan.context_buckets:
                context_values[lower] = self.context_heads[str(lower)](feature_tensors[lower])

        event_context = None
        event_mask = None
        event_logits = None
        chunk_prediction = None
        if plan.compute_event_core and self.vertical_pairs:
            lower_bucket = self.config.event_lower_bucket
            next_bucket = self.bucket_exits[self.bucket_exits.index(lower_bucket) + 1]
            pair_key = (lower_bucket, next_bucket)
            event_scores = context_values.get(lower_bucket, self_values.get(lower_bucket))
            threshold = (
                self.config.event_threshold if event_threshold is None else event_threshold
            )
            if event_scores is not None and pair_key in packet_codes and lower_bucket in latents:
                event_context, event_mask = self.event_core(
                    packet_codes[pair_key],
                    event_scores,
                    threshold=threshold,
                )
                event_logits = self.compute_event_logits(latents[lower_bucket], event_context)
                chunk_prediction = self.chunk_projector(latents[lower_bucket])

        mtp_hidden_states = (
            self.mtp_head(backbone_out.final_hidden_state)
            if plan.compute_mtp
            else []
        )
        return EHATForwardOutput(
            backbone=backbone_out,
            latents=latents,
            rollout=rollout,
            aux_selection=aux_selection,
            self_values=self_values,
            utility_values=utility_values,
            feature_tensors=feature_tensors,
            transport_predictions=transport_predictions,
            packet_codes=packet_codes,
            packet_residuals=packet_residuals,
            context_values=context_values,
            event_context=event_context,
            event_mask=event_mask,
            event_logits=event_logits,
            chunk_prediction=chunk_prediction,
            mtp_hidden_states=mtp_hidden_states,
        )
