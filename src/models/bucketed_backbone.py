from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from src.optim import Muon


@dataclass
class BucketedTransformerOutput:
    logits: Optional[torch.Tensor]
    loss: Optional[torch.Tensor]
    final_hidden_state: torch.Tensor
    exit_hidden_states: dict[int, torch.Tensor] = field(default_factory=dict)
    exit_logits: dict[int, torch.Tensor] = field(default_factory=dict)
    layer_drop_mask: dict[int, bool] = field(default_factory=dict)


@dataclass(frozen=True)
class FreezeAfterBucketBatch:
    positions: torch.Tensor
    buckets: torch.Tensor
    hidden_states: torch.Tensor


@dataclass
class BucketedGPTConfig:
    block_size: int = 1024
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True
    norm_type: str = "layernorm"
    activation: str = "gelu"
    position_embedding_type: str = "learned"
    qk_norm: bool = False
    attention_backend: str = "sdpa"
    bucket_exits: tuple[int, ...] = ()
    stochastic_depth_max_prob: float = 0.0
    activation_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.norm_type not in {"layernorm", "rmsnorm"}:
            raise ValueError(f"Unsupported norm_type: {self.norm_type}")
        if self.activation not in {"gelu", "relu2"}:
            raise ValueError(f"Unsupported activation: {self.activation}")
        if self.position_embedding_type not in {"learned", "rope"}:
            raise ValueError(
                f"Unsupported position_embedding_type: {self.position_embedding_type}"
            )
        if self.attention_backend not in {"sdpa"}:
            raise ValueError(f"Unsupported attention_backend: {self.attention_backend}")
        self.bucket_exits = tuple(sorted(set(self.bucket_exits)))
        if self.bucket_exits and (
            self.bucket_exits[0] <= 0 or self.bucket_exits[-1] > self.n_layer
        ):
            raise ValueError("bucket_exits must contain 1-based layer indices")

    @classmethod
    def from_name(cls, name: str, **overrides) -> "BucketedGPTConfig":
        presets = {
            "gpt2-small": dict(
                block_size=1024,
                vocab_size=50257,
                n_layer=12,
                n_head=12,
                n_embd=768,
                dropout=0.0,
                bias=True,
                norm_type="layernorm",
                activation="gelu",
                position_embedding_type="learned",
                qk_norm=False,
            ),
            "gpt2-medium": dict(
                block_size=1024,
                vocab_size=50257,
                n_layer=24,
                n_head=16,
                n_embd=1024,
                dropout=0.0,
                bias=True,
                norm_type="layernorm",
                activation="gelu",
                position_embedding_type="learned",
                qk_norm=False,
            ),
            "modern-125m": dict(
                block_size=1024,
                vocab_size=50304,
                n_layer=12,
                n_head=12,
                n_embd=768,
                dropout=0.0,
                bias=False,
                norm_type="rmsnorm",
                activation="gelu",
                position_embedding_type="rope",
                qk_norm=True,
            ),
            "modern-350m": dict(
                block_size=1024,
                vocab_size=50304,
                n_layer=24,
                n_head=16,
                n_embd=1024,
                dropout=0.0,
                bias=False,
                norm_type="rmsnorm",
                activation="gelu",
                position_embedding_type="rope",
                qk_norm=True,
            ),
        }
        if name not in presets:
            raise ValueError(f"Unknown model preset: {name}")
        preset = presets[name].copy()
        preset.update(overrides)
        return cls(**preset)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_float = x.float()
        scale = torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_float * scale).to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: int = 10000) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head dimension")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._seq_len_cached: int = 0
        self._cos_cached: Optional[torch.Tensor] = None
        self._sin_cached: Optional[torch.Tensor] = None

    def _get_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        if (
            self._cos_cached is None
            or self._sin_cached is None
            or self._seq_len_cached < seq_len
            or self._cos_cached.device != device
        ):
            t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
            freqs = torch.outer(t, self.inv_freq.to(device))
            emb = torch.cat((freqs, freqs), dim=-1)
            self._cos_cached = emb.cos()[None, None, :, :]
            self._sin_cached = emb.sin()[None, None, :, :]
            self._seq_len_cached = seq_len
        return self._cos_cached[..., :seq_len, :].to(dtype), self._sin_cached[
            ..., :seq_len, :
        ].to(dtype)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cos, sin = self._get_cache(q.size(-2), q.device, q.dtype)
        return apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat((-x2, x1), dim=-1)
    return x * cos + rotated * sin


def build_norm(config: BucketedGPTConfig) -> nn.Module:
    if config.norm_type == "layernorm":
        return nn.LayerNorm(config.n_embd, bias=config.bias)
    return RMSNorm(config.n_embd)


def drop_path(
    x: torch.Tensor,
    drop_prob: float,
    training: bool,
) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.size(0),) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class CausalSelfAttention(nn.Module):
    def __init__(self, config: BucketedGPTConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.qk_norm = config.qk_norm
        self.attn_dropout = config.dropout
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.rotary = (
            RotaryEmbedding(self.head_dim)
            if config.position_embedding_type == "rope"
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, channels = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(channels, dim=2)
        q = q.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q = F.rms_norm(q, (q.size(-1),))
            k = F.rms_norm(k, (k.size(-1),))
        if self.rotary is not None:
            q, k = self.rotary(q, k)
        attn_dropout = self.attn_dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=attn_dropout,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, channels)
        y = self.c_proj(y)
        return self.resid_dropout(y)


class MLP(nn.Module):
    def __init__(self, config: BucketedGPTConfig) -> None:
        super().__init__()
        hidden_dim = 4 * config.n_embd
        self.c_fc = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.c_proj = nn.Linear(hidden_dim, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)
        self.activation = config.activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        if self.activation == "gelu":
            x = F.gelu(x, approximate="tanh")
        else:
            x = F.relu(x).square()
        x = self.c_proj(x)
        return self.dropout(x)


class Block(nn.Module):
    def __init__(self, config: BucketedGPTConfig, drop_prob: float) -> None:
        super().__init__()
        self.ln_1 = build_norm(config)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = build_norm(config)
        self.mlp = MLP(config)
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor, stochastic_depth: bool = False) -> torch.Tensor:
        attn_out = self.attn(self.ln_1(x))
        x = x + drop_path(attn_out, self.drop_prob, self.training and stochastic_depth)
        mlp_out = self.mlp(self.ln_2(x))
        x = x + drop_path(mlp_out, self.drop_prob, self.training and stochastic_depth)
        return x


class BucketedGPT(nn.Module):
    def __init__(self, config: BucketedGPTConfig) -> None:
        super().__init__()
        self.config = config
        drop_probs = torch.linspace(
            0.0,
            config.stochastic_depth_max_prob,
            steps=config.n_layer,
        ).tolist()

        transformer = OrderedDict()
        transformer["wte"] = nn.Embedding(config.vocab_size, config.n_embd)
        if config.position_embedding_type == "learned":
            transformer["wpe"] = nn.Embedding(config.block_size, config.n_embd)
        transformer["drop"] = nn.Dropout(config.dropout)
        transformer["h"] = nn.ModuleList(
            [Block(config, drop_prob=drop_probs[i]) for i in range(config.n_layer)]
        )
        transformer["ln_f"] = build_norm(config)
        self.transformer = nn.ModuleDict(transformer)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.transformer["wte"].weight

        self.apply(self._init_weights)

    @property
    def bucket_exits(self) -> tuple[int, ...]:
        return self.config.bucket_exits

    @property
    def embed_tokens(self) -> nn.Embedding:
        return self.transformer["wte"]

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _project_logits(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.transformer["ln_f"](hidden_state))

    def project_exit_logits(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return self._project_logits(hidden_state)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        *,
        return_logits: bool = True,
        return_bucket_hiddens: bool = False,
        return_exit_logits: bool = False,
        stochastic_depth: bool = False,
        stop_at_layer: Optional[int] = None,
        freeze_after_bucket: Optional[FreezeAfterBucketBatch] = None,
        bucket_hidden_layers: Optional[tuple[int, ...]] = None,
        exit_logit_layers: Optional[tuple[int, ...]] = None,
    ) -> BucketedTransformerOutput:
        batch_size, seq_len = input_ids.shape
        if seq_len > self.config.block_size:
            raise ValueError(
                f"Sequence length {seq_len} exceeds block size {self.config.block_size}"
            )
        if freeze_after_bucket is not None:
            if freeze_after_bucket.positions.shape != (batch_size,):
                raise ValueError("freeze_after_bucket.positions must have shape [batch]")
            if freeze_after_bucket.buckets.shape != (batch_size,):
                raise ValueError("freeze_after_bucket.buckets must have shape [batch]")
            if freeze_after_bucket.hidden_states.shape != (batch_size, self.config.n_embd):
                raise ValueError(
                    "freeze_after_bucket.hidden_states must have shape [batch, n_embd]"
                )
            if (freeze_after_bucket.positions < 0).any() or (
                freeze_after_bucket.positions >= seq_len
            ).any():
                raise ValueError("freeze_after_bucket.positions contains an out-of-range index")

        x = self.transformer["wte"](input_ids)
        if self.config.position_embedding_type == "learned":
            pos = torch.arange(seq_len, device=input_ids.device)
            x = x + self.transformer["wpe"](pos)[None, :, :]
        x = self.transformer["drop"](x)

        exit_hidden_states: dict[int, torch.Tensor] = {}
        exit_logits: dict[int, torch.Tensor] = {}
        layer_drop_mask: dict[int, bool] = {}
        hidden_layer_set = (
            set(bucket_hidden_layers) if bucket_hidden_layers is not None else set(self.bucket_exits)
        )
        exit_logit_layer_set = (
            set(exit_logit_layers) if exit_logit_layers is not None else set(self.bucket_exits)
        )
        use_activation_checkpointing = (
            self.config.activation_checkpointing
            and self.training
            and freeze_after_bucket is None
        )

        for layer_idx, block in enumerate(self.transformer["h"], start=1):
            layer_drop_mask[layer_idx] = (
                stochastic_depth and self.training and block.drop_prob > 0.0
            )
            if use_activation_checkpointing:
                x = activation_checkpoint(
                    lambda hidden_states, current_block=block: current_block(
                        hidden_states,
                        stochastic_depth=stochastic_depth,
                    ),
                    x,
                    use_reentrant=False,
                )
            else:
                x = block(x, stochastic_depth=stochastic_depth)
            if freeze_after_bucket is not None:
                active = freeze_after_bucket.buckets < layer_idx
                if active.any():
                    batch_indices = active.nonzero(as_tuple=False).squeeze(-1)
                    x[batch_indices, freeze_after_bucket.positions[batch_indices]] = (
                        freeze_after_bucket.hidden_states[batch_indices].to(dtype=x.dtype)
                    )
            if layer_idx in self.bucket_exits:
                if return_bucket_hiddens and layer_idx in hidden_layer_set:
                    exit_hidden_states[layer_idx] = x
                if return_exit_logits and layer_idx in exit_logit_layer_set:
                    exit_logits[layer_idx] = self._project_logits(x)
            if stop_at_layer is not None and layer_idx >= stop_at_layer:
                break

        final_hidden_state = self.transformer["ln_f"](x)
        logits = self.lm_head(final_hidden_state) if return_logits or targets is not None else None
        loss = None
        if targets is not None and logits is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-1,
            )
        if not return_logits:
            logits = None
        return BucketedTransformerOutput(
            logits=logits,
            loss=loss,
            final_hidden_state=final_hidden_state,
            exit_hidden_states=exit_hidden_states,
            exit_logits=exit_logits,
            layer_drop_mask=layer_drop_mask,
        )

    @classmethod
    def from_pretrained_hf(
        cls,
        model_name: str = "gpt2",
        *,
        bucket_exits: tuple[int, ...] = (),
        stochastic_depth_max_prob: float = 0.0,
        activation_checkpointing: bool = False,
    ) -> "BucketedGPT":
        try:
            from transformers import GPT2LMHeadModel
        except ImportError as exc:
            raise ImportError(
                "Loading pretrained GPT-2 weights requires `transformers`."
            ) from exc

        hf_model = GPT2LMHeadModel.from_pretrained(model_name)
        hf_cfg = hf_model.config
        config = BucketedGPTConfig(
            block_size=hf_cfg.n_positions,
            vocab_size=hf_cfg.vocab_size,
            n_layer=hf_cfg.n_layer,
            n_head=hf_cfg.n_head,
            n_embd=hf_cfg.n_embd,
            dropout=float(hf_cfg.resid_pdrop),
            bias=True,
            norm_type="layernorm",
            activation="gelu",
            position_embedding_type="learned",
            qk_norm=False,
            bucket_exits=bucket_exits,
            stochastic_depth_max_prob=stochastic_depth_max_prob,
            activation_checkpointing=activation_checkpointing,
        )
        model = cls(config)

        state_dict = hf_model.state_dict()
        model.transformer["wte"].weight.data.copy_(state_dict["transformer.wte.weight"])
        model.transformer["wpe"].weight.data.copy_(state_dict["transformer.wpe.weight"])
        model.transformer["ln_f"].weight.data.copy_(state_dict["transformer.ln_f.weight"])
        model.transformer["ln_f"].bias.data.copy_(state_dict["transformer.ln_f.bias"])

        for idx, block in enumerate(model.transformer["h"]):
            prefix = f"transformer.h.{idx}"
            block.ln_1.weight.data.copy_(state_dict[f"{prefix}.ln_1.weight"])
            block.ln_1.bias.data.copy_(state_dict[f"{prefix}.ln_1.bias"])
            block.ln_2.weight.data.copy_(state_dict[f"{prefix}.ln_2.weight"])
            block.ln_2.bias.data.copy_(state_dict[f"{prefix}.ln_2.bias"])

            c_attn_weight = state_dict[f"{prefix}.attn.c_attn.weight"].transpose(0, 1)
            c_proj_weight = state_dict[f"{prefix}.attn.c_proj.weight"].transpose(0, 1)
            mlp_fc_weight = state_dict[f"{prefix}.mlp.c_fc.weight"].transpose(0, 1)
            mlp_proj_weight = state_dict[f"{prefix}.mlp.c_proj.weight"].transpose(0, 1)

            block.attn.c_attn.weight.data.copy_(c_attn_weight)
            block.attn.c_attn.bias.data.copy_(state_dict[f"{prefix}.attn.c_attn.bias"])
            block.attn.c_proj.weight.data.copy_(c_proj_weight)
            block.attn.c_proj.bias.data.copy_(state_dict[f"{prefix}.attn.c_proj.bias"])
            block.mlp.c_fc.weight.data.copy_(mlp_fc_weight)
            block.mlp.c_fc.bias.data.copy_(state_dict[f"{prefix}.mlp.c_fc.bias"])
            block.mlp.c_proj.weight.data.copy_(mlp_proj_weight)
            block.mlp.c_proj.bias.data.copy_(state_dict[f"{prefix}.mlp.c_proj.bias"])

        return model

    def configure_optimizers(
        self,
        optimizer_name: str,
        learning_rate: float,
        weight_decay: float,
        betas: tuple[float, float] = (0.9, 0.95),
        muon_lr_factor: float = 0.1,
        muon_momentum: float = 0.95,
    ) -> list[torch.optim.Optimizer]:
        decay_params = []
        no_decay_params = []
        muon_params = []
        muon_param_ids = set()

        if optimizer_name == "muon":
            for name, param in self.named_parameters():
                if not param.requires_grad:
                    continue
                if (
                    param.ndim == 2
                    and "wte" not in name
                    and "wpe" not in name
                    and "lm_head" not in name
                ):
                    muon_params.append(param)
                    muon_param_ids.add(id(param))

        for name, param in self.named_parameters():
            if not param.requires_grad or id(param) in muon_param_ids:
                continue
            if param.ndim >= 2 and "bias" not in name and "ln_" not in name:
                decay_params.append(param)
            else:
                no_decay_params.append(param)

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
