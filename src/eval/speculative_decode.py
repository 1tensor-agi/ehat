from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class DecodeConfig:
    draft_bucket: Optional[int] = None
    max_horizon: int = 4
    max_new_tokens: int = 32
    eos_token_id: Optional[int] = None
    self_threshold: float = 0.2


@torch.no_grad()
def greedy_self_spec_decode(
    model,
    prefix_ids: torch.Tensor,
    cfg: DecodeConfig,
) -> torch.Tensor:
    generated = prefix_ids.clone()
    for _ in range(cfg.max_new_tokens):
        outputs = model(
            generated,
            None,
            teacher_force_ratio=0.0,
            stochastic_depth=False,
        )
        if cfg.draft_bucket is None:
            if outputs.utility_values:
                bucket = max(
                    outputs.utility_values,
                    key=lambda b: outputs.utility_values[b][:, -1].item(),
                )
            else:
                bucket = model.config.event_lower_bucket
        else:
            bucket = cfg.draft_bucket
        if bucket not in outputs.self_values:
            next_token = outputs.backbone.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            continue
        self_value = outputs.self_values[bucket][:, -1]
        if self_value.item() > cfg.self_threshold:
            next_token = outputs.backbone.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            continue

        rollout = outputs.rollout[bucket]
        draft_tokens = []
        for logits in rollout.logits:
            draft_tokens.append(logits[:, -1].argmax(dim=-1, keepdim=True))
            if len(draft_tokens) >= cfg.max_horizon:
                break
        accepted = 0
        for proposed in draft_tokens:
            verify_in = torch.cat([generated, proposed], dim=1)
            verify_out = model(
                verify_in,
                None,
                teacher_force_ratio=0.0,
                stochastic_depth=False,
            )
            dense_choice = verify_out.backbone.logits[:, -1].argmax(dim=-1, keepdim=True)
            if torch.equal(dense_choice, proposed):
                generated = verify_in
                accepted += 1
            else:
                generated = torch.cat([generated, dense_choice], dim=1)
                break
        if accepted == len(draft_tokens):
            final_out = model(
                generated,
                None,
                teacher_force_ratio=0.0,
                stochastic_depth=False,
            )
            next_token = final_out.backbone.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
        if cfg.eos_token_id is not None and generated[0, -1].item() == cfg.eos_token_id:
            break
    return generated


@torch.no_grad()
def greedy_layerskip_decode(
    model,
    prefix_ids: torch.Tensor,
    cfg: DecodeConfig,
) -> torch.Tensor:
    generated = prefix_ids.clone()
    draft_bucket = cfg.draft_bucket or model.bucket_exits[-2]
    for _ in range(cfg.max_new_tokens):
        outputs = model.backbone(
            generated,
            None,
            return_logits=True,
            return_bucket_hiddens=False,
            return_exit_logits=True,
            stochastic_depth=False,
        )
        proposal = outputs.exit_logits[draft_bucket][:, -1].argmax(dim=-1, keepdim=True)
        verify_in = torch.cat([generated, proposal], dim=1)
        verify_out = model.backbone(
            verify_in,
            None,
            return_logits=True,
            return_bucket_hiddens=False,
            return_exit_logits=False,
            stochastic_depth=False,
        )
        dense_choice = verify_out.logits[:, -1].argmax(dim=-1, keepdim=True)
        generated = torch.cat([generated, dense_choice], dim=1)
        if cfg.eos_token_id is not None and generated[0, -1].item() == cfg.eos_token_id:
            break
    return generated
