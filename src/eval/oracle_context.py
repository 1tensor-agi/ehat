from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from src.models.bucketed_backbone import (
    BucketedGPT,
    BucketedTransformerOutput,
    FreezeAfterBucketBatch,
)


@dataclass(frozen=True)
class SampledContextOracle:
    batch_indices: torch.Tensor
    positions: torch.Tensor
    values: torch.Tensor


def _token_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits.flatten(0, 1),
        targets.reshape(-1),
        reduction="none",
        ignore_index=-1,
    ).view_as(targets)


def sample_context_positions(
    targets: torch.Tensor,
    *,
    sample_fraction: float,
    max_samples: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if sample_fraction <= 0.0 or max_samples == 0:
        empty = targets.new_empty((0,), dtype=torch.long)
        return empty, empty
    eligible = targets.ne(-1)
    if eligible.size(1) > 0:
        eligible[:, -1] = False
    choices = eligible.nonzero(as_tuple=False)
    if choices.numel() == 0:
        empty = targets.new_empty((0,), dtype=torch.long)
        return empty, empty
    num_samples = max(1, int(round(sample_fraction * choices.size(0))))
    if max_samples > 0:
        num_samples = min(num_samples, max_samples)
    perm = torch.randperm(choices.size(0), device=targets.device)[:num_samples]
    chosen = choices[perm]
    return chosen[:, 0], chosen[:, 1]


@torch.no_grad()
def compute_context_oracle_at_positions(
    backbone: BucketedGPT,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    full_output: BucketedTransformerOutput,
    *,
    bucket: int,
    batch_indices: torch.Tensor,
    positions: torch.Tensor,
    horizon: int,
    gamma: float = 1.0,
    chunk_size: int = 16,
) -> torch.Tensor:
    if full_output.logits is None:
        raise ValueError("full_output.logits must be populated for context oracle computation")
    if bucket not in full_output.exit_hidden_states:
        raise ValueError(
            f"Bucket {bucket} is missing from full_output.exit_hidden_states; "
            "run the dense forward with return_bucket_hiddens=True."
        )
    if batch_indices.numel() != positions.numel():
        raise ValueError("batch_indices and positions must have the same number of elements")
    if horizon <= 0 or batch_indices.numel() == 0:
        return targets.new_zeros((batch_indices.numel(),), dtype=torch.float32)

    dense_ce = _token_ce(full_output.logits, targets).float()
    oracle_values = []
    for start in range(0, batch_indices.numel(), max(chunk_size, 1)):
        end = min(start + max(chunk_size, 1), batch_indices.numel())
        row_ids = batch_indices[start:end]
        token_pos = positions[start:end]
        freeze = FreezeAfterBucketBatch(
            positions=token_pos,
            buckets=token_pos.new_full((token_pos.numel(),), bucket),
            hidden_states=full_output.exit_hidden_states[bucket][row_ids, token_pos],
        )
        frozen_out = backbone(
            input_ids[row_ids],
            None,
            return_logits=True,
            return_bucket_hiddens=False,
            return_exit_logits=False,
            stochastic_depth=False,
            freeze_after_bucket=freeze,
        )
        frozen_ce = _token_ce(frozen_out.logits, targets[row_ids]).float()
        dense_ce_chunk = dense_ce[row_ids]

        offsets = torch.arange(1, horizon + 1, device=input_ids.device).view(1, -1)
        future_pos = token_pos.unsqueeze(1) + offsets
        valid = future_pos < targets.size(1)
        clipped = future_pos.clamp(max=targets.size(1) - 1)
        frozen_future = frozen_ce.gather(1, clipped)
        dense_future = dense_ce_chunk.gather(1, clipped)
        weights = (gamma ** torch.arange(horizon, device=input_ids.device, dtype=torch.float32)).view(1, -1)
        oracle_values.append(((frozen_future - dense_future) * weights * valid).sum(dim=1))
    return torch.cat(oracle_values, dim=0)


@torch.no_grad()
def compute_sampled_context_oracle_map(
    backbone: BucketedGPT,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    full_output: BucketedTransformerOutput,
    *,
    bucket: int,
    sample_fraction: float,
    max_samples: int,
    horizon: int,
    gamma: float = 1.0,
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, SampledContextOracle]:
    batch_indices, positions = sample_context_positions(
        targets,
        sample_fraction=sample_fraction,
        max_samples=max_samples,
    )
    target_map = targets.new_zeros(targets.shape, dtype=torch.float32)
    mask = torch.zeros_like(targets, dtype=torch.bool)
    if batch_indices.numel() == 0:
        empty = targets.new_empty((0,), dtype=torch.float32)
        return target_map, mask, SampledContextOracle(batch_indices, positions, empty)
    values = compute_context_oracle_at_positions(
        backbone,
        input_ids,
        targets,
        full_output,
        bucket=bucket,
        batch_indices=batch_indices,
        positions=positions,
        horizon=horizon,
        gamma=gamma,
        chunk_size=chunk_size,
    )
    target_map[batch_indices, positions] = values
    mask[batch_indices, positions] = True
    return target_map, mask, SampledContextOracle(batch_indices, positions, values)
