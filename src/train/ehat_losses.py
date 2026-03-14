from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from src.eval import compute_context_oracle_at_positions, compute_sampled_context_oracle_map

from .ablations import EHATAblationSpec


@dataclass
class EHATLossConfig:
    lambda_exit: float = 0.05
    lambda_self: float = 0.1
    lambda_spec: float = 0.15
    lambda_state: float = 1.0
    lambda_ov: float = 0.03
    lambda_comm: float = 0.01
    lambda_utility: float = 0.1
    lambda_vert: float = 0.25
    lambda_pkt: float = 0.25
    lambda_res: float = 0.1
    lambda_evtstate: float = 0.25
    lambda_kd: float = 0.25
    lambda_chunk: float = 0.1
    lambda_evtbudget: float = 0.0
    lambda_mtp: float = 0.2
    packet_l1_weight: float = 1e-3
    horizon_gamma: float = 0.6
    context_gamma: float = 0.8
    kd_temperature: float = 1.0
    routing_temperature: float = 0.1
    draft_tau: float = 0.15
    context_tau: float = 0.15
    context_target_mode: str = "proxy"
    context_oracle_fraction: float = 0.0
    context_oracle_max_samples: int = 0
    context_oracle_horizon: int = 8
    context_oracle_chunk_size: int = 16
    rollout_row_chunk_size: int = 256
    detach_aux_backbone: bool = False
    aux_warmup_steps: int = 0


def linear_anneal(
    step: int,
    total_steps: int,
    start: float,
    end: float,
) -> float:
    if total_steps <= 1:
        return end
    t = min(max(step / (total_steps - 1), 0.0), 1.0)
    return start + (end - start) * t


def _token_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits.flatten(0, 1),
        targets.reshape(-1),
        reduction="none",
        ignore_index=-1,
    ).view_as(targets)


def _mean_masked(values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if mask is None:
        return values.mean()
    denom = mask.sum().clamp_min(1.0)
    return (values * mask).sum() / denom


def _masked_huber_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    values = F.huber_loss(prediction, target, reduction="none")
    if mask is None:
        return values.mean()
    return _mean_masked(values, mask)


def _record_metric(
    metrics: dict[str, float],
    enabled: bool,
    key: str,
    value: torch.Tensor | float,
) -> None:
    if not enabled:
        return
    if isinstance(value, torch.Tensor):
        metrics[key] = float(value.detach())
    else:
        metrics[key] = float(value)


def _chunk_size_for_rows(num_rows: int, chunk_size: int) -> int:
    if chunk_size <= 0:
        return num_rows
    return min(chunk_size, num_rows)


def _project_rollout_rows(
    model,
    bucket: int,
    latent_rows: torch.Tensor,
    row_chunk_size: int,
):
    if latent_rows.numel() == 0:
        return
    chunk = _chunk_size_for_rows(latent_rows.size(0), row_chunk_size)
    readout = model.readouts[str(bucket)]
    for start in range(0, latent_rows.size(0), chunk):
        end = min(start + chunk, latent_rows.size(0))
        hidden = readout(latent_rows[start:end])
        yield start, end, model.backbone.project_exit_logits(hidden)


def _js_divergence_from_logits(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    # Chunked computation to avoid materializing full (B*T, V) probability tensors
    flat_p = p_logits.reshape(-1, p_logits.size(-1))
    flat_q = q_logits.reshape(-1, q_logits.size(-1))
    chunk_size = max(1, min(256, flat_p.size(0)))
    js_parts = []
    for i in range(0, flat_p.size(0), chunk_size):
        p_chunk = flat_p[i : i + chunk_size].float()
        q_chunk = flat_q[i : i + chunk_size].float()
        p_log = F.log_softmax(p_chunk, dim=-1)
        q_log = F.log_softmax(q_chunk, dim=-1)
        p = p_log.exp()
        q = q_log.exp()
        m = 0.5 * (p + q)
        m_log = m.clamp_min(1e-8).log()
        kl_pm = (p * (p_log - m_log)).sum(dim=-1)
        kl_qm = (q * (q_log - m_log)).sum(dim=-1)
        js_parts.append(0.5 * (kl_pm + kl_qm))
    return torch.cat(js_parts, dim=0).view(p_logits.shape[:-1])


def _token_ce_sparse(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits,
        targets,
        reduction="none",
        ignore_index=-1,
    )


def compute_rollout_acceptance(
    rollout_logits: list[torch.Tensor],
    final_logits: torch.Tensor,
) -> torch.Tensor:
    if not rollout_logits:
        return final_logits.new_zeros(final_logits.shape[:2])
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


def compute_rollout_acceptance_sparse(
    rollout,
    final_logits: torch.Tensor,
    num_samples: int,
) -> torch.Tensor:
    if not rollout.logits:
        return final_logits.new_zeros((num_samples,), dtype=torch.float32)
    final_argmax = final_logits.argmax(dim=-1)
    accepted = final_logits.new_zeros((num_samples,), dtype=torch.float32)
    alive = final_logits.new_ones((num_samples,), dtype=torch.float32)
    for logits, batch_indices, positions, sample_indices in zip(
        rollout.logits,
        rollout.batch_indices,
        rollout.positions,
        rollout.sample_indices,
    ):
        compare = logits.argmax(dim=-1).eq(final_argmax[batch_indices, positions]).float()
        current = alive[sample_indices] * compare
        accepted[sample_indices] += current
        alive[sample_indices] = current
    return accepted


def compute_proxy_context_target(
    rollout_logits: list[torch.Tensor],
    final_logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    context = targets.new_zeros(targets.shape, dtype=torch.float32)
    if not rollout_logits:
        return context
    for step_idx, logits in enumerate(rollout_logits):
        target = targets[:, step_idx : step_idx + logits.size(1)]
        q_ce = _token_ce(logits, target).float()
        p_ce = _token_ce(final_logits[:, step_idx : step_idx + logits.size(1)], target).float()
        context[:, : logits.size(1)] += (gamma**step_idx) * F.relu(q_ce - p_ce)
    return torch.log1p(context)


def compute_proxy_context_target_sparse(
    rollout,
    final_logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float,
    num_samples: int,
) -> torch.Tensor:
    context = final_logits.new_zeros((num_samples,), dtype=torch.float32)
    for step_idx, (logits, batch_indices, positions, sample_indices) in enumerate(
        zip(
            rollout.logits,
            rollout.batch_indices,
            rollout.positions,
            rollout.sample_indices,
        )
    ):
        target = targets[batch_indices, positions]
        q_ce = _token_ce_sparse(logits, target).float()
        p_ce = _token_ce_sparse(final_logits[batch_indices, positions], target).float()
        context[sample_indices] += (gamma**step_idx) * F.relu(q_ce - p_ce)
    return torch.log1p(context)


def _compute_step_ce_and_argmax(
    model,
    bucket: int,
    latent: torch.Tensor,
    target: torch.Tensor,
    row_chunk_size: int,
    *,
    need_argmax: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    flat_latent = latent.reshape(-1, latent.size(-1))
    flat_target = target.reshape(-1)
    ce = flat_target.new_zeros(flat_target.shape, dtype=torch.float32)
    argmax = (
        flat_target.new_empty(flat_target.shape, dtype=torch.long)
        if need_argmax
        else None
    )
    for start, end, logits in _project_rollout_rows(
        model,
        bucket,
        flat_latent,
        row_chunk_size,
    ):
        ce[start:end] = _token_ce_sparse(logits, flat_target[start:end]).float()
        if argmax is not None:
            argmax[start:end] = logits.argmax(dim=-1)
    return ce.view_as(target), None if argmax is None else argmax.view_as(target)


def _compute_overlap_from_latents(
    model,
    bucket: int,
    current_latent: torch.Tensor,
    previous_latent: torch.Tensor,
    row_chunk_size: int,
) -> torch.Tensor:
    flat_current = current_latent.reshape(-1, current_latent.size(-1))
    flat_previous = previous_latent.reshape(-1, previous_latent.size(-1))
    total = flat_current.new_zeros((), dtype=torch.float32)
    count = 0
    for start, end, curr_logits in _project_rollout_rows(
        model,
        bucket,
        flat_current,
        row_chunk_size,
    ):
        prev_chunk = flat_previous[start:end]
        prev_logits = model.backbone.project_exit_logits(model.readouts[str(bucket)](prev_chunk))
        total = total + _js_divergence_from_logits(curr_logits, prev_logits.detach()).sum()
        count += curr_logits.size(0)
    if count == 0:
        return total
    return total / count


def compute_ehat_losses(
    model,
    outputs,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    ablation: EHATAblationSpec,
    loss_cfg: EHATLossConfig,
    *,
    collect_metrics: bool = True,
    step: int = 0,
) -> tuple[torch.Tensor, dict[str, float]]:
    metrics: dict[str, float] = {}
    total = outputs.backbone.loss
    _record_metric(metrics, collect_metrics, "loss_lm", outputs.backbone.loss)
    # Scale aux losses (everything except LM and exit) by warmup factor
    aux_scale = min(1.0, step / loss_cfg.aux_warmup_steps) if loss_cfg.aux_warmup_steps > 0 else 1.0
    _record_metric(metrics, collect_metrics, "aux_scale", torch.tensor(aux_scale))
    aux_selection = outputs.aux_selection
    active_draft_buckets = (
        list(model.draft_buckets)
        if ablation.utility_based_bucket_choice
        else [model.config.event_lower_bucket]
    )

    if ablation.enable_exit_loss:
        exit_losses = []
        for bucket, exit_logits in outputs.backbone.exit_logits.items():
            exit_loss = F.cross_entropy(
                exit_logits.reshape(-1, exit_logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-1,
            )
            exit_losses.append(exit_loss)
        if exit_losses:
            loss_exit = torch.stack(exit_losses).mean()
            total = total + loss_cfg.lambda_exit * loss_exit
            _record_metric(metrics, collect_metrics, "loss_exit", loss_exit)

    if ablation.enable_stage_a or ablation.enable_stage_b or ablation.enable_stage_c:
        bb_logits = outputs.backbone.logits.detach() if loss_cfg.detach_aux_backbone else outputs.backbone.logits
        final_ce = _token_ce(bb_logits, targets).float()
        for bucket, seq in outputs.rollout.items():
            if bucket not in active_draft_buckets:
                continue
            exit_ce = _token_ce(outputs.backbone.exit_logits[bucket], targets).float()
            if aux_selection is None:
                delta_self = exit_ce - final_ce
                self_target = torch.log1p(F.relu(delta_self))
            else:
                delta_self = (
                    exit_ce[aux_selection.batch_indices, aux_selection.positions]
                    - final_ce[aux_selection.batch_indices, aux_selection.positions]
                )
                self_target = torch.log1p(F.relu(delta_self))
            if outputs.self_values.get(bucket) is None:
                continue
            self_loss = F.huber_loss(outputs.self_values[bucket], self_target.detach())
            total = total + aux_scale * loss_cfg.lambda_self * self_loss
            _record_metric(metrics, collect_metrics, f"loss_self_b{bucket}", self_loss)

            if ablation.enable_utility_head:
                if seq.logits:
                    if aux_selection is None:
                        utility_target = compute_rollout_acceptance(seq.logits, outputs.backbone.logits)
                    else:
                        utility_target = compute_rollout_acceptance_sparse(
                            seq,
                            outputs.backbone.logits,
                            aux_selection.num_tokens,
                        )
                else:
                    final_argmax = outputs.backbone.logits.argmax(dim=-1)
                    if aux_selection is None:
                        utility_target = final_argmax.new_zeros(final_argmax.shape, dtype=torch.float32)
                        alive = final_argmax.new_ones(final_argmax.shape, dtype=torch.float32)
                        for step_idx, latent_step in enumerate(seq.latents):
                            target_slice = final_argmax[:, step_idx : step_idx + latent_step.size(1)]
                            _, argmax = _compute_step_ce_and_argmax(
                                model,
                                bucket,
                                latent_step,
                                target_slice,
                                loss_cfg.rollout_row_chunk_size,
                                need_argmax=True,
                            )
                            compare = argmax.eq(target_slice).float()
                            current = alive[:, : compare.size(1)] * compare
                            utility_target[:, : compare.size(1)] += current
                            alive[:, : compare.size(1)] = current
                    else:
                        utility_target = final_argmax.new_zeros((aux_selection.num_tokens,), dtype=torch.float32)
                        alive = final_argmax.new_ones((aux_selection.num_tokens,), dtype=torch.float32)
                        for latent_step, batch_indices, positions, sample_indices in zip(
                            seq.latents,
                            seq.batch_indices,
                            seq.positions,
                            seq.sample_indices,
                        ):
                            target_tokens = final_argmax[batch_indices, positions]
                            _, argmax = _compute_step_ce_and_argmax(
                                model,
                                bucket,
                                latent_step,
                                target_tokens,
                                loss_cfg.rollout_row_chunk_size,
                                need_argmax=True,
                            )
                            compare = argmax.eq(target_tokens).float()
                            current = alive[sample_indices] * compare
                            utility_target[sample_indices] += current
                            alive[sample_indices] = current
                utility_loss = F.huber_loss(
                    outputs.utility_values[bucket],
                    utility_target.detach() / max(len(seq.latents), 1),
                )
                total = total + aux_scale * loss_cfg.lambda_utility * utility_loss
                _record_metric(metrics, collect_metrics, f"loss_utility_b{bucket}", utility_loss)

            spec_losses = []
            state_losses = []
            overlap_losses = []
            for step_idx, latent_step in enumerate(seq.latents):
                if aux_selection is None:
                    target = targets[:, step_idx : step_idx + latent_step.size(1)]
                else:
                    target = targets[seq.batch_indices[step_idx], seq.positions[step_idx]]
                if seq.logits:
                    logits = seq.logits[step_idx]
                    if aux_selection is None:
                        spec_loss = F.cross_entropy(
                            logits.reshape(-1, logits.size(-1)),
                            target.reshape(-1),
                            ignore_index=-1,
                        )
                    else:
                        spec_loss = _token_ce_sparse(logits, target).mean()
                else:
                    step_ce, _ = _compute_step_ce_and_argmax(
                        model,
                        bucket,
                        latent_step,
                        target,
                        loss_cfg.rollout_row_chunk_size,
                        need_argmax=False,
                    )
                    spec_loss = step_ce.mean()
                spec_losses.append((loss_cfg.horizon_gamma**step_idx) * spec_loss)
                if step_idx > 0:
                    if aux_selection is None:
                        target_latent = outputs.latents[bucket][:, step_idx : step_idx + latent_step.size(1)]
                    else:
                        target_latent = outputs.latents[bucket][
                            seq.batch_indices[step_idx],
                            seq.positions[step_idx],
                        ]
                    state_losses.append(
                        (loss_cfg.horizon_gamma**step_idx)
                        * F.mse_loss(latent_step, target_latent.detach())
                    )
                    if aux_selection is None:
                        if seq.logits:
                            curr_logits = seq.logits[step_idx]
                            prev_logits = seq.logits[step_idx - 1][:, 1 : 1 + curr_logits.size(1)]
                            if curr_logits.numel() > 0 and prev_logits.numel() > 0:
                                overlap_losses.append(
                                    (loss_cfg.horizon_gamma**step_idx)
                                    * _js_divergence_from_logits(curr_logits, prev_logits.detach()).mean()
                                )
                        elif loss_cfg.lambda_ov > 0:
                            overlap_losses.append(
                                (loss_cfg.horizon_gamma**step_idx)
                                * _compute_overlap_from_latents(
                                    model,
                                    bucket,
                                    latent_step,
                                    seq.latents[step_idx - 1][:, 1 : 1 + latent_step.size(1)],
                                    loss_cfg.rollout_row_chunk_size,
                                )
                            )
            if spec_losses:
                spec_loss_total = torch.stack(spec_losses).sum()
                total = total + aux_scale * loss_cfg.lambda_spec * spec_loss_total
                _record_metric(metrics, collect_metrics, f"loss_spec_b{bucket}", spec_loss_total)
            if state_losses:
                state_loss_total = torch.stack(state_losses).sum()
                total = total + aux_scale * loss_cfg.lambda_state * state_loss_total
                _record_metric(metrics, collect_metrics, f"loss_state_b{bucket}", state_loss_total)
            if overlap_losses:
                overlap_loss_total = torch.stack(overlap_losses).sum()
                total = total + aux_scale * loss_cfg.lambda_ov * overlap_loss_total
                _record_metric(metrics, collect_metrics, f"loss_ov_b{bucket}", overlap_loss_total)

        if ablation.enable_stage_b:
            exact_context_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            use_exact_context = (
                loss_cfg.context_target_mode in {"oracle", "hybrid"}
                and (
                    aux_selection is not None
                    or (
                        loss_cfg.context_oracle_fraction > 0.0
                        and loss_cfg.context_oracle_max_samples != 0
                    )
                )
            )
            if use_exact_context:
                for lower, _upper in model.vertical_pairs:
                    if aux_selection is not None:
                        exact_values = compute_context_oracle_at_positions(
                            model.backbone,
                            input_ids,
                            targets,
                            outputs.backbone,
                            bucket=lower,
                            batch_indices=aux_selection.batch_indices,
                            positions=aux_selection.positions,
                            horizon=loss_cfg.context_oracle_horizon,
                            gamma=loss_cfg.context_gamma,
                            chunk_size=loss_cfg.context_oracle_chunk_size,
                        )
                        exact_context_cache[lower] = (
                            exact_values,
                            torch.ones_like(exact_values),
                        )
                        _record_metric(
                            metrics,
                            collect_metrics,
                            f"ctx_oracle_samples_b{lower}",
                            exact_values.numel(),
                        )
                    else:
                        exact_target, exact_mask, exact_samples = compute_sampled_context_oracle_map(
                            model.backbone,
                            input_ids,
                            targets,
                            outputs.backbone,
                            bucket=lower,
                            sample_fraction=loss_cfg.context_oracle_fraction,
                            max_samples=loss_cfg.context_oracle_max_samples,
                            horizon=loss_cfg.context_oracle_horizon,
                            gamma=loss_cfg.context_gamma,
                            chunk_size=loss_cfg.context_oracle_chunk_size,
                        )
                        exact_context_cache[lower] = (exact_target, exact_mask.float())
                        _record_metric(metrics, collect_metrics, f"ctx_oracle_samples_b{lower}", exact_samples.values.numel())

            for lower, upper in model.vertical_pairs:
                vert_pred = outputs.transport_predictions[(lower, upper)]
                if aux_selection is None:
                    upper_target = outputs.latents[upper].detach()
                else:
                    upper_target = outputs.latents[upper][
                        aux_selection.batch_indices,
                        aux_selection.positions,
                    ].detach()
                vert_loss = F.mse_loss(vert_pred, upper_target)
                total = total + aux_scale * loss_cfg.lambda_vert * vert_loss
                _record_metric(metrics, collect_metrics, f"loss_vert_{lower}_{upper}", vert_loss)

                if lower in outputs.rollout:
                    if outputs.rollout[lower].logits:
                        if aux_selection is None:
                            proxy_context_target = compute_proxy_context_target(
                                outputs.rollout[lower].logits,
                                outputs.backbone.logits,
                                targets,
                                gamma=loss_cfg.context_gamma,
                            )
                        else:
                            proxy_context_target = compute_proxy_context_target_sparse(
                                outputs.rollout[lower],
                                outputs.backbone.logits,
                                targets,
                                gamma=loss_cfg.context_gamma,
                                num_samples=aux_selection.num_tokens,
                            )
                    else:
                        if aux_selection is None:
                            proxy_context_target = final_ce.new_zeros(final_ce.shape)
                            for step_idx, latent_step in enumerate(outputs.rollout[lower].latents):
                                target_step = targets[:, step_idx : step_idx + latent_step.size(1)]
                                q_ce, _ = _compute_step_ce_and_argmax(
                                    model,
                                    lower,
                                    latent_step,
                                    target_step,
                                    loss_cfg.rollout_row_chunk_size,
                                    need_argmax=False,
                                )
                                p_ce = final_ce[:, step_idx : step_idx + latent_step.size(1)]
                                proxy_context_target[:, : latent_step.size(1)] += (
                                    (loss_cfg.context_gamma**step_idx) * F.relu(q_ce - p_ce)
                                )
                            proxy_context_target = torch.log1p(proxy_context_target)
                        else:
                            proxy_context_target = final_ce.new_zeros((aux_selection.num_tokens,))
                            for step_idx, latent_step in enumerate(outputs.rollout[lower].latents):
                                target_step = targets[
                                    outputs.rollout[lower].batch_indices[step_idx],
                                    outputs.rollout[lower].positions[step_idx],
                                ]
                                q_ce, _ = _compute_step_ce_and_argmax(
                                    model,
                                    lower,
                                    latent_step,
                                    target_step,
                                    loss_cfg.rollout_row_chunk_size,
                                    need_argmax=False,
                                )
                                p_ce = _token_ce_sparse(
                                    outputs.backbone.logits[
                                        outputs.rollout[lower].batch_indices[step_idx],
                                        outputs.rollout[lower].positions[step_idx],
                                    ],
                                    target_step,
                                ).float()
                                proxy_context_target[outputs.rollout[lower].sample_indices[step_idx]] += (
                                    (loss_cfg.context_gamma**step_idx) * F.relu(q_ce - p_ce)
                                )
                            proxy_context_target = torch.log1p(proxy_context_target)
                else:
                    if aux_selection is None:
                        proxy_context_target = final_ce.new_zeros(final_ce.shape)
                    else:
                        proxy_context_target = final_ce.new_zeros((aux_selection.num_tokens,))

                oracle_target, oracle_mask = exact_context_cache.get(
                    lower,
                    (
                        final_ce.new_zeros(final_ce.shape)
                        if aux_selection is None
                        else final_ce.new_zeros((aux_selection.num_tokens,)),
                        final_ce.new_zeros(final_ce.shape)
                        if aux_selection is None
                        else final_ce.new_zeros((aux_selection.num_tokens,)),
                    ),
                )
                routing_target = proxy_context_target
                context_target = proxy_context_target
                context_mask = None
                if loss_cfg.context_target_mode == "oracle" and lower in exact_context_cache:
                    context_target = oracle_target
                    context_mask = oracle_mask
                    routing_target = torch.where(
                        oracle_mask.bool(),
                        oracle_target,
                        proxy_context_target,
                    )
                elif loss_cfg.context_target_mode == "hybrid" and lower in exact_context_cache:
                    context_target = torch.where(
                        oracle_mask.bool(),
                        oracle_target,
                        proxy_context_target,
                    )
                    routing_target = context_target

                if ablation.enable_context_head and lower in outputs.context_values:
                    context_loss = _masked_huber_loss(
                        outputs.context_values[lower],
                        context_target.detach(),
                        context_mask,
                    )
                    if context_mask is None or context_mask.sum() > 0:
                        total = total + aux_scale * loss_cfg.lambda_res * context_loss
                        _record_metric(metrics, collect_metrics, f"loss_ctx_b{lower}", context_loss)

                if ablation.enable_packets:
                    packet = outputs.packet_codes[(lower, upper)]
                    packet_resid = outputs.packet_residuals[(lower, upper)]
                    residual_target = upper_target - vert_pred.detach()
                    packet_recon = F.mse_loss(packet_resid, residual_target)
                    total = total + aux_scale * loss_cfg.lambda_pkt * packet_recon
                    _record_metric(metrics, collect_metrics, f"loss_pkt_recon_{lower}_{upper}", packet_recon)
                    routing = torch.sigmoid(
                        (routing_target - loss_cfg.context_tau) / loss_cfg.routing_temperature
                    )
                    sparsity = (1.0 - routing).unsqueeze(-1) * packet.abs()
                    sparsity_loss = sparsity.mean()
                    total = total + aux_scale * loss_cfg.packet_l1_weight * sparsity_loss
                    _record_metric(metrics, collect_metrics, f"loss_pkt_sparse_{lower}_{upper}", sparsity_loss)

            comm_losses = []
            if ablation.enable_packets or ablation.enable_context_head:
                for lower, upper in model.vertical_pairs:
                    if lower not in outputs.rollout:
                        continue
                    if str(upper) not in model.advance_adapters:
                        continue
                    first_step = (
                        outputs.rollout[lower].latents[1]
                        if len(outputs.rollout[lower].latents) > 1
                        else None
                    )
                    if first_step is None or first_step.numel() == 0:
                        continue
                    if aux_selection is None:
                        vert_pred = model.vertical_transports[model._pair_key(lower, upper)](
                            outputs.latents[lower][:, : first_step.size(1)]
                        )
                        teacher_tokens = targets[:, : first_step.size(1)]
                        teacher_emb = model.backbone.embed_tokens(teacher_tokens)
                        rhs = model.advance_adapters[str(upper)](
                            vert_pred,
                            teacher_emb,
                            relpos_index=1,
                        )
                    else:
                        sample_indices = outputs.rollout[lower].sample_indices[1]
                        origin_batch = aux_selection.batch_indices[sample_indices]
                        origin_pos = aux_selection.positions[sample_indices]
                        vert_pred = model.vertical_transports[model._pair_key(lower, upper)](
                            outputs.latents[lower][origin_batch, origin_pos]
                        )
                        teacher_tokens = targets[origin_batch, origin_pos].unsqueeze(1)
                        teacher_emb = model.backbone.embed_tokens(teacher_tokens)
                        rhs = model.advance_adapters[str(upper)](
                            vert_pred.unsqueeze(1),
                            teacher_emb,
                            relpos_index=1,
                        ).squeeze(1)
                    lhs = model.vertical_transports[model._pair_key(lower, upper)](
                        first_step
                    )
                    comm_losses.append(F.mse_loss(lhs, rhs))
            if comm_losses:
                comm_total = torch.stack(comm_losses).mean()
                total = total + aux_scale * loss_cfg.lambda_comm * comm_total
                _record_metric(metrics, collect_metrics, "loss_comm", comm_total)

        if ablation.enable_stage_c and outputs.event_context is not None and outputs.event_logits is not None:
            top_bucket = model.bucket_exits[-1]
            event_target = outputs.latents[top_bucket].detach()
            evtstate_loss = F.mse_loss(outputs.event_context, event_target)
            total = total + aux_scale * loss_cfg.lambda_evtstate * evtstate_loss
            _record_metric(metrics, collect_metrics, "loss_evtstate", evtstate_loss)

            temperature = loss_cfg.kd_temperature
            teacher = F.log_softmax(outputs.backbone.logits.float() / temperature, dim=-1)
            student = F.log_softmax(outputs.event_logits.float() / temperature, dim=-1)
            kd_loss = F.kl_div(student, teacher.exp(), reduction="batchmean") * (temperature**2)
            if ablation.enable_event_distillation:
                total = total + aux_scale * loss_cfg.lambda_kd * kd_loss
            _record_metric(metrics, collect_metrics, "loss_kd", kd_loss)

            if outputs.chunk_prediction is not None:
                lower_latent = outputs.latents[model.config.event_lower_bucket]
                chunk_loss = F.mse_loss(
                    outputs.chunk_prediction,
                    outputs.event_context.detach(),
                )
                total = total + aux_scale * loss_cfg.lambda_chunk * chunk_loss
                _record_metric(metrics, collect_metrics, "loss_chunk", chunk_loss)

            if ablation.enable_sparse_student:
                sparse_lm = F.cross_entropy(
                    outputs.event_logits.reshape(-1, outputs.event_logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=-1,
                )
                total = total + sparse_lm
                _record_metric(metrics, collect_metrics, "loss_sparse_lm", sparse_lm)
                if outputs.event_mask is not None and loss_cfg.lambda_evtbudget > 0:
                    evtbudget = outputs.event_mask.float().mean()
                    total = total + aux_scale * loss_cfg.lambda_evtbudget * evtbudget
                    _record_metric(metrics, collect_metrics, "loss_evtbudget", evtbudget)

    if ablation.enable_mtp_baseline and outputs.mtp_hidden_states:
        mtp_losses = []
        for horizon_idx, hidden in enumerate(outputs.mtp_hidden_states, start=2):
            valid_len = hidden.size(1) - (horizon_idx - 1)
            if valid_len <= 0:
                continue
            logits = model.backbone.project_exit_logits(hidden[:, :valid_len])
            target = targets[:, horizon_idx - 1 : horizon_idx - 1 + valid_len]
            mtp_losses.append(
                F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    target.reshape(-1),
                    ignore_index=-1,
                )
            )
        if mtp_losses:
            mtp_total = torch.stack(mtp_losses).mean()
            total = total + aux_scale * loss_cfg.lambda_mtp * mtp_total
            _record_metric(metrics, collect_metrics, "loss_mtp", mtp_total)

    _record_metric(metrics, collect_metrics, "loss_total", total)
    _record_metric(metrics, collect_metrics, "tokens", targets.numel())
    return total, metrics
