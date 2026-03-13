from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from src.eval import compute_sampled_context_oracle_map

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


def _js_divergence_from_logits(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    p_log = F.log_softmax(p_logits.float(), dim=-1)
    q_log = F.log_softmax(q_logits.float(), dim=-1)
    p = p_log.exp()
    q = q_log.exp()
    m = 0.5 * (p + q)
    m_log = m.clamp_min(1e-8).log()
    kl_pm = (p * (p_log - m_log)).sum(dim=-1)
    kl_qm = (q * (q_log - m_log)).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm)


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


def compute_ehat_losses(
    model,
    outputs,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    ablation: EHATAblationSpec,
    loss_cfg: EHATLossConfig,
    *,
    collect_metrics: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    metrics: dict[str, float] = {}
    total = outputs.backbone.loss
    _record_metric(metrics, collect_metrics, "loss_lm", outputs.backbone.loss)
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
        final_ce = _token_ce(outputs.backbone.logits, targets).float()
        for bucket, seq in outputs.rollout.items():
            if bucket not in active_draft_buckets:
                continue
            exit_ce = _token_ce(outputs.backbone.exit_logits[bucket], targets).float()
            delta_self = exit_ce - final_ce
            self_target = torch.log1p(F.relu(delta_self))
            self_loss = F.huber_loss(outputs.self_values[bucket], self_target.detach())
            total = total + loss_cfg.lambda_self * self_loss
            _record_metric(metrics, collect_metrics, f"loss_self_b{bucket}", self_loss)

            utility_target = compute_rollout_acceptance(seq.logits, outputs.backbone.logits)
            if ablation.enable_utility_head:
                utility_loss = F.huber_loss(
                    outputs.utility_values[bucket],
                    utility_target.detach() / max(len(seq.logits), 1),
                )
                total = total + loss_cfg.lambda_utility * utility_loss
                _record_metric(metrics, collect_metrics, f"loss_utility_b{bucket}", utility_loss)

            spec_losses = []
            state_losses = []
            overlap_losses = []
            for step_idx, logits in enumerate(seq.logits):
                target = targets[:, step_idx : step_idx + logits.size(1)]
                spec_loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    target.reshape(-1),
                    ignore_index=-1,
                )
                spec_losses.append((loss_cfg.horizon_gamma**step_idx) * spec_loss)
                if step_idx > 0:
                    target_latent = outputs.latents[bucket][:, step_idx : step_idx + logits.size(1)]
                    state_losses.append(
                        (loss_cfg.horizon_gamma**step_idx)
                        * F.mse_loss(seq.latents[step_idx], target_latent.detach())
                    )
                    prev_logits = seq.logits[step_idx - 1][:, 1 : 1 + logits.size(1)]
                    curr_logits = logits
                    if curr_logits.numel() > 0 and prev_logits.numel() > 0:
                        overlap_losses.append(
                            (loss_cfg.horizon_gamma**step_idx)
                            * _js_divergence_from_logits(curr_logits, prev_logits.detach()).mean()
                        )
            if spec_losses:
                spec_loss_total = torch.stack(spec_losses).sum()
                total = total + loss_cfg.lambda_spec * spec_loss_total
                _record_metric(metrics, collect_metrics, f"loss_spec_b{bucket}", spec_loss_total)
            if state_losses:
                state_loss_total = torch.stack(state_losses).sum()
                total = total + loss_cfg.lambda_state * state_loss_total
                _record_metric(metrics, collect_metrics, f"loss_state_b{bucket}", state_loss_total)
            if overlap_losses:
                overlap_loss_total = torch.stack(overlap_losses).sum()
                total = total + loss_cfg.lambda_ov * overlap_loss_total
                _record_metric(metrics, collect_metrics, f"loss_ov_b{bucket}", overlap_loss_total)

        if ablation.enable_stage_b:
            exact_context_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            use_exact_context = (
                loss_cfg.context_target_mode in {"oracle", "hybrid"}
                and loss_cfg.context_oracle_fraction > 0.0
                and loss_cfg.context_oracle_max_samples != 0
            )
            if use_exact_context:
                for lower, _upper in model.vertical_pairs:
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
                upper_target = outputs.latents[upper].detach()
                vert_loss = F.mse_loss(vert_pred, upper_target)
                total = total + loss_cfg.lambda_vert * vert_loss
                _record_metric(metrics, collect_metrics, f"loss_vert_{lower}_{upper}", vert_loss)

                if lower in outputs.rollout:
                    proxy_context_target = compute_proxy_context_target(
                        outputs.rollout[lower].logits,
                        outputs.backbone.logits,
                        targets,
                        gamma=loss_cfg.context_gamma,
                    )
                else:
                    proxy_context_target = final_ce.new_zeros(final_ce.shape)

                oracle_target, oracle_mask = exact_context_cache.get(
                    lower,
                    (
                        final_ce.new_zeros(final_ce.shape),
                        final_ce.new_zeros(final_ce.shape),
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
                        total = total + loss_cfg.lambda_res * context_loss
                        _record_metric(metrics, collect_metrics, f"loss_ctx_b{lower}", context_loss)

                if ablation.enable_packets:
                    packet = outputs.packet_codes[(lower, upper)]
                    packet_resid = outputs.packet_residuals[(lower, upper)]
                    residual_target = upper_target - vert_pred.detach()
                    packet_recon = F.mse_loss(packet_resid, residual_target)
                    total = total + loss_cfg.lambda_pkt * packet_recon
                    _record_metric(metrics, collect_metrics, f"loss_pkt_recon_{lower}_{upper}", packet_recon)
                    routing = torch.sigmoid(
                        (routing_target - loss_cfg.context_tau) / loss_cfg.routing_temperature
                    )
                    sparsity = (1.0 - routing).unsqueeze(-1) * packet.abs()
                    sparsity_loss = sparsity.mean()
                    total = total + loss_cfg.packet_l1_weight * sparsity_loss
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
                    if first_step is None or first_step.size(1) == 0:
                        continue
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
                    lhs = model.vertical_transports[model._pair_key(lower, upper)](
                        first_step
                    )
                    comm_losses.append(F.mse_loss(lhs, rhs))
            if comm_losses:
                comm_total = torch.stack(comm_losses).mean()
                total = total + loss_cfg.lambda_comm * comm_total
                _record_metric(metrics, collect_metrics, "loss_comm", comm_total)

        if ablation.enable_stage_c and outputs.event_context is not None and outputs.event_logits is not None:
            top_bucket = model.bucket_exits[-1]
            event_target = outputs.latents[top_bucket].detach()
            evtstate_loss = F.mse_loss(outputs.event_context, event_target)
            total = total + loss_cfg.lambda_evtstate * evtstate_loss
            _record_metric(metrics, collect_metrics, "loss_evtstate", evtstate_loss)

            temperature = loss_cfg.kd_temperature
            teacher = F.log_softmax(outputs.backbone.logits.float() / temperature, dim=-1)
            student = F.log_softmax(outputs.event_logits.float() / temperature, dim=-1)
            kd_loss = F.kl_div(student, teacher.exp(), reduction="batchmean") * (temperature**2)
            if ablation.enable_event_distillation:
                total = total + loss_cfg.lambda_kd * kd_loss
            _record_metric(metrics, collect_metrics, "loss_kd", kd_loss)

            if outputs.chunk_prediction is not None:
                lower_latent = outputs.latents[model.config.event_lower_bucket]
                chunk_loss = F.mse_loss(
                    outputs.chunk_prediction,
                    outputs.event_context.detach(),
                )
                total = total + loss_cfg.lambda_chunk * chunk_loss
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
                    total = total + loss_cfg.lambda_evtbudget * evtbudget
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
            total = total + loss_cfg.lambda_mtp * mtp_total
            _record_metric(metrics, collect_metrics, "loss_mtp", mtp_total)

    _record_metric(metrics, collect_metrics, "loss_total", total)
    _record_metric(metrics, collect_metrics, "tokens", targets.numel())
    return total, metrics
