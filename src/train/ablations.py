from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EHATAblationSpec:
    name: str
    description: str
    enable_exit_loss: bool = False
    enable_depth_dropout: bool = False
    enable_stage_a: bool = False
    enable_stage_b: bool = False
    enable_stage_c: bool = False
    enable_packets: bool = False
    enable_context_head: bool = False
    enable_utility_head: bool = False
    utility_based_bucket_choice: bool = False
    enable_event_distillation: bool = False
    enable_sparse_student: bool = False
    enable_layerskip_baseline: bool = False
    enable_mtp_baseline: bool = False


ABLATION_SPECS = {
    "dense_baseline": EHATAblationSpec(
        name="dense_baseline",
        description="Dense backbone only.",
    ),
    "exit_dropout": EHATAblationSpec(
        name="exit_dropout",
        description="Dense backbone with exit loss and monotone depth dropout.",
        enable_exit_loss=True,
        enable_depth_dropout=True,
    ),
    "stage_a_fixed": EHATAblationSpec(
        name="stage_a_fixed",
        description="Stage A with a fixed middle-bucket drafter.",
        enable_exit_loss=True,
        enable_depth_dropout=True,
        enable_stage_a=True,
    ),
    "stage_a_utility": EHATAblationSpec(
        name="stage_a_utility",
        description="Stage A with utility-based bucket choice.",
        enable_exit_loss=True,
        enable_depth_dropout=True,
        enable_stage_a=True,
        enable_utility_head=True,
        utility_based_bucket_choice=True,
    ),
    "stage_b_no_packets": EHATAblationSpec(
        name="stage_b_no_packets",
        description="Stage B with routing/transport but no packets.",
        enable_exit_loss=True,
        enable_depth_dropout=True,
        enable_stage_a=True,
        enable_stage_b=True,
        enable_context_head=True,
    ),
    "stage_b_packets_no_residual": EHATAblationSpec(
        name="stage_b_packets_no_residual",
        description="Stage B with packets but no residual/context head.",
        enable_exit_loss=True,
        enable_depth_dropout=True,
        enable_stage_a=True,
        enable_stage_b=True,
        enable_packets=True,
    ),
    "stage_b_full": EHATAblationSpec(
        name="stage_b_full",
        description="Full dense Stage B with packets and residual/context routing.",
        enable_exit_loss=True,
        enable_depth_dropout=True,
        enable_stage_a=True,
        enable_stage_b=True,
        enable_packets=True,
        enable_context_head=True,
    ),
    "stage_c_dense_distill": EHATAblationSpec(
        name="stage_c_dense_distill",
        description="Stage C dense event-distillation only.",
        enable_exit_loss=True,
        enable_depth_dropout=True,
        enable_stage_a=True,
        enable_stage_b=True,
        enable_packets=True,
        enable_context_head=True,
        enable_stage_c=True,
        enable_event_distillation=True,
    ),
    "stage_c_sparse_student": EHATAblationSpec(
        name="stage_c_sparse_student",
        description="Stage C sparse student with event-conditioned head.",
        enable_exit_loss=True,
        enable_depth_dropout=True,
        enable_stage_a=True,
        enable_stage_b=True,
        enable_packets=True,
        enable_context_head=True,
        enable_stage_c=True,
        enable_event_distillation=True,
        enable_sparse_student=True,
    ),
    "layerskip_selfspec": EHATAblationSpec(
        name="layerskip_selfspec",
        description="LayerSkip-style early-exit self-spec baseline.",
        enable_exit_loss=True,
        enable_depth_dropout=True,
        enable_layerskip_baseline=True,
    ),
    "mtp": EHATAblationSpec(
        name="mtp",
        description="Fixed-horizon final-layer MTP baseline.",
        enable_mtp_baseline=True,
    ),
}


def get_ablation_spec(name: str) -> EHATAblationSpec:
    if name not in ABLATION_SPECS:
        raise KeyError(f"Unknown ablation {name!r}. Available: {sorted(ABLATION_SPECS)}")
    return ABLATION_SPECS[name]


def list_ablation_names() -> list[str]:
    return sorted(ABLATION_SPECS)
