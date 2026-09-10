from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import time
from typing import Sequence

import torch
from torch import Tensor

from topogenfound.data.graph_batch import GraphRecord, collate_graphs
from topogenfound.data.splits import create_ratio_split
from topogenfound.data.tu_extended import ExtendedTUGraphRepository
from topogenfound.data.v4_protocol_views import target_fewshot_view
from topogenfound.models.plan_residual_generator import (
    ExchangeablePlanResidualDecoder,
    PlanResidualDecoderConfig,
    TargetResidualEncoder,
    TargetResidualPrior,
)
from topogenfound.structural.topology_plan_v4 import compute_topology_plan_v4
from topogenfound.training.plan_residual_trainer import (
    PlanResidualTrainerConfig,
    build_plan_residual_checkpoint_paths,
    train_plan_residual,
)

from .decoder import (
    SCOPEConfig, SCOPEDecoder, active_pair_mask, target_transitivity_from_plan,
)
from .hard_projection import (
    DCLR_SEARCH_IMPLEMENTATION_VERSION,
    DIAGNOSTIC_SCHEMA_VERSION,
    DISTRIBUTIONAL_DCLR_IMPLEMENTATION_VERSION,
    HardProjectionConfig,
)
from .interventions import (
    build_distributional_local_closure_intervention,
    build_local_closure_intervention,
)
from .local_closure import (
    batch_distributional_local_closure_controls,
    batch_local_closure_controls,
    distributional_local_closure_control_from_adjacency,
    local_closure_control_from_adjacency,
    supported_degree_strata,
)
from .diagnostics import expected_hard_gap, summarize_expected_hard_gap
from .checkpointing import PeriodicCheckpointConfig, PeriodicCheckpointManager
from .telemetry import ExecutionTelemetryConfig, RunTelemetry
from .projection_failure_capture import (
    ProjectionFailureCapture,
    ProjectionFailureCaptureConfig,
)
from .projection import ProjectionConfig
from .protocol import SCOPEJobSpec, SCOPEMechanismProtocol, build_inner_folds
from .trainer import SCOPEDecoderTrainer, SCOPETrainingConfig
from .objective import SCOPELossWeights


_TARGET_COUNTS = {"AIDS": 2000, "MSRC_21C": 563, "PTC_FR": 351}
_TARGET_COUNT_REPAIRS = {"MSRC_21C": 209}
_TARGET_COUNT_REPAIR_ID = "scope-v2.3.3-hotfix2-msrc21c-cardinality"


@dataclass(frozen=True)
class SCOPEExecutionOptions:
    telemetry_enabled: bool = False
    checkpoint_interval_steps: int = 0
    execution_directory: Path | None = None
    projection_failure_capture_enabled: bool = False

    def __post_init__(self) -> None:
        if self.checkpoint_interval_steps < 0:
            raise ValueError("checkpoint_interval_steps must be nonnegative")


def _canonical_hash(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()



_UNSEEN_TARGET_COUNTS = {
    "DD": 1178,
    "DHFR": 756,
}

_UNSEEN_TARGET_PANEL_ID = "preregistered-dd-dhfr-unseen-panel-v1"

_FRANKENSTEIN_REPLACEMENT_TARGET = "FRANKENSTEIN"
_FRANKENSTEIN_REPLACEMENT_EFFECTIVE_COUNT = 4337
_FRANKENSTEIN_REPLACEMENT_MANIFEST_HASH = "7553c9593972dbf313f353463762563072b61aef68eeea3ed2de5370910d0b23"


def _effective_target_count_and_manifest(target: str) -> tuple[int, str]:
    if target == _FRANKENSTEIN_REPLACEMENT_TARGET:
        return (
            _FRANKENSTEIN_REPLACEMENT_EFFECTIVE_COUNT,
            _FRANKENSTEIN_REPLACEMENT_MANIFEST_HASH,
        )

    if target in _UNSEEN_TARGET_COUNTS:
        effective = _UNSEEN_TARGET_COUNTS[target]
        manifest_hash = _canonical_hash({
            "unseen_panel_counts": _UNSEEN_TARGET_COUNTS,
            "target": target,
            "effective_num_graphs": effective,
            "panel_id": _UNSEEN_TARGET_PANEL_ID,
        })
        return effective, manifest_hash

    if target not in _TARGET_COUNTS:
        raise ValueError("target is outside the frozen SCOPE panel")

    if target not in _TARGET_COUNT_REPAIRS:
        return _TARGET_COUNTS[target], _canonical_hash(_TARGET_COUNTS)

    effective = _TARGET_COUNT_REPAIRS[target]
    manifest_hash = _canonical_hash({
        "base_panel_counts": _TARGET_COUNTS,
        "target": target,
        "effective_num_graphs": effective,
        "repair_id": _TARGET_COUNT_REPAIR_ID,
    })
    return effective, manifest_hash

def _tensor_hash(*tensors: Tensor) -> str:
    digest = sha256()
    for tensor in tensors:
        value = tensor.detach().cpu().contiguous()
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _job_payload(job: SCOPEJobSpec) -> dict[str, object]:
    payload = asdict(job)
    payload["data_root"] = str(job.data_root)
    payload["output_directory"] = str(job.output_directory)
    return payload


def dry_run_manifest(jobs: Sequence[SCOPEJobSpec]) -> dict[str, object]:
    cells: dict[str, list[str]] = {}
    rows = []
    for job in jobs:
        cells.setdefault(job.paired_cell_identity, []).append(job.method)
        rows.append(_job_payload(job))
    if any(sorted(methods) != ["legacy_target_only", "scope_target_only"] for methods in cells.values()):
        raise ValueError("each dry-run cell must contain the paired methods")
    return {
        "dry_run": True,
        "job_count": len(rows),
        "paired_cells": sorted(cells),
        "jobs": rows,
    }


def _load_sealed_records(job: SCOPEJobSpec) -> tuple[GraphRecord, ...]:
    effective_count, manifest_hash = _effective_target_count_and_manifest(job.target)
    split = create_ratio_split(
        job.target, effective_count, job.seed, manifest_hash,
    )
    view = target_fewshot_view(split, ratio=job.ratio, seed=job.seed)
    repository = ExtendedTUGraphRepository(job.data_root, feature_mode="constant")
    records = repository.load_indices(job.target, view.indices, download=False)
    if tuple(record.graph_id for record in records) != tuple(
        f"{job.target}:{index}" for index in view.indices
    ):
        raise RuntimeError("fewshot_train identity mismatch")
    return records


def _plans(records: Sequence[GraphRecord]) -> Tensor:
    return torch.stack([
        compute_topology_plan_v4(record.adjacency).values[0] for record in records
    ]).to(torch.float32)


def sample_paired_plan_counts(
    plans: Tensor,
    node_counts: Tensor,
    *,
    sample_count: int,
    seed: int,
) -> tuple[Tensor, Tensor, Tensor]:
    if plans.ndim != 2 or plans.shape[1] != 21:
        raise ValueError("plans must have shape [R,21]")
    if node_counts.shape != (plans.shape[0],) or node_counts.dtype != torch.long:
        raise ValueError("node_counts must be int64 with shape [R]")
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    count_generator = torch.Generator(device="cpu").manual_seed(seed + 509)
    indices = torch.randint(
        len(node_counts), (sample_count,), generator=count_generator,
    )
    return plans[indices], node_counts[indices], indices


def _shared_generation_inputs(
    job: SCOPEJobSpec,
    records: Sequence[GraphRecord],
    plans: Tensor,
    *,
    node_noise_dim: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    noise_generator = torch.Generator(device="cpu").manual_seed(job.seed + 3077)
    observed = torch.tensor([record.num_nodes for record in records], dtype=torch.long)
    sampled_plans, counts, indices = sample_paired_plan_counts(
        plans, observed, sample_count=job.generated_graphs, seed=job.seed,
    )
    noise = torch.randn(
        (job.generated_graphs, 186, node_noise_dim), generator=noise_generator,
    )
    return sampled_plans, counts, noise, indices


def _scope_tensor_set(output) -> dict[str, Tensor]:
    values = {
        "adjacency": output.hard_adjacency.detach().cpu(),
        "probabilities": output.probabilities.detach().cpu(),
        "node_mask": output.node_mask.detach().cpu(),
        "target_degrees": output.target_degrees.detach().cpu(),
        "projection_residual": output.projection.max_degree_residual.detach().cpu(),
        "projection_converged": output.projection.converged.detach().cpu(),
        "raw_logit_abs_max": output.raw_logits.detach().abs().amax(dim=(1, 2)).cpu(),
        "integer_degrees": output.hard_projection.integer_degrees.detach().cpu(),
        "hard_integer_degree_error": output.hard_projection.max_integer_degree_error.detach().cpu(),
        "graphical_repair_steps": output.hard_projection.graphical_repair_steps.detach().cpu(),
        "target_transitivity": output.hard_projection.target_transitivity.detach().cpu(),
        "realized_transitivity": output.hard_projection.realized_transitivity.detach().cpu(),
        "target_triangle_count": output.hard_projection.target_triangle_count.detach().cpu(),
        "realized_triangle_count": output.hard_projection.realized_triangle_count.detach().cpu(),
        "transitivity_abs_error": output.hard_projection.transitivity_abs_error.detach().cpu(),
        "triangle_swap_steps": output.hard_projection.triangle_swap_steps.detach().cpu(),
        "projection_iterations_used": torch.full(
            (output.probabilities.shape[0],), output.projection.iterations, dtype=torch.long,
        ),
        "projection_used_continuation": (
            output.projection.used_continuation.detach().cpu()
            if output.projection.used_continuation is not None
            else torch.zeros(output.probabilities.shape[0], dtype=torch.bool)
        ),
        "projection_continuation_stages": (
            output.projection.continuation_stages.detach().cpu()
            if output.projection.continuation_stages is not None
            else torch.zeros(output.probabilities.shape[0], dtype=torch.long)
        ),
        "budget_shape_retention": output.budget_shape_retention.detach().cpu(),
        "budget_fractional_graphical_slack": output.budget_fractional_graphical_slack.detach().cpu(),
        "budget_reference_edge_margin": output.budget_reference_edge_margin.detach().cpu(),
    }
    hard = output.hard_projection
    if hard.local_closure_error_before is not None:
        values.update({
            "local_closure_error_before": hard.local_closure_error_before.detach().cpu(),
            "local_closure_error_after": hard.local_closure_error_after.detach().cpu(),
            "local_closure_swap_steps": hard.local_closure_swap_steps.detach().cpu(),
            "triangle_count_drift": hard.triangle_count_drift.detach().cpu(),
            "realized_local_clustering": hard.realized_local_clustering.detach().cpu(),
        })
    if output.local_closure_target is not None:
        values["target_local_clustering"] = output.local_closure_target.detach().cpu()
        values["local_closure_active_mask"] = output.local_closure_active_mask.detach().cpu()
    if hard.distributional_local_closure_error_before is not None:
        values.update({
            "distributional_local_closure_error_before": hard.distributional_local_closure_error_before.detach().cpu(),
            "distributional_local_closure_error_after": hard.distributional_local_closure_error_after.detach().cpu(),
            "realized_distributional_local_clustering": hard.realized_distributional_local_clustering.detach().cpu(),
        })
    if output.distributional_closure_target is not None:
        values["target_distributional_local_clustering"] = output.distributional_closure_target.detach().cpu()
        values["distributional_local_closure_active_mask"] = output.distributional_closure_active_mask.detach().cpu()
    return values


def _generate_scope(
    trainer: SCOPEDecoderTrainer,
    records: Sequence[GraphRecord],
    job: SCOPEJobSpec,
) -> tuple[dict[str, Tensor], dict[str, dict[str, Tensor]], dict[str, object]]:
    device = trainer.device
    plans = _plans(records)
    base_plan, counts, noise, sampled_indices = _shared_generation_inputs(
        job, records, plans, node_noise_dim=trainer.model.config.node_noise_dim,
    )
    hard_mode = trainer.model.config.hard_projection.mode
    is_v24 = hard_mode in {
        "degree_clustering_dclr_feasible",
        "degree_clustering_distributional_dclr_feasible",
    }
    is_v242 = hard_mode == "degree_clustering_distributional_dclr_feasible"
    sampled_controls = None
    sampled_distributional_controls = None
    if is_v24:
        all_controls = [local_closure_control_from_adjacency(record.adjacency) for record in records]
        sampled_controls = [all_controls[int(index)] for index in sampled_indices]
    if is_v242:
        all_distributional = [
            distributional_local_closure_control_from_adjacency(record.adjacency)
            for record in records
        ]
        sampled_distributional_controls = [
            all_distributional[int(index)] for index in sampled_indices
        ]

    def closure_for(plan: Tensor):
        if sampled_controls is None:
            return None
        plan_device = plan.to(device)
        return batch_local_closure_controls(
            sampled_controls,
            target_transitivity=target_transitivity_from_plan(plan_device),
            dtype=plan_device.dtype,
            device=device,
        )

    def distribution_for(plan: Tensor):
        if sampled_distributional_controls is None:
            return None
        plan_device = plan.to(device)
        return batch_distributional_local_closure_controls(
            sampled_distributional_controls,
            dtype=plan_device.dtype,
            device=device,
        )

    with torch.inference_mode():
        base_plan_device = base_plan.to(device)
        counts_device = counts.to(device)
        noise_device = noise.to(device)
        mu, _ = trainer.posterior(base_plan_device)
        residual = mu
        density_plan = base_plan.clone()
        density_plan[:, 1] = (density_plan[:, 1] + 0.10).clamp(0.02, 0.95)
        degree_plan = base_plan.clone()
        degree_plan[:, 2:7] += torch.tensor(
            [-0.04, -0.02, 0.0, 0.02, 0.04], dtype=degree_plan.dtype
        )
        residual_pair = residual.clone()
        residual_pair[:, 0] += 0.75

        base_closure = closure_for(base_plan)
        base_distributional = distribution_for(base_plan)
        base_output = trainer.model(
            base_plan_device, residual, counts_device, noise_device,
            local_closure=base_closure,
            distributional_closure=base_distributional,
        )
        outputs = {"base": base_output}
        outputs["density"] = trainer.model(
            density_plan.to(device), residual, counts_device, noise_device,
            local_closure=closure_for(density_plan),
            distributional_closure=base_distributional,
        )
        outputs["degree"] = trainer.model(
            degree_plan.to(device), residual, counts_device, noise_device,
            local_closure=base_closure,
            distributional_closure=base_distributional,
        )
        outputs["residual_pair"] = trainer.model(
            base_plan_device, residual_pair, counts_device, noise_device,
            local_closure=base_closure,
            distributional_closure=base_distributional,
        )
        local_intervention_eligible = 0
        if base_distributional is not None:
            supported = supported_degree_strata(
                base_output.target_degrees, base_output.node_mask
            )
            informative = base_distributional.active_mask & supported
            local_intervention_eligible = int(informative.any(dim=1).sum().item())
            changed_distributional = build_distributional_local_closure_intervention(
                base_distributional, supported_mask=supported
            )
            outputs["local_closure"] = trainer.model(
                base_plan_device, residual, counts_device, noise_device,
                local_closure=base_closure,
                distributional_closure=changed_distributional,
            )
        elif base_closure is not None:
            supported = supported_degree_strata(
                base_output.target_degrees, base_output.node_mask
            )
            informative = base_closure.active_mask & supported
            local_intervention_eligible = int((informative.sum(dim=1) >= 2).sum().item())
            changed = build_local_closure_intervention(
                base_closure, supported_mask=supported
            )
            outputs["local_closure"] = trainer.model(
                base_plan_device, residual, counts_device, noise_device,
                local_closure=changed,
            )

        tensor_sets = {name: _scope_tensor_set(value) for name, value in outputs.items()}

    base = tensor_sets.pop("base")
    generated = tensor_sets
    residuals = torch.cat(
        [base["projection_residual"]]
        + [value["projection_residual"] for value in generated.values()]
    )
    variants = {"base": base, **generated}
    hard_gap = {
        name: summarize_expected_hard_gap(
            expected_hard_gap(
                value["probabilities"], value["adjacency"], value["node_mask"],
                value["target_degrees"], threshold=0.5,
                integer_degrees=value["integer_degrees"],
                realization_mode=trainer.model.config.hard_projection.mode,
            )
        )
        for name, value in variants.items()
    }
    evidence = {
        "all_converged": all(bool(value["projection_converged"].all()) for value in variants.values()),
        "max_degree_error": float(residuals.max()),
        "tolerance": trainer.model.config.projection.tolerance,
        "projection_min_iterations": trainer.model.config.projection.iterations,
        "projection_max_iterations": trainer.model.config.projection.max_iterations,
        "projection_check_interval": trainer.model.config.projection.check_interval,
        "projection_max_dual_step": trainer.model.config.projection.max_dual_step,
        "projection_continuation_min_step": trainer.model.config.projection.continuation_min_step,
        "projection_continuation_max_attempts": trainer.model.config.projection.continuation_max_attempts,
        "projection_continuation_max_rejections_without_progress": trainer.model.config.projection.continuation_max_rejections_without_progress,
        "projection_continuation_min_iterations": trainer.model.config.projection.continuation_min_iterations,
        "polarization_weight": trainer.config.loss.polarization,
        "continuation_used_graphs": int(torch.cat([value["projection_used_continuation"] for value in variants.values()]).sum()),
        "max_continuation_stages": int(torch.cat([value["projection_continuation_stages"] for value in variants.values()]).max()),
        "max_projection_iterations_used": int(torch.cat([value["projection_iterations_used"] for value in variants.values()]).max()),
        "max_raw_logit_abs": float(torch.cat([value["raw_logit_abs_max"] for value in variants.values()]).max()),
        "hard_realization_mode": trainer.model.config.hard_projection.mode,
        "max_hard_integer_degree_error": float(torch.cat([value["hard_integer_degree_error"] for value in variants.values()]).max()),
        "max_graphical_repair_steps": int(torch.cat([value["graphical_repair_steps"] for value in variants.values()]).max()),
        "mean_hard_transitivity_abs_error": float(torch.cat([value["transitivity_abs_error"] for value in variants.values()]).mean()),
        "max_hard_transitivity_abs_error": float(torch.cat([value["transitivity_abs_error"] for value in variants.values()]).max()),
        "max_triangle_swap_steps": int(torch.cat([value["triangle_swap_steps"] for value in variants.values()]).max()),
        "min_budget_shape_retention": float(torch.cat([value["budget_shape_retention"] for value in variants.values()]).min()),
        "min_budget_fractional_graphical_slack": float(torch.cat([value["budget_fractional_graphical_slack"] for value in variants.values()]).min()),
        "min_budget_reference_edge_margin": float(torch.cat([value["budget_reference_edge_margin"] for value in variants.values()]).min()),
        "expected_hard_gap": hard_gap,
    }
    if is_v24:
        before = torch.cat([value["local_closure_error_before"] for value in variants.values()])
        after = torch.cat([value["local_closure_error_after"] for value in variants.values()])
        drift = torch.cat([value["triangle_count_drift"] for value in variants.values()])
        steps = torch.cat([value["local_closure_swap_steps"] for value in variants.values()])
        evidence.update({
            "local_closure_intervention_eligible_graphs": local_intervention_eligible,
            "mean_local_closure_error_before": float(before.mean()),
            "mean_local_closure_error_after": float(after.mean()),
            "max_local_closure_error_after": float(after.max()),
            "mean_local_closure_improvement": float((before - after).mean()),
            "max_local_closure_swap_steps": int(steps.max()),
            "max_abs_triangle_count_drift": int(drift.abs().max()),
        })
    if is_v242:
        evidence["diagnostic_schema_version"] = DIAGNOSTIC_SCHEMA_VERSION
        dist_before = torch.cat([
            value["distributional_local_closure_error_before"] for value in variants.values()
        ])
        dist_after = torch.cat([
            value["distributional_local_closure_error_after"] for value in variants.values()
        ])
        evidence.update({
            "mean_distributional_local_closure_error_before": float(dist_before.mean()),
            "mean_distributional_local_closure_error_after": float(dist_after.mean()),
            "max_distributional_local_closure_error_after": float(dist_after.max()),
            "mean_distributional_local_closure_improvement": float((dist_before - dist_after).mean()),
        })
    return base, generated, evidence


def _train_scope(
    job: SCOPEJobSpec,
    records: Sequence[GraphRecord],
    *, device: str | torch.device,
    resume_from: Path | None,
    execution_options: SCOPEExecutionOptions | None,
):
    model_config = SCOPEConfig(
        projection_input_gauge=job.projection_input_gauge,
        projection_input_max_abs=job.projection_input_max_abs,
        projection_input_conditioning=job.projection_input_conditioning,
        projection=ProjectionConfig(
            iterations=job.projection_iterations,
            max_iterations=job.projection_max_iterations,
            check_interval=job.projection_check_interval,
            damping=job.projection_damping,
            max_dual_step=job.projection_max_dual_step,
            continuation_min_step=job.projection_continuation_min_step,
            continuation_max_attempts=job.projection_continuation_max_attempts,
            continuation_max_rejections_without_progress=job.projection_continuation_max_rejections_without_progress or 256,
            continuation_min_iterations=job.projection_continuation_min_iterations,
            tolerance=job.projection_tolerance,
        ),
        hard_projection=HardProjectionConfig(
            mode=job.hard_realization_mode,
            triangle_swap_rounds=job.hard_triangle_swap_rounds,
            triangle_candidate_edges=job.hard_triangle_candidate_edges,
            local_closure_swap_rounds=job.hard_local_closure_swap_rounds,
            local_closure_candidate_edges=job.hard_local_closure_candidate_edges,
            swap_rounds=job.hard_affinity_swap_rounds,
            swap_candidate_edges=job.hard_affinity_candidate_edges,
        ),
    )
    config = SCOPETrainingConfig(
        target_dataset=job.target,
        optimizer_steps=job.optimizer_steps,
        batch_size=job.batch_size,
        learning_rate=job.learning_rate,
        seed=job.seed,
        model=model_config,
        training_local_closure_redistribution=(
            job.training_local_closure_redistribution == "enabled"
        ),
        distributional_intervention_gradient_mode=(
            job.distributional_intervention_gradient_mode
        ),
        loss=SCOPELossWeights(
            local_closure=job.local_closure_loss_weight,
            local_closure_intervention=job.local_closure_intervention_weight,
        ) if job.hard_realization_mode in {
            "degree_clustering_dclr_feasible",
            "degree_clustering_distributional_dclr_feasible",
        } else SCOPELossWeights(),
    )
    options = execution_options or SCOPEExecutionOptions()
    execution_root = (
        Path(options.execution_directory)
        if options.execution_directory is not None
        else Path(job.output_directory)
    )
    telemetry = (
        RunTelemetry(
            execution_root,
            total_steps=job.optimizer_steps,
            config=ExecutionTelemetryConfig(enabled=True),
            protocol_hash=job.protocol_hash,
        )
        if options.telemetry_enabled
        else None
    )
    periodic_manager = (
        PeriodicCheckpointManager(
            execution_root / "checkpoints",
            config=PeriodicCheckpointConfig(
                enabled=True,
                interval_steps=options.checkpoint_interval_steps,
            ),
        )
        if options.checkpoint_interval_steps > 0
        else None
    )
    projection_failure_capture = (
        ProjectionFailureCapture(
            execution_root,
            config=ProjectionFailureCaptureConfig(enabled=True),
            protocol_hash=job.protocol_hash,
        )
        if options.projection_failure_capture_enabled
        else None
    )
    trainer = SCOPEDecoderTrainer(
        config,
        checkpoint_path=job.output_directory / "checkpoint.pt",
        device=device,
        telemetry=telemetry,
        periodic_checkpoint_manager=periodic_manager,
        projection_failure_capture=projection_failure_capture,
    )
    result = trainer.fit(
        records, role="fewshot_train", resume_from=resume_from,
    )
    base, interventions, projection = _generate_scope(trainer, records, job)
    return result, base, interventions, projection


def _train_legacy(
    job: SCOPEJobSpec, records: Sequence[GraphRecord], *, device: str | torch.device,
):
    torch.manual_seed(job.seed + 907)
    encoder = TargetResidualEncoder(input_dim=records[0].node_features.shape[1], hidden_dim=32, residual_dim=8)
    decoder = ExchangeablePlanResidualDecoder(
        PlanResidualDecoderConfig(plan_dim=21, residual_dim=8, max_nodes=186)
    )
    plans = _plans(records)
    config = PlanResidualTrainerConfig(
        target_dataset=job.target, optimizer_steps=job.optimizer_steps,
        batch_size=job.batch_size, learning_rate=job.learning_rate, seed=job.seed,
        max_nodes=186, bce_weight=1.0, kl_weight=0.01, density_weight=0.10,
        degree_weight=0.10, clustering_weight=0.10, spectrum_weight=0.10,
    )
    result = train_plan_residual(
        encoder=encoder, decoder=decoder, records=records, plans=plans, config=config,
        checkpoint_paths=build_plan_residual_checkpoint_paths(job.output_directory / "checkpoint"),
        device=device,
    )
    device_value = torch.device(device)
    encoder.eval(); decoder.eval()
    with torch.inference_mode():
        batch = collate_graphs(records, max_nodes=186).to(device_value)
        mu, logvar = encoder(batch)
        prior = TargetResidualPrior.from_posteriors(mu, logvar)
        cpu_prior = TargetResidualPrior(
            mean=prior.mean.detach().cpu(), logvar=prior.logvar.detach().cpu()
        )
        residual_generator = torch.Generator(device="cpu").manual_seed(job.seed + 211)
        residual = cpu_prior.sample(job.generated_graphs, generator=residual_generator)
        plan, counts, noise, _ = _shared_generation_inputs(
            job, records, plans, node_noise_dim=16,
        )
        output = decoder(plan.to(device_value), residual.to(device_value), counts.to(device_value), noise.to(device_value))
        mask = output.node_mask[:, :, None] & output.node_mask[:, None, :]
        mask &= ~torch.eye(186, dtype=torch.bool, device=device_value)[None]
        base = {
            "adjacency": ((output.probabilities >= 0.5) & mask).cpu(),
            "probabilities": output.probabilities.cpu(),
            "node_mask": output.node_mask.cpu(),
        }
    return result, base, {}, {"all_converged": True, "legacy_not_projected": True}


def _verify_realization(base: dict[str, Tensor], threshold: float) -> None:
    mask = active_pair_mask(base["node_mask"])
    if not torch.equal(base["adjacency"], base["adjacency"].transpose(1, 2)):
        raise RuntimeError("generated adjacency is not symmetric")
    if torch.any(base["adjacency"] & ~mask):
        raise RuntimeError("generated adjacency violates simple-graph support")
    if "integer_degrees" in base:
        hard_degrees = base["adjacency"].to(torch.long).sum(dim=-1)
        if not torch.equal(hard_degrees, base["integer_degrees"]):
            raise RuntimeError("degree-feasible realization failed")
    else:
        expected = (base["probabilities"] >= threshold) & mask
        if threshold != 0.5 or not torch.equal(base["adjacency"], expected):
            raise RuntimeError("strict threshold identity failed")


def run_scope_job(
    job: SCOPEJobSpec,
    *,
    records: Sequence[GraphRecord] | None = None,
    device: str | torch.device = "cpu",
    resume_from: Path | None = None,
    execution_options: SCOPEExecutionOptions | None = None,
) -> Path:
    root = Path(job.output_directory)
    if root.exists():
        raise FileExistsError(f"immutable SCOPE output already exists: {root}")
    root.mkdir(parents=True)
    started = time.perf_counter()
    try:
        evidence = tuple(records) if records is not None else _load_sealed_records(job)
        if not evidence or any(record.dataset_id != job.target for record in evidence):
            raise ValueError("runner accepts only target fewshot_train evidence")
        fold_records = tuple(
            SimpleNamespace(graph_id=record.graph_id, role="fewshot_train")
            for record in evidence
        )
        folds = build_inner_folds(fold_records, seed=job.seed)
        if job.method == "scope_target_only":
            training, base, interventions, projection = _train_scope(
                job, evidence, device=device, resume_from=resume_from,
                execution_options=execution_options,
            )
        elif job.method == "legacy_target_only":
            options = execution_options or SCOPEExecutionOptions()
            if (
                options.telemetry_enabled
                or options.checkpoint_interval_steps > 0
                or options.execution_directory is not None
                or options.projection_failure_capture_enabled
            ):
                raise ValueError("v246 execution options are supported only for scope_target_only")
            if resume_from is not None:
                raise ValueError("legacy resume requires its native Gate C runner")
            training, base, interventions, projection = _train_legacy(
                job, evidence, device=device,
            )
        else:
            raise ValueError("unknown SCOPE mechanism method")
        _verify_realization(base, job.threshold)
        for intervention in interventions.values():
            _verify_realization(intervention, job.threshold)
        tensor_payload = {**base, "interventions": interventions}
        torch.save(tensor_payload, root / "generated_graphs.pt")
        hashes = {
            "base": _tensor_hash(base["probabilities"]),
            **{
                name: _tensor_hash(value["probabilities"])
                for name, value in interventions.items()
            },
        }
        shared_noise_hash = _canonical_hash(
            {"paired_cell_identity": job.paired_cell_identity, "seed": job.seed}
        )
        provenance = {
            **_job_payload(job),
            "optimizer_step": training.optimizer_step,
            "training_config_hash": training.config_hash,
            "training_evidence_hash": training.evidence_hash,
            "inner_fold_hashes": [fold.split_hash for fold in folds],
            "intervention_tensor_hashes": hashes,
            "shared_noise_hashes": {name: shared_noise_hash for name in hashes},
            "validation_access_count": 0,
            "test_access_count": 0,
            "source_access_count": 0,
            "forbidden_postprocess_count": 0,
            "training_seconds": time.perf_counter() - started,
        }
        if job.hard_realization_mode in {
            "degree_clustering_dclr_feasible",
            "degree_clustering_distributional_dclr_feasible",
        }:
            provenance["dclr_search_implementation_version"] = DCLR_SEARCH_IMPLEMENTATION_VERSION
            provenance["training_local_closure_redistribution"] = job.training_local_closure_redistribution
        if job.hard_realization_mode == "degree_clustering_distributional_dclr_feasible":
            provenance["distributional_dclr_implementation_version"] = DISTRIBUTIONAL_DCLR_IMPLEMENTATION_VERSION
            provenance["diagnostic_schema_version"] = DIAGNOSTIC_SCHEMA_VERSION
        (root / "projection_evidence.json").write_text(
            json.dumps(projection, indent=2, sort_keys=True) + "\n"
        )
        (root / "provenance.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n"
        )
        (root / "ACCEPTED.json").write_text(
            json.dumps({"config_hash": job.config_hash, "status": "accepted"}, indent=2, sort_keys=True) + "\n"
        )
        return root
    except Exception as error:
        (root / "FAILURE.json").write_text(
            json.dumps({"error_type": type(error).__name__, "message": str(error)}, indent=2, sort_keys=True) + "\n"
        )
        raise


def write_stage_manifest(
    path: Path, *, protocol: SCOPEMechanismProtocol, runs: Sequence[Path], jobs: Sequence[SCOPEJobSpec],
) -> Path:
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(f"stage manifest already exists: {destination}")
    payload = {
        "protocol_version": protocol.protocol_version,
        "job_count": len(jobs),
        "accepted_runs": [str(path) for path in runs],
        "config_hashes": [job.config_hash for job in jobs],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return destination


__all__ = [
    "SCOPEExecutionOptions", "dry_run_manifest", "run_scope_job",
    "sample_paired_plan_counts", "write_stage_manifest",
]
