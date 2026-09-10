from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import random
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn

from topogenfound.data.graph_batch import GraphRecord, collate_graphs
from topogenfound.structural.topology_plan_v4 import compute_topology_plan_v4

from .decoder import SCOPEConfig, SCOPEDecoder, target_transitivity_from_plan
from .interventions import (
    build_distributional_local_closure_intervention,
    build_local_closure_intervention,
    build_training_interventions,
)
from .objective import SCOPELossWeights, scope_objective
from .telemetry import RunTelemetry
from .projection import ProjectionConvergenceError
from .projection_failure_capture import ProjectionFailureCapture
from .checkpointing import PeriodicCheckpointManager, sha256_file
from .local_closure import (
    batch_distributional_local_closure_controls,
    batch_local_closure_controls,
    distributional_local_closure_control_from_adjacency,
    local_closure_control_from_adjacency,
    supported_degree_strata,
)


_CHECKPOINT_SCHEMA = {
    "schema_version", "model_family", "config", "config_hash", "evidence_hash",
    "control_hash", "model_state", "optimizer_state", "optimizer_step", "trace",
    "batch_sequence", "batch_generator_state", "residual_generator_state",
    "node_noise_generator_state", "python_rng_state", "numpy_rng_state",
    "torch_rng_state", "cuda_rng_states", "validation_access_count",
    "test_access_count", "source_access_count",
}


@dataclass(frozen=True)
class SCOPETrainingConfig:
    target_dataset: str
    optimizer_steps: int = 1500
    batch_size: int = 8
    learning_rate: float = 0.001
    seed: int = 42
    model: SCOPEConfig = field(default_factory=SCOPEConfig)
    loss: SCOPELossWeights = field(default_factory=SCOPELossWeights)
    training_local_closure_redistribution: bool = True
    distributional_intervention_gradient_mode: str = "relative"

    def __post_init__(self) -> None:
        if not self.target_dataset.strip():
            raise ValueError("target_dataset must not be empty")
        if self.optimizer_steps < 1 or self.batch_size < 1:
            raise ValueError("optimizer_steps and batch_size must be positive")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.distributional_intervention_gradient_mode not in {
            "relative",
            "absolute_alignment_surrogate",
        }:
            raise ValueError(
                "unsupported distributional intervention gradient mode"
            )
        if (
            self.distributional_intervention_gradient_mode
            == "absolute_alignment_surrogate"
            and self.model.hard_projection.mode
            != "degree_clustering_distributional_dclr_feasible"
        ):
            raise ValueError(
                "absolute-alignment surrogate requires distributional DCLR mode"
            )
        if (
            self.distributional_intervention_gradient_mode
            == "absolute_alignment_surrogate"
            and self.model.projection_input_gauge
            != "node_additive_zero_row"
        ):
            raise ValueError(
                "absolute-alignment surrogate requires node-additive gauge fixing"
            )
        if (
            self.distributional_intervention_gradient_mode
            == "absolute_alignment_surrogate"
            and self.model.projection_input_max_abs != 16.0
        ):
            raise ValueError(
                "absolute-alignment surrogate requires projection input max abs 16.0"
            )


@dataclass(frozen=True)
class SCOPETrainingResult:
    optimizer_step: int
    trace: tuple[dict[str, float], ...]
    model_state: dict[str, Tensor]
    batch_sequence_hash: str
    config_hash: str
    evidence_hash: str
    control_hash: str
    checkpoint_path: Path
    validation_access_count: int = 0
    test_access_count: int = 0
    source_access_count: int = 0


class _ResidualPosterior(nn.Module):
    def __init__(self, plan_dim: int, residual_dim: int) -> None:
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(plan_dim, 32), nn.Tanh())
        self.mu = nn.Linear(32, residual_dim)
        self.logvar = nn.Linear(32, residual_dim)

    def forward(self, plan: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.shared(plan)
        return self.mu(hidden), self.logvar(hidden).clamp(-8.0, 8.0)


def _canonical_hash(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _model_identity(config: SCOPETrainingConfig) -> tuple[int, str]:
    if (
        config.distributional_intervention_gradient_mode
        == "absolute_alignment_surrogate"
        and config.model.projection_input_conditioning
        == "elementwise_clamp"
    ):
        return (
            13,
            "scope_v2_4_16_elementwise_clipped_distributional_intervention",
        )
    v2416_projection_conditioning = (
        config.model.projection_input_gauge == "node_additive_zero_row"
        and config.model.projection_input_max_abs == 16.0
        and config.model.projection_input_conditioning == "elementwise_clamp"
    )
    if v2416_projection_conditioning:
        if config.model.hard_projection.mode == "degree_feasible":
            return (
                14,
                "scope_v2_4_16_ablation_no_clustering_aware_realization",
            )
        if config.model.hard_projection.mode == "degree_clustering_feasible":
            return (
                15,
                "scope_v2_4_16_ablation_global_transitivity",
            )
        if (
            config.model.hard_projection.mode
            == "degree_clustering_dclr_feasible"
            and not config.training_local_closure_redistribution
        ):
            return (
                16,
                "scope_v2_4_16_ablation_mean_dclr_train_stage_a",
            )
    if (
        config.distributional_intervention_gradient_mode
        == "absolute_alignment_surrogate"
    ):
        return (
            12,
            "scope_v2_4_15_gradient_conditioned_distributional_intervention",
        )
    if config.model.hard_projection.mode == "degree_clustering_distributional_dclr_feasible":
        return 11, "scope_v2_4_2_distributional_dclr"
    if (
        config.model.hard_projection.mode == "degree_clustering_dclr_feasible"
        and not config.training_local_closure_redistribution
    ):
        return 10, "scope_v2_4_1_dclr_train_stage_a"
    if config.model.hard_projection.mode == "degree_clustering_dclr_feasible":
        return 9, "scope_v2_4_dclr"
    return 8, "scope_v2_3_3_symmetry_preserving_projection"


def scope_training_config_hash(config: SCOPETrainingConfig) -> str:
    _, family = _model_identity(config)
    payload = asdict(config)
    if config.model.projection_input_gauge == "none":
        payload["model"].pop("projection_input_gauge")
    if config.model.projection_input_max_abs is None:
        payload["model"].pop("projection_input_max_abs")
    if config.model.projection_input_conditioning == "uniform_graph_scale":
        payload["model"].pop("projection_input_conditioning")
    if config.distributional_intervention_gradient_mode == "relative":
        payload.pop("distributional_intervention_gradient_mode")
    return _canonical_hash({"model_family": family, "config": payload})


def _tensor_hash(tensors: Sequence[Tensor]) -> str:
    digest = sha256()
    for tensor in tensors:
        value = tensor.detach().cpu().contiguous()
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _evidence_hash(records: Sequence[GraphRecord]) -> str:
    digest = sha256()
    for record in records:
        digest.update(record.dataset_id.encode())
        digest.update(b"\0")
        digest.update(record.graph_id.encode())
        digest.update(b"\0")
        for tensor in (record.adjacency, record.node_features):
            digest.update(_tensor_hash((tensor,)).encode())
    return digest.hexdigest()


def _numpy_state_payload() -> dict[str, object]:
    name, state, position, has_gauss, cached = np.random.get_state()
    return {"name": name, "state": torch.from_numpy(state.copy()), "position": position,
            "has_gauss": has_gauss, "cached": cached}


def save_scope_checkpoint(path: Path, payload: dict[str, object]) -> None:
    if set(payload) != _CHECKPOINT_SCHEMA:
        raise ValueError("SCOPE checkpoint schema mismatch")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_scope_checkpoint(path: Path, *, map_location: str | torch.device = "cpu") -> dict[str, object]:
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or set(payload) != _CHECKPOINT_SCHEMA:
        raise ValueError("SCOPE checkpoint schema mismatch")
    identity = (payload["schema_version"], payload["model_family"])
    if identity not in {
        (8, "scope_v2_3_3_symmetry_preserving_projection"),
        (9, "scope_v2_4_dclr"),
        (10, "scope_v2_4_1_dclr_train_stage_a"),
        (11, "scope_v2_4_2_distributional_dclr"),
        (
            12,
            "scope_v2_4_15_gradient_conditioned_distributional_intervention",
        ),
        (
            13,
            "scope_v2_4_16_elementwise_clipped_distributional_intervention",
        ),
    }:
        raise ValueError("SCOPE checkpoint family/schema mismatch")
    if payload["validation_access_count"] != 0 or payload["test_access_count"] != 0 or payload["source_access_count"] != 0:
        raise ValueError("SCOPE checkpoint records unauthorized access")
    return payload


def _scope_checkpoint_payload(
    *,
    config: SCOPETrainingConfig,
    config_hash: str,
    evidence_hash: str,
    control_hash: str,
    module: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    trace: Sequence[dict[str, float]],
    batch_sequence: Sequence[str],
    batch_generator: torch.Generator,
    residual_generator: torch.Generator,
    node_generator: torch.Generator,
    saved_python_state,
    saved_numpy_state,
    saved_torch_state: Tensor,
) -> dict[str, object]:
    schema_version, model_family = _model_identity(config)
    return {
        "schema_version": schema_version,
        "model_family": model_family,
        "config": asdict(config),
        "config_hash": config_hash,
        "evidence_hash": evidence_hash,
        "control_hash": control_hash,
        "model_state": module.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "optimizer_step": int(step),
        "trace": list(trace),
        "batch_sequence": list(batch_sequence),
        "batch_generator_state": batch_generator.get_state(),
        "residual_generator_state": residual_generator.get_state(),
        "node_noise_generator_state": node_generator.get_state(),
        "python_rng_state": saved_python_state,
        "numpy_rng_state": saved_numpy_state,
        "torch_rng_state": saved_torch_state,
        "cuda_rng_states": [],
        "validation_access_count": 0,
        "test_access_count": 0,
        "source_access_count": 0,
    }


class SCOPEDecoderTrainer:
    def __init__(
        self,
        config: SCOPETrainingConfig,
        *,
        checkpoint_path: Path,
        model: SCOPEDecoder | None = None,
        device: str | torch.device = "cpu",
        telemetry: RunTelemetry | None = None,
        periodic_checkpoint_manager: PeriodicCheckpointManager | None = None,
        projection_failure_capture: ProjectionFailureCapture | None = None,
    ) -> None:
        self.config = config
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        self.telemetry = telemetry
        self.periodic_checkpoint_manager = periodic_checkpoint_manager
        self.projection_failure_capture = projection_failure_capture
        if model is None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(config.seed)
                model = SCOPEDecoder(config.model)
        self.model = model
        self._projection_failure_capture_handle = (
            self.projection_failure_capture.attach(self.model.projection)
            if self.projection_failure_capture is not None
            else None
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed + 17)
            self.posterior = _ResidualPosterior(config.model.plan_dim, config.model.residual_dim)

    def _run_observed_role(
        self,
        *,
        step: int,
        role: str,
        batch_graph_ids: Sequence[str],
        timings: dict[str, float],
        fn,
    ):
        capture = self.projection_failure_capture
        if capture is not None:
            capture.enter_role(
                step=step,
                role=role,
                batch_graph_ids=batch_graph_ids,
            )

        if self.telemetry is None:
            try:
                output = fn()
            except ProjectionConvergenceError as error:
                if capture is not None:
                    capture.record_failure(error)
                raise
            except Exception:
                if capture is not None:
                    capture.abort_role()
                raise
            if capture is not None:
                capture.record_success(output.projection)
            return output

        started = self.telemetry.enter_role(
            step=step,
            role=role,
            batch_graph_ids=batch_graph_ids,
        )
        try:
            output = fn()
        except ProjectionConvergenceError as error:
            if capture is not None:
                capture.record_failure(error)
            raise
        except Exception:
            if capture is not None:
                capture.abort_role()
            raise

        projection = output.projection
        timings[role] = self.telemetry.exit_role(
            step=step,
            role=role,
            started_at=started,
            projection_summary={
                "iterations": int(projection.iterations),
                "max_degree_residual": float(
                    projection.max_degree_residual.detach().max().cpu()
                ),
                "used_continuation": (
                    None
                    if projection.used_continuation is None
                    else bool(
                        projection.used_continuation.detach().any().cpu()
                    )
                ),
                "continuation_stages": (
                    None
                    if projection.continuation_stages is None
                    else int(
                        projection.continuation_stages.detach().max().cpu()
                    )
                ),
            },
        )
        if capture is not None:
            capture.record_success(projection)
        return output

    def _validate_records(self, records: Sequence[GraphRecord], role: str) -> None:
        if role != "fewshot_train":
            raise ValueError("SCOPE trainer accepts only role='fewshot_train'")
        if not records:
            raise ValueError("fewshot_train records must not be empty")
        ids = []
        for record in records:
            record.validate()
            if record.dataset_id != self.config.target_dataset:
                raise ValueError("fewshot_train contains a non-target dataset")
            if not 2 <= record.num_nodes <= self.config.model.max_nodes:
                raise ValueError("fewshot_train graph exceeds model support")
            ids.append(record.graph_id)
        if len(ids) != len(set(ids)):
            raise ValueError("fewshot_train graph IDs must be unique")

    def fit(
        self,
        records: Sequence[GraphRecord],
        *,
        role: str,
        resume_from: Path | None,
        stop_after_steps: int | None = None,
    ) -> SCOPETrainingResult:
        self._validate_records(records, role)
        terminal = self.config.optimizer_steps if stop_after_steps is None else stop_after_steps
        if not 1 <= terminal <= self.config.optimizer_steps:
            raise ValueError("stop_after_steps is outside the fixed budget")
        caller_torch_state = torch.random.get_rng_state().clone()
        caller_python_state = random.getstate()
        caller_numpy_state = np.random.get_state()
        try:
            return self._fit(records, resume_from=resume_from, terminal=terminal,
                             saved_torch_state=caller_torch_state,
                             saved_python_state=caller_python_state,
                             saved_numpy_state=_numpy_state_payload())
        finally:
            torch.random.set_rng_state(caller_torch_state)
            random.setstate(caller_python_state)
            np.random.set_state(caller_numpy_state)

    def _fit(self, records, *, resume_from, terminal, saved_torch_state, saved_python_state, saved_numpy_state):
        module = nn.ModuleDict({"decoder": self.model, "posterior": self.posterior}).to(self.device)
        optimizer = torch.optim.Adam(module.parameters(), lr=self.config.learning_rate)
        batch_generator = torch.Generator(device="cpu").manual_seed(self.config.seed + 1001)
        residual_generator = torch.Generator(device="cpu").manual_seed(self.config.seed + 211)
        node_generator = torch.Generator(device="cpu").manual_seed(self.config.seed + 3077)
        config_hash = scope_training_config_hash(self.config)
        evidence_hash = _evidence_hash(records)
        plans = torch.stack([
            compute_topology_plan_v4(record.adjacency).values[0] for record in records
        ]).to(dtype=torch.float32)
        local_mode = self.config.model.hard_projection.mode in {
            "degree_clustering_dclr_feasible",
            "degree_clustering_distributional_dclr_feasible",
        }
        distributional_mode = (
            self.config.model.hard_projection.mode
            == "degree_clustering_distributional_dclr_feasible"
        )
        local_controls = (
            [local_closure_control_from_adjacency(record.adjacency) for record in records]
            if local_mode else None
        )
        distributional_controls = (
            [distributional_local_closure_control_from_adjacency(record.adjacency) for record in records]
            if distributional_mode else None
        )
        hash_tensors = [plans]
        if local_controls is not None:
            hash_tensors.extend((
                torch.stack([item.residuals for item in local_controls]),
                torch.stack([item.active_mask for item in local_controls]),
            ))
        if distributional_controls is not None:
            hash_tensors.extend((
                torch.stack([item.histogram for item in distributional_controls]),
                torch.stack([item.active_mask for item in distributional_controls]),
            ))
        control_hash = _tensor_hash(tuple(hash_tensors))
        step = 0
        trace: list[dict[str, float]] = []
        batch_sequence: list[str] = []
        if resume_from is not None:
            payload = load_scope_checkpoint(resume_from, map_location=self.device)
            for name, expected in (("config_hash", config_hash), ("evidence_hash", evidence_hash), ("control_hash", control_hash)):
                if payload[name] != expected:
                    raise ValueError(f"resume {name} mismatch")
            module.load_state_dict(payload["model_state"], strict=True)
            optimizer.load_state_dict(payload["optimizer_state"])
            batch_generator.set_state(payload["batch_generator_state"].cpu())
            residual_generator.set_state(payload["residual_generator_state"].cpu())
            node_generator.set_state(payload["node_noise_generator_state"].cpu())
            step = int(payload["optimizer_step"])
            trace = [dict(row) for row in payload["trace"]]
            batch_sequence = list(payload["batch_sequence"])
        if step > terminal:
            raise ValueError("resume checkpoint is beyond the requested terminal step")
        module.train()
        if self.telemetry is not None:
            self.telemetry.training_started(completed_step=step)
        while step < terminal:
            take = min(self.config.batch_size, len(records))
            indices = torch.randperm(len(records), generator=batch_generator)[:take]
            selected = [records[int(index)] for index in indices]
            graph_ids = [record.graph_id for record in selected]
            role_timings: dict[str, float] = {}
            batch = collate_graphs(selected, max_nodes=self.config.model.max_nodes).to(self.device)
            batch_plans = plans[indices].to(self.device)
            mu, logvar = self.posterior(batch_plans)
            epsilon = torch.randn(mu.shape, generator=residual_generator, dtype=mu.dtype).to(self.device)
            residual = mu + torch.exp(0.5 * logvar) * epsilon
            noise = torch.randn(
                (take, self.config.model.max_nodes, self.config.model.node_noise_dim),
                generator=node_generator, dtype=batch_plans.dtype,
            ).to(self.device)
            interventions = build_training_interventions(batch_plans, residual)
            baseline_closure = None
            low_closure = None
            high_closure = None
            local_changed = None
            baseline_distributional = None
            distributional_changed = None
            if local_controls is not None:
                selected_controls = [local_controls[int(index)] for index in indices]
                baseline_closure = batch_local_closure_controls(
                    selected_controls,
                    target_transitivity=target_transitivity_from_plan(batch_plans),
                    dtype=batch_plans.dtype,
                    device=self.device,
                )
                low_closure = batch_local_closure_controls(
                    selected_controls,
                    target_transitivity=target_transitivity_from_plan(interventions.density_low),
                    dtype=batch_plans.dtype,
                    device=self.device,
                )
                high_closure = batch_local_closure_controls(
                    selected_controls,
                    target_transitivity=target_transitivity_from_plan(interventions.density_high),
                    dtype=batch_plans.dtype,
                    device=self.device,
                )
            if distributional_controls is not None:
                selected_distributional = [
                    distributional_controls[int(index)] for index in indices
                ]
                baseline_distributional = batch_distributional_local_closure_controls(
                    selected_distributional,
                    dtype=batch_plans.dtype,
                    device=self.device,
                )
            output = self._run_observed_role(
                step=step + 1,
                role="forward_baseline",
                batch_graph_ids=graph_ids,
                timings=role_timings,
                fn=lambda: self.model(
                    batch_plans, residual, batch.num_nodes, noise, local_closure=baseline_closure,
                    distributional_closure=baseline_distributional,
                    apply_local_closure_redistribution=self.config.training_local_closure_redistribution,
                ),
            )
            low_density_output = self._run_observed_role(
                step=step + 1,
                role="forward_density_low",
                batch_graph_ids=graph_ids,
                timings=role_timings,
                fn=lambda: self.model(
                    interventions.density_low, residual, batch.num_nodes, noise, local_closure=low_closure,
                    distributional_closure=baseline_distributional,
                    apply_local_closure_redistribution=self.config.training_local_closure_redistribution,
                ),
            )
            high_density_output = self._run_observed_role(
                step=step + 1,
                role="forward_density_high",
                batch_graph_ids=graph_ids,
                timings=role_timings,
                fn=lambda: self.model(
                    interventions.density_high, residual, batch.num_nodes, noise, local_closure=high_closure,
                    distributional_closure=baseline_distributional,
                    apply_local_closure_redistribution=self.config.training_local_closure_redistribution,
                ),
            )
            degree_output = self._run_observed_role(
                step=step + 1,
                role="forward_degree_changed",
                batch_graph_ids=graph_ids,
                timings=role_timings,
                fn=lambda: self.model(
                    interventions.degree_changed, residual, batch.num_nodes, noise, local_closure=baseline_closure,
                    distributional_closure=baseline_distributional,
                    apply_local_closure_redistribution=self.config.training_local_closure_redistribution,
                ),
            )
            residual_output = self._run_observed_role(
                step=step + 1,
                role="forward_residual_changed",
                batch_graph_ids=graph_ids,
                timings=role_timings,
                fn=lambda: self.model(
                    batch_plans, interventions.residual_changed, batch.num_nodes, noise, local_closure=baseline_closure,
                    distributional_closure=baseline_distributional,
                    apply_local_closure_redistribution=self.config.training_local_closure_redistribution,
                ),
            )
            local_output = None
            if baseline_distributional is not None:
                supported = supported_degree_strata(output.target_degrees, output.node_mask)
                candidate = build_distributional_local_closure_intervention(
                    baseline_distributional, supported_mask=supported
                )
                if bool(((candidate.target_histogram - baseline_distributional.target_histogram).abs() > 1e-9).any()):
                    distributional_changed = candidate
                    local_output = self._run_observed_role(
                        step=step + 1,
                        role="forward_distributional_closure",
                        batch_graph_ids=graph_ids,
                        timings=role_timings,
                        fn=lambda: self.model(
                            batch_plans, residual, batch.num_nodes, noise,
                            local_closure=baseline_closure,
                            distributional_closure=distributional_changed,
                            apply_local_closure_redistribution=self.config.training_local_closure_redistribution,
                        ),
                    )
            elif baseline_closure is not None:
                supported = supported_degree_strata(output.target_degrees, output.node_mask)
                informative = baseline_closure.active_mask & supported
                if bool((informative.sum(dim=1) >= 2).any()):
                    candidate = build_local_closure_intervention(
                        baseline_closure, supported_mask=supported
                    )
                    if bool(((candidate.target_clustering - baseline_closure.target_clustering).abs() > 1e-9).any()):
                        local_changed = candidate
                        local_output = self._run_observed_role(
                            step=step + 1,
                            role="forward_local_closure",
                            batch_graph_ids=graph_ids,
                            timings=role_timings,
                            fn=lambda: self.model(
                                batch_plans, residual, batch.num_nodes, noise, local_closure=local_changed,
                                apply_local_closure_redistribution=self.config.training_local_closure_redistribution,
                            ),
                        )
            kl = -0.5 * torch.mean(1.0 + logvar - mu.square() - logvar.exp())
            loss = scope_objective(
                output,
                batch_plans,
                self.config.loss,
                low_density=low_density_output,
                high_density=high_density_output,
                degree_pair=(output, degree_output),
                residual_pair=(output, residual_output),
                local_closure_pair=(
                    None
                    if local_output is None or baseline_distributional is not None
                    else (output, local_output)
                ),
                distributional_closure_pair=(
                    None
                    if local_output is None or baseline_distributional is None
                    else (output, local_output)
                ),
                residual_kl=kl,
                distributional_intervention_gradient_mode=(
                    self.config.distributional_intervention_gradient_mode
                ),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.total.backward()
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all() for parameter in module.parameters()):
                raise FloatingPointError("SCOPE training gradient is nonfinite")
            optimizer.step()
            step += 1
            batch_sequence.extend(record.graph_id for record in selected)
            trace_row = {
                "step": float(step),
                "total": float(loss.total.detach()),
                **{name: float(value.detach()) for name, value in loss.components.items()},
                **{
                    f"grad_{name}": float(value.detach())
                    for name, value in loss.effective_gradients.items()
                },
            }
            trace.append(trace_row)
            if self.telemetry is not None:
                self.telemetry.complete_step(
                    step=step,
                    batch_graph_ids=graph_ids,
                    timings=role_timings,
                    loss_total=trace_row["total"],
                    loss_components={
                        name: trace_row[name]
                        for name in loss.components
                    },
                )
            if (
                self.periodic_checkpoint_manager is not None
                and self.periodic_checkpoint_manager.should_checkpoint(step)
            ):
                periodic_payload = _scope_checkpoint_payload(
                    config=self.config,
                    config_hash=config_hash,
                    evidence_hash=evidence_hash,
                    control_hash=control_hash,
                    module=module,
                    optimizer=optimizer,
                    step=step,
                    trace=trace,
                    batch_sequence=batch_sequence,
                    batch_generator=batch_generator,
                    residual_generator=residual_generator,
                    node_generator=node_generator,
                    saved_python_state=saved_python_state,
                    saved_numpy_state=saved_numpy_state,
                    saved_torch_state=saved_torch_state,
                )
                periodic_path = self.periodic_checkpoint_manager.save(
                    step=step,
                    payload=periodic_payload,
                )
                if self.telemetry is not None:
                    self.telemetry.checkpoint_created(
                        step=step,
                        path=periodic_path,
                        sha256=sha256_file(periodic_path),
                    )
        payload = _scope_checkpoint_payload(
            config=self.config,
            config_hash=config_hash,
            evidence_hash=evidence_hash,
            control_hash=control_hash,
            module=module,
            optimizer=optimizer,
            step=step,
            trace=trace,
            batch_sequence=batch_sequence,
            batch_generator=batch_generator,
            residual_generator=residual_generator,
            node_generator=node_generator,
            saved_python_state=saved_python_state,
            saved_numpy_state=saved_numpy_state,
            saved_torch_state=saved_torch_state,
        )
        save_scope_checkpoint(self.checkpoint_path, payload)
        if self.telemetry is not None:
            self.telemetry.training_completed(step=step)
        state = {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}
        return SCOPETrainingResult(
            optimizer_step=step, trace=tuple(trace), model_state=state,
            batch_sequence_hash=_canonical_hash(batch_sequence), config_hash=config_hash,
            evidence_hash=evidence_hash, control_hash=control_hash, checkpoint_path=self.checkpoint_path,
        )
