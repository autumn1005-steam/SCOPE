"""Strict fixed-budget V4 Gate C planning and one-cell execution."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import time
from typing import Mapping, Sequence

import torch
from torch import Tensor

from topogenfound.data.graph_batch import GraphRecord, collate_graphs
from topogenfound.data.partitions import TrainGraphView
from topogenfound.evaluation.evaluator import EvaluationConfig, evaluate_generated_graphs
from topogenfound.generation.strict import GeneratedGraphBatch
from topogenfound.generation.v4_gate_c_priors import (
    GATE_C_CONFIGURATIONS,
    build_gate_c_plan_prior,
    build_shared_target_state,
)
from topogenfound.generation.v4_strict_protocol import (
    FrozenEvaluationSupport,
    V4StrictProtocol,
    discretize_strict_logits,
)
from topogenfound.models.plan_residual_generator import (
    ExchangeablePlanResidualDecoder,
    PlanResidualDecoderConfig,
    TargetResidualEncoder,
    TargetResidualPrior,
)
from topogenfound.selection.v4_abstention_policy import AbstentionDecision
from topogenfound.structural.topology_plan_v4 import compute_topology_plan_v4
from topogenfound.training.plan_residual_trainer import (
    PlanResidualTrainerConfig,
    build_plan_residual_checkpoint_paths,
    plan_residual_config_hash,
    train_plan_residual,
)
from topogenfound.training.plan_consistency import soft_plan_statistics


def _canonical_hash(payload: object) -> str:
    return sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _tensor_hash(value: Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    digest = sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(str(tuple(tensor.shape)).encode("ascii"))
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _state_hash(module: torch.nn.Module) -> str:
    digest = sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(_tensor_hash(value).encode("ascii"))
    return digest.hexdigest()


@dataclass(frozen=True)
class GateCProtocol:
    targets: tuple[str, ...]
    fewshot_ratios: tuple[float, ...]
    seeds: tuple[int, ...]
    optimizer_steps: int
    batch_size: int
    learning_rate: float
    generated_graphs: int
    input_dim: int
    hidden_dim: int
    residual_dim: int
    max_nodes: int
    node_noise_dim: int
    context_dim: int
    node_hidden_dim: int
    pair_hidden_dim: int
    bce_weight: float
    kl_weight: float
    density_weight: float
    degree_weight: float
    clustering_weight: float
    spectrum_weight: float
    inner_audit_fraction: float
    evaluation_support: FrozenEvaluationSupport
    protocol_version: str = "v4-gate-c-plan-residual-v1"
    threshold: float = 0.5
    source_role: str = "train"
    target_role: str = "fewshot_train"

    def __post_init__(self) -> None:
        if self.targets != ("AIDS", "MSRC_21C", "PTC_FR"):
            raise ValueError("Gate C targets differ from the frozen matrix")
        if self.fewshot_ratios != (0.10, 0.25):
            raise ValueError("Gate C few-shot ratios differ from the frozen matrix")
        if self.seeds != (42, 43, 44):
            raise ValueError("Gate C seeds differ from the frozen matrix")
        if self.source_role != "train" or self.target_role != "fewshot_train":
            raise ValueError("Gate C roles violate the train-only protocol")
        if self.threshold != 0.5:
            raise ValueError("Gate C threshold must remain exactly 0.5")
        if not isinstance(self.evaluation_support, FrozenEvaluationSupport):
            raise TypeError("accepted frozen evaluation support is required")
        if self.evaluation_support.evaluation_degree_width < self.max_nodes:
            raise ValueError("evaluation_degree_width is smaller than legal degree support")
        for name in (
            "optimizer_steps",
            "batch_size",
            "generated_graphs",
            "input_dim",
            "hidden_dim",
            "residual_dim",
            "max_nodes",
            "node_noise_dim",
            "context_dim",
            "node_hidden_dim",
            "pair_hidden_dim",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0.0 < self.inner_audit_fraction < 0.5:
            raise ValueError("inner_audit_fraction must lie in (0,0.5)")
        for name in (
            "learning_rate",
            "bce_weight",
            "kl_weight",
            "density_weight",
            "degree_weight",
            "clustering_weight",
            "spectrum_weight",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

    @classmethod
    def frozen(cls, support: FrozenEvaluationSupport) -> "GateCProtocol":
        return cls(
            targets=("AIDS", "MSRC_21C", "PTC_FR"),
            fewshot_ratios=(0.10, 0.25),
            seeds=(42, 43, 44),
            optimizer_steps=500,
            batch_size=8,
            learning_rate=1e-3,
            generated_graphs=256,
            input_dim=1,
            hidden_dim=64,
            residual_dim=8,
            max_nodes=186,
            node_noise_dim=16,
            context_dim=48,
            node_hidden_dim=32,
            pair_hidden_dim=64,
            bce_weight=1.0,
            kl_weight=0.01,
            density_weight=0.10,
            degree_weight=0.10,
            clustering_weight=0.10,
            spectrum_weight=0.10,
            inner_audit_fraction=0.20,
            evaluation_support=support,
        )


def gate_c_protocol_hash(protocol: GateCProtocol) -> str:
    if not isinstance(protocol, GateCProtocol):
        raise TypeError("protocol must be GateCProtocol")
    return _canonical_hash(asdict(protocol))


@dataclass(frozen=True)
class GateCJobSpec:
    target_name: str
    fewshot_ratio: float
    seed: int
    configuration: str
    output_directory: Path

    @property
    def identity(self) -> tuple[str, float, int, str]:
        return (
            self.target_name,
            self.fewshot_ratio,
            self.seed,
            self.configuration,
        )


@dataclass(frozen=True)
class GateCCellResult:
    job_count: int
    optimizer_steps: int
    shared_initialization_hash: str
    shared_target_state_hash: str
    config_hashes: tuple[str, ...]
    mechanism_evidence: dict[str, float]
    excluded_source_graph_ids: dict[str, tuple[str, ...]]
    validation_access_count: int = 0
    test_access_count: int = 0


def build_gate_c_job_specs(
    protocol: GateCProtocol, output_root: Path
) -> tuple[GateCJobSpec, ...]:
    root = Path(output_root)
    return tuple(
        GateCJobSpec(
            target_name=target,
            fewshot_ratio=ratio,
            seed=seed,
            configuration=configuration,
            output_directory=(
                root
                / target
                / f"ratio_{ratio:.2f}"
                / f"seed_{seed}"
                / configuration
            ),
        )
        for target in protocol.targets
        for ratio in protocol.fewshot_ratios
        for seed in protocol.seeds
        for configuration in GATE_C_CONFIGURATIONS
    )


def _plans(records: Sequence[GraphRecord], max_nodes: int) -> Tensor:
    batch = collate_graphs(records, max_nodes=max_nodes)
    return compute_topology_plan_v4(batch.adjacency, batch.node_mask).values.cpu()


def _record_index(record: GraphRecord, dataset: str) -> int:
    prefix = f"{dataset}:"
    if not record.graph_id.startswith(prefix):
        raise ValueError("record graph ID is not a canonical dataset index")
    try:
        return int(record.graph_id[len(prefix) :])
    except ValueError as error:
        raise ValueError("record graph ID has a noninteger index") from error


def _inner_split(
    records: Sequence[GraphRecord],
    *,
    dataset: str,
    parent_split_hash: str,
    audit_fraction: float,
    seed: int,
) -> tuple[tuple[GraphRecord, ...], tuple[GraphRecord, ...], str, str]:
    if len(records) < 4:
        raise ValueError("Gate C requires at least four target few-shot records")
    positions = list(range(len(records)))
    random.Random(seed + 809).shuffle(positions)
    audit_count = max(2, math.ceil(len(records) * audit_fraction))
    if audit_count >= len(records) - 1:
        raise ValueError("inner audit split leaves insufficient training records")
    audit_positions = set(positions[:audit_count])
    train = tuple(record for index, record in enumerate(records) if index not in audit_positions)
    audit = tuple(record for index, record in enumerate(records) if index in audit_positions)
    train_hash = _canonical_hash(
        {
            "parent_split_hash": parent_split_hash,
            "role": "gate_c_inner_train",
            "graph_ids": [record.graph_id for record in train],
        }
    )
    audit_hash = _canonical_hash(
        {
            "parent_split_hash": parent_split_hash,
            "role": "gate_c_inner_audit",
            "graph_ids": [record.graph_id for record in audit],
        }
    )
    return train, audit, train_hash, audit_hash


def _generated_batch(adjacency: Tensor, node_counts: Tensor, target: str) -> GeneratedGraphBatch:
    edge_indices = []
    for row, count in enumerate(node_counts.tolist()):
        upper = torch.triu(adjacency[row, :count, :count], diagonal=1)
        endpoints = torch.nonzero(upper, as_tuple=False)
        edge_indices.append(
            endpoints.T.contiguous().long()
            if endpoints.numel()
            else torch.empty((2, 0), dtype=torch.long)
        )
    count = adjacency.shape[0]
    return GeneratedGraphBatch(
        adjacency=adjacency.cpu().bool(),
        node_counts=node_counts.cpu().long(),
        edge_index_by_graph=tuple(edge_indices),
        latent_row_indices=torch.arange(count),
        graph_ids=tuple(f"v4-gate-c:{target}:{row}" for row in range(count)),
    )


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def execute_gate_c_cell(
    *,
    protocol: GateCProtocol,
    target_name: str,
    fewshot_ratio: float,
    seed: int,
    target_records: Sequence[GraphRecord],
    target_split_hash: str,
    source_records: Mapping[str, Sequence[GraphRecord]],
    source_split_hash: str,
    candidate_sources: Mapping[str, Sequence[str]],
    policy_decision: AbstentionDecision,
    aggregate_candidate_id: str,
    output_directory: Path,
    device: str | torch.device = "cpu",
) -> GateCCellResult:
    """Train once on target inner-train and execute all five causal configurations."""

    if target_name not in protocol.targets:
        raise ValueError("target is outside the frozen Gate C matrix")
    if fewshot_ratio not in protocol.fewshot_ratios or seed not in protocol.seeds:
        raise ValueError("ratio or seed is outside the frozen Gate C matrix")
    if any(record.dataset_id != target_name for record in target_records):
        raise ValueError("target records violate the target-only boundary")
    if not source_records:
        raise ValueError("source plan evidence must not be empty")
    authorized_source_records: dict[str, tuple[GraphRecord, ...]] = {}
    excluded_source_graph_ids: dict[str, tuple[str, ...]] = {}
    for source_name, rows in source_records.items():
        if not rows or any(record.dataset_id != source_name for record in rows):
            raise ValueError("source record identity mismatch")
        retained = tuple(
            record for record in rows if record.num_nodes <= protocol.max_nodes
        )
        excluded = tuple(
            record.graph_id for record in rows if record.num_nodes > protocol.max_nodes
        )
        if not retained:
            raise ValueError("source has no graph within frozen model support")
        authorized_source_records[source_name] = retained
        if excluded:
            excluded_source_graph_ids[source_name] = excluded
    root = Path(output_directory)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("refusing to overwrite a Gate C cell")
    root.mkdir(parents=True, exist_ok=True)

    inner_train, inner_audit, train_hash, audit_hash = _inner_split(
        target_records,
        dataset=target_name,
        parent_split_hash=target_split_hash,
        audit_fraction=protocol.inner_audit_fraction,
        seed=seed,
    )
    if any(record.num_nodes > protocol.max_nodes for record in target_records):
        raise ValueError("target graph exceeds frozen model support")
    train_plans = _plans(inner_train, protocol.max_nodes)
    source_plan_tables = {
        name: _plans(rows, protocol.max_nodes)
        for name, rows in sorted(authorized_source_records.items())
    }
    source_graph_ids = {
        name: [record.graph_id for record in rows]
        for name, rows in sorted(authorized_source_records.items())
    }

    torch.manual_seed(seed + 907)
    encoder = TargetResidualEncoder(
        input_dim=protocol.input_dim,
        hidden_dim=protocol.hidden_dim,
        residual_dim=protocol.residual_dim,
    )
    decoder = ExchangeablePlanResidualDecoder(
        PlanResidualDecoderConfig(
            plan_dim=21,
            residual_dim=protocol.residual_dim,
            max_nodes=protocol.max_nodes,
            node_noise_dim=protocol.node_noise_dim,
            context_dim=protocol.context_dim,
            node_hidden_dim=protocol.node_hidden_dim,
            pair_hidden_dim=protocol.pair_hidden_dim,
        )
    )
    shared_initialization_hash = _canonical_hash(
        {"encoder": _state_hash(encoder), "decoder": _state_hash(decoder)}
    )
    trainer_config = PlanResidualTrainerConfig(
        target_dataset=target_name,
        optimizer_steps=protocol.optimizer_steps,
        batch_size=protocol.batch_size,
        learning_rate=protocol.learning_rate,
        seed=seed,
        max_nodes=protocol.max_nodes,
        bce_weight=protocol.bce_weight,
        kl_weight=protocol.kl_weight,
        density_weight=protocol.density_weight,
        degree_weight=protocol.degree_weight,
        clustering_weight=protocol.clustering_weight,
        spectrum_weight=protocol.spectrum_weight,
    )
    checkpoint_paths = build_plan_residual_checkpoint_paths(root / "checkpoint")
    device_value = torch.device(device)
    if device_value.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device_value)
    started = time.perf_counter()
    training = train_plan_residual(
        encoder=encoder,
        decoder=decoder,
        records=inner_train,
        plans=train_plans,
        config=trainer_config,
        checkpoint_paths=checkpoint_paths,
        device=device,
    )
    training_seconds = time.perf_counter() - started

    encoder.eval()
    decoder.eval()
    with torch.inference_mode():
        all_train = collate_graphs(inner_train, max_nodes=protocol.max_nodes).to(device_value)
        mu, logvar = encoder(all_train)
    residual_prior = TargetResidualPrior.from_posteriors(mu, logvar)
    shared = build_shared_target_state(
        records=inner_train,
        residual_prior=residual_prior,
        sample_count=protocol.generated_graphs,
        seed=seed,
        max_nodes=protocol.max_nodes,
        node_noise_dim=protocol.node_noise_dim,
        target_dataset=target_name,
        target_role=protocol.target_role,
    )
    strict = V4StrictProtocol(support=protocol.evaluation_support)
    protocol_hash = gate_c_protocol_hash(protocol)
    evaluation = EvaluationConfig(
        evaluation_degree_width=protocol.evaluation_support.evaluation_degree_width,
        seed=seed,
    )
    train_view = TrainGraphView(
        target_name,
        train_hash,
        tuple(_record_index(record, target_name) for record in inner_train),
        "fewshot_train",
    )
    audit_view = TrainGraphView(
        target_name,
        audit_hash,
        tuple(_record_index(record, target_name) for record in inner_audit),
        "fewshot_train",
    )
    config_hashes: list[str] = []
    mechanism_plan: Tensor | None = None
    for configuration in GATE_C_CONFIGURATIONS:
        prior = build_gate_c_plan_prior(
            configuration=configuration,
            target_plans=train_plans,
            target_graph_ids=[record.graph_id for record in inner_train],
            source_plans=source_plan_tables,
            source_graph_ids=source_graph_ids,
            candidate_sources=candidate_sources,
            policy_decision=policy_decision,
            aggregate_candidate_id=aggregate_candidate_id,
            source_split_hash=source_split_hash,
            target_split_hash=train_hash,
            source_role=protocol.source_role,
            target_role=protocol.target_role,
        )
        plan_generator = torch.Generator(device="cpu").manual_seed(seed + 701)
        sampled_plan = prior.sample(
            protocol.generated_graphs, generator=plan_generator
        ).to(device_value)
        if configuration == "target_only":
            mechanism_plan = sampled_plan.detach().clone()
        generation_started = time.perf_counter()
        with torch.inference_mode():
            output = decoder(
                sampled_plan,
                shared.residuals.to(device_value),
                shared.node_counts.to(device_value),
                shared.node_noise.to(device_value),
            )
            adjacency = discretize_strict_logits(output.logits, output.node_mask, strict)
        generation_seconds = time.perf_counter() - generation_started
        direct = discretize_strict_logits(output.logits, output.node_mask, strict)
        if not torch.equal(adjacency, direct):
            raise RuntimeError("strict adjacency differs from direct threshold output")
        generated = _generated_batch(adjacency, shared.node_counts, target_name)
        metrics = evaluate_generated_graphs(
            generated,
            reference_records=inner_audit,
            final_reference=audit_view,
            novelty_records=inner_train,
            novelty_reference=train_view,
            config=evaluation,
            allow_train_reference=True,
        )
        job_config = {
            "protocol_hash": protocol_hash,
            "target_name": target_name,
            "fewshot_ratio": fewshot_ratio,
            "seed": seed,
            "configuration": configuration,
            "policy_hash": policy_decision.policy_hash,
            "plan_hash": prior.plan_hash,
            "shared_target_state_hash": shared.state_hash,
            "trainer_config_hash": plan_residual_config_hash(trainer_config),
            "target_inner_train_hash": train_hash,
            "target_inner_audit_hash": audit_hash,
            "excluded_source_graph_ids_hash": _canonical_hash(
                {
                    name: list(graph_ids)
                    for name, graph_ids in sorted(excluded_source_graph_ids.items())
                }
            ),
            "evaluation_degree_width": protocol.evaluation_support.evaluation_degree_width,
            "strict_protocol_hash": strict.config_hash,
        }
        config_hash = _canonical_hash(job_config)
        config_hashes.append(config_hash)
        job_dir = root / configuration
        if job_dir.exists() and any(job_dir.iterdir()):
            raise FileExistsError("refusing to overwrite accepted Gate C job")
        job_dir.mkdir(parents=True, exist_ok=True)
        _write_json(job_dir / "config.json", {**job_config, "config_hash": config_hash})
        _write_json(job_dir / "selection_policy.json", policy_decision.to_dict())
        _write_json(job_dir / "plan_prior.json", prior.manifest)
        _write_json(
            job_dir / "residual_prior.json",
            {
                "artifact_type": "target_only_residual_prior",
                "target_name": target_name,
                "target_role": protocol.target_role,
                "target_inner_train_hash": train_hash,
                "mean": residual_prior.mean.detach().cpu().tolist(),
                "logvar": residual_prior.logvar.detach().cpu().tolist(),
                "mean_sha256": _tensor_hash(residual_prior.mean),
                "logvar_sha256": _tensor_hash(residual_prior.logvar),
            },
        )
        _write_json(job_dir / "metrics.json", metrics.to_dict())
        checkpoint_sha = sha256(checkpoint_paths.tensor_path.read_bytes()).hexdigest()
        provenance = {
            "artifact_type": "v4_gate_c_job_provenance",
            "target_name": target_name,
            "fewshot_ratio": fewshot_ratio,
            "seed": seed,
            "configuration": configuration,
            "commit": _git_commit(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device_value),
            "config_hash": config_hash,
            "policy_hash": policy_decision.policy_hash,
            "plan_prior_hash": prior.plan_hash,
            "shared_initialization_hash": shared_initialization_hash,
            "shared_target_state_hash": shared.state_hash,
            "training_dataset_ids": [target_name],
            "target_inner_train_graph_ids": [record.graph_id for record in inner_train],
            "target_inner_audit_graph_ids": [record.graph_id for record in inner_audit],
            "target_inner_train_hash": train_hash,
            "target_inner_audit_hash": audit_hash,
            "checkpoint_sha256": checkpoint_sha,
            "optimizer_steps": training.optimizer_step,
            "generated_graphs": protocol.generated_graphs,
            "evaluation_degree_width": protocol.evaluation_support.evaluation_degree_width,
            "evaluation_support_sha256": protocol.evaluation_support.artifact_sha256,
            "threshold": 0.5,
            "training_seconds": training_seconds,
            "generation_seconds": generation_seconds,
            "peak_memory_bytes": (
                int(torch.cuda.max_memory_allocated(device_value))
                if device_value.type == "cuda"
                else 0
            ),
            "source_access_count": 0,
            "excluded_source_graph_ids": {
                name: list(graph_ids)
                for name, graph_ids in sorted(excluded_source_graph_ids.items())
            },
            "excluded_source_graph_ids_hash": _canonical_hash(
                {
                    name: list(graph_ids)
                    for name, graph_ids in sorted(excluded_source_graph_ids.items())
                }
            ),
            "validation_access_count": 0,
            "test_access_count": 0,
            "forbidden_postprocessing_calls": 0,
        }
        _write_json(job_dir / "provenance.json", provenance)
        torch.save(
            {
                "logits": output.logits.detach().cpu(),
                "probabilities": output.probabilities.detach().cpu(),
                "adjacency": adjacency.detach().cpu(),
                "node_counts": shared.node_counts,
                "node_mask": output.node_mask.detach().cpu(),
                "plan": sampled_plan.detach().cpu(),
                "residual": shared.residuals,
                "node_noise": shared.node_noise,
            },
            job_dir / "generation.pt",
        )
        generation_sha = sha256((job_dir / "generation.pt").read_bytes()).hexdigest()
        _write_json(
            job_dir / "ACCEPTED.json",
            {
                "status": "accepted",
                "config_hash": config_hash,
                "generation_sha256": generation_sha,
                "strict_adjacency_sha256": _tensor_hash(adjacency),
                "validation_access_count": 0,
                "test_access_count": 0,
            },
        )

    if mechanism_plan is None:
        raise RuntimeError("target-only mechanism reference was not generated")
    mechanism_count = min(32, protocol.generated_graphs)
    reference_plan = mechanism_plan[:mechanism_count]
    reference_residual = shared.residuals[:mechanism_count].to(device_value)
    reference_counts = shared.node_counts[:mechanism_count].to(device_value)
    reference_noise = shared.node_noise[:mechanism_count].to(device_value)
    plan_order = torch.roll(
        torch.arange(mechanism_count, device=device_value), shifts=1
    )
    residual_order = torch.roll(
        torch.arange(mechanism_count, device=device_value), shifts=-1
    )
    with torch.inference_mode():
        reference_output = decoder(
            reference_plan, reference_residual, reference_counts, reference_noise
        )
        plan_output = decoder(
            reference_plan[plan_order],
            reference_residual,
            reference_counts,
            reference_noise,
        )
        residual_output = decoder(
            reference_plan,
            reference_residual[residual_order],
            reference_counts,
            reference_noise,
        )
        reference_stats = soft_plan_statistics(
            reference_output.probabilities, reference_output.node_mask
        )
        plan_stats = soft_plan_statistics(
            plan_output.probabilities, plan_output.node_mask
        )
    density_mae = float(
        torch.mean(torch.abs(plan_stats["density"] - reference_stats["density"]))
    )
    shape_mae = float(
        torch.stack(
            [
                torch.mean(torch.abs(plan_stats[name] - reference_stats[name]))
                for name in ("degree_shape", "clustering_shape", "spectrum")
            ]
        ).mean()
    )
    mechanism_evidence = {
        "plan_probability_mae": float(
            torch.mean(
                torch.abs(
                    plan_output.probabilities - reference_output.probabilities
                )
            )
        ),
        "plan_density_mae": density_mae,
        "plan_shape_mae": shape_mae,
        "plan_shape_response_fraction": shape_mae
        / max(shape_mae + density_mae, 1e-12),
        "residual_probability_mae": float(
            torch.mean(
                torch.abs(
                    residual_output.probabilities
                    - reference_output.probabilities
                )
            )
        ),
    }
    result = GateCCellResult(
        job_count=len(GATE_C_CONFIGURATIONS),
        optimizer_steps=training.optimizer_step,
        shared_initialization_hash=shared_initialization_hash,
        shared_target_state_hash=shared.state_hash,
        config_hashes=tuple(config_hashes),
        mechanism_evidence=mechanism_evidence,
        excluded_source_graph_ids=excluded_source_graph_ids,
    )
    _write_json(root / "cell_summary.json", asdict(result))
    return result


__all__ = [
    "GateCCellResult",
    "GateCJobSpec",
    "GateCProtocol",
    "build_gate_c_job_specs",
    "execute_gate_c_cell",
    "gate_c_protocol_hash",
]
