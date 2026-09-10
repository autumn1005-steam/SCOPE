"""Train-only topology-plan priors and shared target randomness for V4 Gate C."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Mapping, Sequence

import torch
from torch import Tensor

from topogenfound.data.graph_batch import GraphRecord
from topogenfound.models.plan_residual_generator import TargetResidualPrior
from topogenfound.selection.v4_abstention_policy import AbstentionDecision, POLICY_NAME
from topogenfound.structural.topology_plan_v4 import (
    PLAN_BLOCKS,
    PLAN_COORDINATE_TYPES,
    PLAN_DIM,
)
from topogenfound.transport.blockwise_topology_transport import (
    BlockwiseTopologyTransport,
)


GATE_C_CONFIGURATIONS = (
    "target_only",
    "all_source",
    "safely_selected",
    "selected_no_transport",
    "transport_no_abstention",
)


def _tensor_hash(value: Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    digest = sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(str(tuple(tensor.shape)).encode("ascii"))
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _canonical_hash(payload: object) -> str:
    return sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class GateCPlanPrior:
    configuration: str
    values: Tensor
    plan_hash: str
    manifest: dict[str, object]

    def __post_init__(self) -> None:
        if self.configuration not in GATE_C_CONFIGURATIONS:
            raise ValueError("unknown Gate C configuration")
        if self.values.ndim != 2 or self.values.shape[1] != PLAN_DIM:
            raise ValueError(f"plan prior must have shape [N,{PLAN_DIM}]")
        if self.values.shape[0] < 1 or not torch.isfinite(self.values).all():
            raise ValueError("plan prior must be nonempty and finite")
        if self.plan_hash != _tensor_hash(self.values):
            raise ValueError("plan hash mismatch")

    def sample(self, count: int, *, generator: torch.Generator) -> Tensor:
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("count must be a positive integer")
        indices = torch.randint(
            self.values.shape[0],
            (count,),
            generator=generator,
            device="cpu",
        )
        return self.values.detach().cpu()[indices].clone()


@dataclass(frozen=True)
class SharedTargetState:
    node_counts: Tensor
    residuals: Tensor
    node_noise: Tensor
    state_hash: str
    target_dataset: str
    target_graph_ids: tuple[str, ...]
    source_dataset_ids: tuple[str, ...] = ()
    validation_access_count: int = 0
    test_access_count: int = 0


def _validate_plan_table(name: str, values: Tensor, graph_ids: Sequence[str]) -> None:
    if values.ndim != 2 or values.shape[1] != PLAN_DIM or values.shape[0] < 2:
        raise ValueError(f"{name} plans must have shape [N,{PLAN_DIM}] with N>=2")
    if not values.is_floating_point() or not torch.isfinite(values).all():
        raise ValueError(f"{name} plans must be finite floating tensors")
    if len(graph_ids) != values.shape[0] or len(set(graph_ids)) != len(graph_ids):
        raise ValueError(f"{name} graph IDs must align and be unique")
    if any(not isinstance(value, str) or not value for value in graph_ids):
        raise ValueError(f"{name} graph IDs must be nonempty strings")


def _balanced_source_table(
    source_names: Sequence[str],
    source_plans: Mapping[str, Tensor],
    source_graph_ids: Mapping[str, Sequence[str]],
) -> tuple[Tensor, list[str], dict[str, int]]:
    names = tuple(sorted(set(source_names)))
    if not names:
        raise ValueError("source candidate must contain at least one source")
    if any(name not in source_plans or name not in source_graph_ids for name in names):
        raise ValueError("source candidate references unavailable plans")
    for name in names:
        _validate_plan_table(name, source_plans[name], source_graph_ids[name])
    cap = min(int(source_plans[name].shape[0]) for name in names)
    values = torch.cat(
        [source_plans[name].detach().cpu()[:cap] for name in names], dim=0
    )
    graph_ids = [
        graph_id
        for name in names
        for graph_id in list(source_graph_ids[name])[:cap]
    ]
    return values, graph_ids, {name: cap for name in names}


def _transport(
    source: Tensor,
    target: Tensor,
    *,
    source_graph_ids: Sequence[str],
    target_graph_ids: Sequence[str],
    source_split_hash: str,
    target_split_hash: str,
) -> tuple[Tensor, BlockwiseTopologyTransport]:
    fitted = BlockwiseTopologyTransport.fit(
        source,
        target,
        block_slices=PLAN_BLOCKS,
        coordinate_types=PLAN_COORDINATE_TYPES,
        source_graph_ids=source_graph_ids,
        target_graph_ids=target_graph_ids,
        source_split_hash=source_split_hash,
        target_split_hash=target_split_hash,
        target_role="fewshot_train",
    )
    return fitted.transform(source).to(dtype=target.dtype), fitted


def build_gate_c_plan_prior(
    *,
    configuration: str,
    target_plans: Tensor,
    target_graph_ids: Sequence[str],
    source_plans: Mapping[str, Tensor],
    source_graph_ids: Mapping[str, Sequence[str]],
    candidate_sources: Mapping[str, Sequence[str]],
    policy_decision: AbstentionDecision,
    aggregate_candidate_id: str,
    source_split_hash: str,
    target_split_hash: str,
    source_role: str,
    target_role: str,
) -> GateCPlanPrior:
    """Build one immutable plan prior while confining source IDs to provenance."""

    if configuration not in GATE_C_CONFIGURATIONS:
        raise ValueError("unknown Gate C configuration")
    if source_role != "train":
        raise ValueError("Gate C source plans must use source train evidence")
    if target_role != "fewshot_train":
        raise ValueError("Gate C target plans must use target fewshot_train evidence")
    if not isinstance(policy_decision, AbstentionDecision):
        raise TypeError("policy_decision must be AbstentionDecision")
    if policy_decision.policy_name != POLICY_NAME:
        raise ValueError("unexpected abstention policy")
    if policy_decision.validation_access_count or policy_decision.test_access_count:
        raise ValueError("selection evidence violates the information boundary")
    _validate_plan_table("target", target_plans, target_graph_ids)

    source_names: tuple[str, ...] = ()
    source_counts: dict[str, int] = {}
    transport_applied = False
    transport_hash: str | None = None
    abstained = False
    if configuration == "target_only":
        values = target_plans.detach().cpu().clone()
    elif configuration in {"safely_selected", "selected_no_transport"} and policy_decision.abstained:
        values = target_plans.detach().cpu().clone()
        abstained = True
    else:
        if configuration == "all_source":
            source_names = tuple(sorted(source_plans))
        elif configuration == "transport_no_abstention":
            if aggregate_candidate_id not in candidate_sources:
                raise ValueError("aggregate candidate is unavailable")
            source_names = tuple(candidate_sources[aggregate_candidate_id])
        else:
            selected = policy_decision.selected_candidate_id
            if selected is None or selected not in candidate_sources:
                raise ValueError("selected source candidate is unavailable")
            source_names = tuple(candidate_sources[selected])
        raw, balanced_ids, source_counts = _balanced_source_table(
            source_names, source_plans, source_graph_ids
        )
        if configuration == "selected_no_transport":
            values = raw.to(dtype=target_plans.dtype)
        else:
            values, fitted = _transport(
                raw,
                target_plans,
                source_graph_ids=balanced_ids,
                target_graph_ids=target_graph_ids,
                source_split_hash=source_split_hash,
                target_split_hash=target_split_hash,
            )
            transport_applied = True
            transport_hash = fitted.evidence_hash

    plan_hash = _tensor_hash(values)
    manifest: dict[str, object] = {
        "artifact_type": "v4_gate_c_plan_prior",
        "configuration": configuration,
        "policy_name": policy_decision.policy_name,
        "policy_hash": policy_decision.policy_hash,
        "abstained": abstained,
        "source_role": source_role,
        "target_role": target_role,
        "source_dataset_ids": list(source_names),
        "source_plan_counts": source_counts,
        "transport_applied": transport_applied,
        "transport_hash": transport_hash,
        "plan_count": int(values.shape[0]),
        "plan_hash": plan_hash,
        "validation_access_count": 0,
        "test_access_count": 0,
    }
    manifest["manifest_hash"] = _canonical_hash(manifest)
    return GateCPlanPrior(configuration, values, plan_hash, manifest)


def build_shared_target_state(
    *,
    records: Sequence[GraphRecord],
    residual_prior: TargetResidualPrior,
    sample_count: int,
    seed: int,
    max_nodes: int,
    node_noise_dim: int,
    target_dataset: str,
    target_role: str,
) -> SharedTargetState:
    """Draw target-only state once so every configuration receives identical inputs."""

    if target_role != "fewshot_train":
        raise ValueError("shared state requires target fewshot_train evidence")
    if not records or any(record.dataset_id != target_dataset for record in records):
        raise ValueError("shared state must be target-only")
    if len({record.graph_id for record in records}) != len(records):
        raise ValueError("target graph IDs must be unique")
    for record in records:
        record.validate()
        if record.num_nodes < 2 or record.num_nodes > max_nodes:
            raise ValueError("target graph exceeds frozen model support")
    for name, value in (
        ("sample_count", sample_count),
        ("max_nodes", max_nodes),
        ("node_noise_dim", node_noise_dim),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    count_generator = torch.Generator(device="cpu").manual_seed(seed + 401)
    residual_generator = torch.Generator(device="cpu").manual_seed(seed + 503)
    node_generator = torch.Generator(device="cpu").manual_seed(seed + 601)
    indices = torch.randint(
        len(records), (sample_count,), generator=count_generator, device="cpu"
    )
    available_counts = torch.tensor([record.num_nodes for record in records])
    node_counts = available_counts[indices]
    cpu_prior = TargetResidualPrior(
        mean=residual_prior.mean.detach().cpu(),
        logvar=residual_prior.logvar.detach().cpu(),
    )
    residuals = cpu_prior.sample(sample_count, generator=residual_generator)
    node_noise = torch.randn(
        (sample_count, max_nodes, node_noise_dim), generator=node_generator
    )
    digest = sha256()
    for value in (node_counts, residuals, node_noise):
        digest.update(_tensor_hash(value).encode("ascii"))
    digest.update(target_dataset.encode("utf-8"))
    for record in records:
        digest.update(record.graph_id.encode("utf-8"))
        digest.update(b"\0")
    return SharedTargetState(
        node_counts=node_counts,
        residuals=residuals,
        node_noise=node_noise,
        state_hash=digest.hexdigest(),
        target_dataset=target_dataset,
        target_graph_ids=tuple(record.graph_id for record in records),
    )


__all__ = [
    "GATE_C_CONFIGURATIONS",
    "GateCPlanPrior",
    "SharedTargetState",
    "build_gate_c_plan_prior",
    "build_shared_target_state",
]
