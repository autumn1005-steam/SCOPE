"""Provenance-bound strategy-specific prototype anchors."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Protocol

import torch
from torch import Tensor

from topogenfound.geometry.poincare import PoincareBall
from topogenfound.geometry.tangent import tangent_weighted_mean
from topogenfound.models.prototypes.attention import ordered_distances, stable_attention_weights
from topogenfound.models.prototypes.bank import HierarchicalPrototypeBank
from topogenfound.models.prototypes.query import TargetQueryArtifact
from topogenfound.models.prototypes.records import (
    canonical_json_sha256,
    require_sha256,
    tensor_sha256,
)


_STRATEGIES = {"hierarchical", "flat_clusters", "domain_only", "zero_anchor"}
_DISTANCES = {"poincare", "tangent_euclidean"}
_WEIGHTINGS = {"target_conditioned", "uniform"}


@dataclass(frozen=True)
class AnchorArtifactPaths:
    tensor_path: Path
    metadata_path: Path


def _mapping(value):
    return MappingProxyType(dict(value))


def _nested_mapping(value):
    return MappingProxyType(
        {key: MappingProxyType(dict(nested)) for key, nested in value.items()}
    )


def _sum_one(values) -> bool:
    return math.isclose(math.fsum(values), 1.0, rel_tol=1e-6, abs_tol=1e-6)


def _nonnegative_finite(values) -> bool:
    return all(math.isfinite(float(value)) and float(value) >= 0.0 for value in values)


@dataclass(frozen=True)
class AnchorOutput:
    strategy: str
    anchor_ball: Tensor
    anchor_tangent: Tensor
    prototype_ids: tuple[str, ...]
    distances: Mapping[str, float]
    domain_weights: Mapping[str, float] | None
    cluster_weights: Mapping[str, Mapping[str, float]] | None
    final_weights: Mapping[str, float] | None
    curvature_magnitude: float
    sectional_curvature: float
    distance: str
    weighting: str
    domain_temperature: float
    cluster_temperature: float
    bank_sha256: str
    target_query_sha256: str
    target_name: str
    target_fewshot_hash: str
    target_graph_ids: tuple[str, ...]
    stage1_checkpoint_sha256: str
    source_split_hashes: Mapping[str, str]
    prototype_owners: Mapping[str, str]
    prototype_levels: Mapping[str, str]
    anchor_ball_sha256: str = ""
    anchor_tangent_sha256: str = ""

    def __getattribute__(self, name: str):
        value = object.__getattribute__(self, name)
        if name in {"anchor_ball", "anchor_tangent"} and isinstance(value, Tensor):
            return value.clone()
        return value

    def __post_init__(self) -> None:
        object.__setattr__(self, "anchor_ball", self.anchor_ball.detach().cpu().clone())
        object.__setattr__(self, "anchor_tangent", self.anchor_tangent.detach().cpu().clone())
        object.__setattr__(self, "prototype_ids", tuple(self.prototype_ids))
        object.__setattr__(self, "target_graph_ids", tuple(self.target_graph_ids))
        object.__setattr__(self, "distances", _mapping(self.distances))
        object.__setattr__(self, "domain_weights", None if self.domain_weights is None else _mapping(self.domain_weights))
        object.__setattr__(self, "cluster_weights", None if self.cluster_weights is None else _nested_mapping(self.cluster_weights))
        object.__setattr__(self, "final_weights", None if self.final_weights is None else _mapping(self.final_weights))
        object.__setattr__(self, "source_split_hashes", _mapping(self.source_split_hashes))
        object.__setattr__(self, "prototype_owners", _mapping(self.prototype_owners))
        object.__setattr__(self, "prototype_levels", _mapping(self.prototype_levels))
        if not self.anchor_ball_sha256:
            object.__setattr__(self, "anchor_ball_sha256", tensor_sha256(self.anchor_ball))
        if not self.anchor_tangent_sha256:
            object.__setattr__(self, "anchor_tangent_sha256", tensor_sha256(self.anchor_tangent))

    def validate(self) -> None:
        if self.strategy not in _STRATEGIES or self.distance not in _DISTANCES or self.weighting not in _WEIGHTINGS:
            raise ValueError("invalid anchor strategy or attention configuration")
        if not math.isfinite(self.curvature_magnitude) or self.curvature_magnitude <= 0 or self.sectional_curvature != -self.curvature_magnitude:
            raise ValueError("anchor curvature must use magnitude c and sectional curvature -c")
        if any(not math.isfinite(value) or value <= 0 for value in (self.domain_temperature, self.cluster_temperature)):
            raise ValueError("anchor temperatures must be finite and positive")
        require_sha256(self.bank_sha256, "bank_sha256")
        require_sha256(self.target_query_sha256, "target_query_sha256")
        require_sha256(self.stage1_checkpoint_sha256, "stage1_checkpoint_sha256")
        if self.anchor_ball_sha256 != tensor_sha256(self.anchor_ball) or self.anchor_tangent_sha256 != tensor_sha256(self.anchor_tangent):
            raise ValueError("anchor tensor content differs from immutable digest")
        if not self.target_name.strip() or not self.target_fewshot_hash.strip():
            raise ValueError("anchor target identity must be nonempty")
        if (
            not self.target_graph_ids
            or any(
                not isinstance(graph_id, str) or not graph_id.strip()
                for graph_id in self.target_graph_ids
            )
            or self.target_graph_ids != tuple(sorted(self.target_graph_ids))
            or len(set(self.target_graph_ids)) != len(self.target_graph_ids)
        ):
            raise ValueError("anchor target graph IDs must be nonempty, unique, and sorted")
        if not self.source_split_hashes or tuple(self.source_split_hashes) != tuple(sorted(self.source_split_hashes)):
            raise ValueError("anchor source split provenance must be nonempty and ordered")
        if (
            self.anchor_ball.ndim != 1
            or self.anchor_ball.shape != self.anchor_tangent.shape
            or not torch.is_floating_point(self.anchor_ball)
            or not torch.is_floating_point(self.anchor_tangent)
            or not torch.isfinite(self.anchor_ball).all()
            or not torch.isfinite(self.anchor_tangent).all()
        ):
            raise ValueError("anchor tensors must be finite equal coordinate vectors")
        if self.prototype_ids != tuple(sorted(self.prototype_ids)) or len(set(self.prototype_ids)) != len(self.prototype_ids):
            raise ValueError("anchor prototype IDs must be unique and sorted")
        distance_ids = tuple(self.distances)
        if distance_ids != tuple(sorted(distance_ids)) or any(not math.isfinite(float(value)) or float(value) < 0 for value in self.distances.values()):
            raise ValueError("anchor distances must be ordered, finite, and nonnegative")
        if set(self.prototype_owners) != set(distance_ids) or set(self.prototype_levels) != set(distance_ids):
            raise ValueError("anchor owner/level provenance must exactly match distance IDs")
        for prototype_id in distance_ids:
            owner = self.prototype_owners[prototype_id]
            level = self.prototype_levels[prototype_id]
            if not isinstance(owner, str) or not owner.strip():
                raise ValueError("anchor canonical prototype identity requires a nonempty owner")
            if level == "domain":
                canonical = f"domain:{owner}"
            elif level == "cluster":
                prefix = f"cluster:{owner}:"
                suffix = prototype_id.removeprefix(prefix)
                if (
                    not prototype_id.startswith(prefix)
                    or not suffix.isdigit()
                    or suffix != str(int(suffix))
                ):
                    raise ValueError("anchor canonical prototype identity is invalid")
                canonical = f"{prefix}{suffix}"
            else:
                raise ValueError("anchor canonical prototype identity has an invalid level")
            if prototype_id != canonical:
                raise ValueError("anchor canonical prototype identity is invalid")
        manifold = PoincareBall(self.curvature_magnitude)
        if self.anchor_ball.norm().item() >= manifold.radius or not torch.allclose(
            self.anchor_tangent, manifold.logmap0(self.anchor_ball), atol=1e-6, rtol=1e-6
        ):
            raise ValueError("anchor ball/tangent geometry is inconsistent")

        if self.strategy == "zero_anchor":
            if (
                self.prototype_ids
                or self.distances
                or self.prototype_owners
                or self.prototype_levels
                or self.domain_weights is not None
                or self.cluster_weights is not None
                or self.final_weights is not None
                or torch.count_nonzero(self.anchor_ball).item()
                or torch.count_nonzero(self.anchor_tangent).item()
            ):
                raise ValueError("zero_anchor must not expose prototype conditioning fields")
            return

        if self.strategy == "flat_clusters":
            if distance_ids != self.prototype_ids or any(self.prototype_levels[item] != "cluster" for item in distance_ids):
                raise ValueError("flat_clusters distance IDs must be exactly cluster prototypes")
            if self.domain_weights is not None or self.cluster_weights is not None or self.final_weights is None:
                raise ValueError("flat_clusters has only final cluster weights")
            if tuple(self.final_weights) != self.prototype_ids or not _nonnegative_finite(self.final_weights.values()) or not _sum_one(self.final_weights.values()):
                raise ValueError("flat cluster weights must be nonnegative, aligned, and normalized")
            return

        if self.strategy == "domain_only":
            if distance_ids != self.prototype_ids or any(self.prototype_levels[item] != "domain" for item in distance_ids):
                raise ValueError("domain_only distance IDs must be exactly domain prototypes")
            if self.domain_weights is None or self.cluster_weights is not None or self.final_weights is not None:
                raise ValueError("domain_only has only domain weights")
            expected_ids = tuple(sorted(f"domain:{domain}" for domain in self.domain_weights))
            if expected_ids != self.prototype_ids:
                raise ValueError("domain weight identities must match domain prototype IDs")
            if not _nonnegative_finite(self.domain_weights.values()) or not _sum_one(self.domain_weights.values()):
                raise ValueError("domain weights must be finite, nonnegative, and normalized")
            return

        if self.domain_weights is None or self.cluster_weights is None or self.final_weights is None:
            raise ValueError("hierarchical attention requires beta, gamma, and alpha")
        domain_ids = {f"domain:{domain}" for domain in self.domain_weights}
        expected_distance_ids = tuple(sorted((*domain_ids, *self.prototype_ids)))
        if distance_ids != expected_distance_ids:
            raise ValueError("hierarchical distances must contain exactly domain and selected cluster prototypes")
        if any(self.prototype_levels[item] != "cluster" for item in self.prototype_ids) or any(self.prototype_levels[item] != "domain" for item in domain_ids):
            raise ValueError("hierarchical prototype levels are invalid")
        if tuple(self.domain_weights) != tuple(sorted(self.domain_weights)) or set(self.cluster_weights) != set(self.domain_weights):
            raise ValueError("hierarchical domain mappings must be ordered and aligned")
        if not _nonnegative_finite(self.domain_weights.values()) or not _nonnegative_finite(self.final_weights.values()) or not _sum_one(self.domain_weights.values()) or tuple(self.final_weights) != self.prototype_ids or not _sum_one(self.final_weights.values()):
            raise ValueError("hierarchical domain/final weights must be finite and normalized")
        observed: set[str] = set()
        for domain, gamma in self.cluster_weights.items():
            if tuple(gamma) != tuple(sorted(gamma)) or not gamma or not _nonnegative_finite(gamma.values()) or not _sum_one(gamma.values()):
                raise ValueError("within-domain cluster weights must be ordered and normalized")
            for prototype_id, value in gamma.items():
                if self.prototype_owners.get(prototype_id) != domain:
                    raise ValueError("hierarchical gamma owner differs from canonical bank owner")
                observed.add(prototype_id)
                expected = self.domain_weights[domain] * value
                if not math.isclose(self.final_weights.get(prototype_id, math.nan), expected, rel_tol=1e-6, abs_tol=1e-8):
                    raise ValueError("hierarchical final weights must factorize as beta*gamma")
        if observed != set(self.prototype_ids):
            raise ValueError("hierarchical cluster mappings differ from prototype IDs")

    def metadata_dict(self) -> dict[str, object]:
        return {
            "schema_version": 2,
            "strategy": self.strategy,
            "prototype_ids": list(self.prototype_ids),
            "distances": dict(self.distances),
            "domain_weights": None if self.domain_weights is None else dict(self.domain_weights),
            "cluster_weights": None if self.cluster_weights is None else {key: dict(value) for key, value in self.cluster_weights.items()},
            "final_weights": None if self.final_weights is None else dict(self.final_weights),
            "curvature_magnitude": self.curvature_magnitude,
            "sectional_curvature": self.sectional_curvature,
            "distance": self.distance,
            "weighting": self.weighting,
            "domain_temperature": self.domain_temperature,
            "cluster_temperature": self.cluster_temperature,
            "bank_sha256": self.bank_sha256,
            "target_query_sha256": self.target_query_sha256,
            "target_name": self.target_name,
            "target_fewshot_hash": self.target_fewshot_hash,
            "target_graph_ids": list(self.target_graph_ids),
            "stage1_checkpoint_sha256": self.stage1_checkpoint_sha256,
            "source_split_hashes": dict(self.source_split_hashes),
            "prototype_owners": dict(self.prototype_owners),
            "prototype_levels": dict(self.prototype_levels),
            "anchor_ball_sha256": self.anchor_ball_sha256,
            "anchor_tangent_sha256": self.anchor_tangent_sha256,
        }

    def save(self, path: Path) -> AnchorArtifactPaths:
        self.validate()
        root = Path(path)
        root.mkdir(parents=True, exist_ok=True)
        paths = AnchorArtifactPaths(root / "anchor.pt", root / "anchor.json")
        payload: dict[str, object] = {
            "anchor_ball": self.anchor_ball.clone(),
            "anchor_tangent": self.anchor_tangent.clone(),
        }
        metadata = self.metadata_dict()
        metadata["tensor_payload_sha256"] = canonical_anchor_tensor_payload_sha256(payload)
        payload["metadata_sha256"] = canonical_json_sha256(metadata)
        temporary_tensor = paths.tensor_path.with_suffix(".pt.tmp")
        torch.save(payload, temporary_tensor)
        temporary_tensor.replace(paths.tensor_path)
        temporary_metadata = paths.metadata_path.with_suffix(".json.tmp")
        temporary_metadata.write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        temporary_metadata.replace(paths.metadata_path)
        return paths

    @classmethod
    def load(cls, paths: AnchorArtifactPaths) -> "AnchorOutput":
        metadata = json.loads(Path(paths.metadata_path).read_text(encoding="utf-8"))
        payload = torch.load(paths.tensor_path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or set(payload) != {"anchor_ball", "anchor_tangent", "metadata_sha256"}:
            raise ValueError("anchor tensor payload has invalid keys")
        if payload["metadata_sha256"] != canonical_json_sha256(metadata):
            raise ValueError("anchor metadata SHA-256 mismatch")
        expected_tensor = metadata.pop("tensor_payload_sha256", None)
        if expected_tensor != canonical_anchor_tensor_payload_sha256(payload):
            raise ValueError("anchor tensor payload SHA-256 mismatch")
        if metadata.pop("schema_version", None) != 2:
            raise ValueError("unsupported anchor metadata schema")
        output = cls(
            anchor_ball=payload["anchor_ball"],
            anchor_tangent=payload["anchor_tangent"],
            prototype_ids=tuple(metadata.pop("prototype_ids")),
            target_graph_ids=tuple(metadata.pop("target_graph_ids")),
            **metadata,
        )
        output.validate()
        return output


def canonical_anchor_tensor_payload_sha256(payload: Mapping[str, object]) -> str:
    ball = payload["anchor_ball"]
    tangent = payload["anchor_tangent"]
    if not isinstance(ball, Tensor) or not isinstance(tangent, Tensor):
        raise ValueError("anchor tensor payload types are invalid")
    return canonical_json_sha256(
        {"anchor_ball_sha256": tensor_sha256(ball), "anchor_tangent_sha256": tensor_sha256(tangent)}
    )


class PrototypeConditioningStrategy(Protocol):
    def compute(
        self,
        query: TargetQueryArtifact,
        bank: HierarchicalPrototypeBank,
        manifold: PoincareBall,
    ) -> AnchorOutput: ...


@dataclass(frozen=True)
class _ConditioningStrategy:
    strategy: str
    distance: str
    weighting: str
    domain_temperature: float
    cluster_temperature: float

    def compute(
        self,
        query_artifact: TargetQueryArtifact,
        bank: HierarchicalPrototypeBank,
        manifold: PoincareBall,
    ) -> AnchorOutput:
        if not isinstance(query_artifact, TargetQueryArtifact):
            raise TypeError("conditioning requires a validated TargetQueryArtifact, not a bare tensor")
        if not isinstance(bank, HierarchicalPrototypeBank) or not isinstance(manifold, PoincareBall):
            raise TypeError("prototype bank and Poincare manifold are required")
        query_artifact.validate_content()
        bank.validate()
        if query_artifact.stage1_checkpoint_sha256 != bank.stage1_checkpoint_sha256:
            raise ValueError("target query and prototype bank Stage-I checkpoints differ")
        if dict(query_artifact.source_split_hashes) != dict(bank.source_split_hashes):
            raise ValueError("target query and prototype bank source split hashes differ")
        query = query_artifact.query
        if bank.curvature_magnitude != manifold.curvature_magnitude or bank.sectional_curvature != manifold.sectional_curvature:
            raise ValueError("prototype bank curvature differs from manifold")
        common = {
            "curvature_magnitude": manifold.curvature_magnitude,
            "sectional_curvature": manifold.sectional_curvature,
            "distance": self.distance,
            "weighting": self.weighting,
            "domain_temperature": self.domain_temperature,
            "cluster_temperature": self.cluster_temperature,
            "bank_sha256": bank.canonical_digest(),
            "target_query_sha256": query_artifact.target_query_sha256,
            "target_name": query_artifact.target_name,
            "target_fewshot_hash": query_artifact.target_fewshot_hash,
            "target_graph_ids": query_artifact.graph_ids,
            "stage1_checkpoint_sha256": bank.stage1_checkpoint_sha256,
            "source_split_hashes": bank.source_split_hashes,
        }
        if self.strategy == "zero_anchor":
            zero = torch.zeros_like(query)
            output = AnchorOutput("zero_anchor", zero, zero.clone(), (), {}, None, None, None, prototype_owners={}, prototype_levels={}, **common)
            output.validate()
            return output
        if self.strategy == "domain_only":
            records, distances, mapping = ordered_distances(query, bank.domain_records, manifold, self.distance)
            weights = stable_attention_weights(distances, weighting=self.weighting, temperature=self.domain_temperature)
            anchor = tangent_weighted_mean(torch.stack([record.center for record in records]), weights, manifold)
            output = AnchorOutput(
                "domain_only", anchor, manifold.logmap0(anchor),
                tuple(record.prototype_id for record in records), dict(sorted(mapping.items())),
                {record.source_name: float(weights[index]) for index, record in enumerate(records)}, None, None,
                prototype_owners={record.prototype_id: record.source_name for record in records},
                prototype_levels={record.prototype_id: record.level for record in records}, **common,
            )
            output.validate(); return output
        if self.strategy == "flat_clusters":
            records, distances, mapping = ordered_distances(query, bank.cluster_records, manifold, self.distance)
            weights = stable_attention_weights(distances, weighting=self.weighting, temperature=self.cluster_temperature)
            anchor = tangent_weighted_mean(torch.stack([record.center for record in records]), weights, manifold)
            output = AnchorOutput(
                "flat_clusters", anchor, manifold.logmap0(anchor),
                tuple(record.prototype_id for record in records), dict(sorted(mapping.items())), None, None,
                {record.prototype_id: float(weights[index]) for index, record in enumerate(records)},
                prototype_owners={record.prototype_id: record.source_name for record in records},
                prototype_levels={record.prototype_id: record.level for record in records}, **common,
            )
            output.validate(); return output

        domain_records, domain_distances, domain_mapping = ordered_distances(query, bank.domain_records, manifold, self.distance)
        beta = stable_attention_weights(domain_distances, weighting=self.weighting, temperature=self.domain_temperature)
        domain_weights = {record.source_name: float(beta[index]) for index, record in enumerate(domain_records)}
        cluster_weights: dict[str, dict[str, float]] = {}
        alpha_records = []
        all_records = list(domain_records)
        all_distances = dict(domain_mapping)
        for domain_index, domain_record in enumerate(domain_records):
            records, distances, mapping = ordered_distances(query, bank.clusters_for(domain_record.source_name), manifold, self.distance)
            gamma = stable_attention_weights(distances, weighting=self.weighting, temperature=self.cluster_temperature)
            cluster_weights[domain_record.source_name] = {record.prototype_id: float(gamma[index]) for index, record in enumerate(records)}
            all_records.extend(records); all_distances.update(mapping)
            alpha_records.extend((record, beta[domain_index] * gamma[index]) for index, record in enumerate(records))
        alpha_records.sort(key=lambda item: item[0].prototype_id)
        weights = torch.stack([weight for _, weight in alpha_records])
        anchor = tangent_weighted_mean(torch.stack([record.center for record, _ in alpha_records]), weights, manifold)
        output = AnchorOutput(
            "hierarchical", anchor, manifold.logmap0(anchor),
            tuple(record.prototype_id for record, _ in alpha_records), dict(sorted(all_distances.items())),
            domain_weights, cluster_weights,
            {record.prototype_id: float(weight) for record, weight in alpha_records},
            prototype_owners={record.prototype_id: record.source_name for record in all_records},
            prototype_levels={record.prototype_id: record.level for record in all_records}, **common,
        )
        output.validate(); return output


def build_conditioning_strategy(
    *,
    strategy: str,
    distance: str,
    weighting: str,
    domain_temperature: float,
    cluster_temperature: float,
) -> PrototypeConditioningStrategy:
    if strategy not in _STRATEGIES:
        raise ValueError("unsupported prototype conditioning strategy")
    if distance not in _DISTANCES:
        raise ValueError("unsupported prototype distance")
    if weighting not in _WEIGHTINGS:
        raise ValueError("unsupported prototype weighting")
    for value in (domain_temperature, cluster_temperature):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError("attention temperatures must be finite and positive")
    return _ConditioningStrategy(strategy, distance, weighting, float(domain_temperature), float(cluster_temperature))


__all__ = [
    "AnchorArtifactPaths",
    "AnchorOutput",
    "PrototypeConditioningStrategy",
    "build_conditioning_strategy",
    "canonical_anchor_tensor_payload_sha256",
]
