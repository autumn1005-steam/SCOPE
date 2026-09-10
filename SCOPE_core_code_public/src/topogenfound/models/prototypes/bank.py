"""Validated deterministic source-only hierarchical prototype bank."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import math
from types import MappingProxyType

import torch
from torch import Tensor

from topogenfound.data.partitions import EvaluationGraphView, TrainGraphView, require_train_view
from topogenfound.geometry.poincare import PoincareBall
from topogenfound.models.prototypes.cluster import build_cluster_prototypes
from topogenfound.models.prototypes.clustering import deterministic_tangent_kmeans
from topogenfound.models.prototypes.domain import build_domain_prototype
from topogenfound.models.prototypes.records import (
    PrototypeRecord,
    SourceLatentArtifact,
    canonical_json_sha256,
    require_sha256,
    tensor_sha256,
)


def _clone_record(record: PrototypeRecord) -> PrototypeRecord:
    if not isinstance(record, PrototypeRecord) or not isinstance(record.center, Tensor):
        raise ValueError("prototype records must contain tensor centers")
    return replace(record, center=record.center.detach().cpu().clone())


@dataclass(frozen=True, init=False)
class HierarchicalPrototypeBank:
    _domain_records: tuple[PrototypeRecord, ...]
    _cluster_records: tuple[PrototypeRecord, ...]
    _cluster_assignments: Mapping[str, Tensor]
    _source_graph_ids: Mapping[str, tuple[str, ...]]
    curvature_magnitude: float
    sectional_curvature: float
    num_clusters: int
    backend: str
    seed: int
    n_init: int
    max_iter: int

    def __init__(
        self,
        domain_records,
        cluster_records,
        cluster_assignments,
        source_graph_ids,
        curvature_magnitude,
        sectional_curvature,
        num_clusters,
        backend,
        seed,
        n_init,
        max_iter,
    ) -> None:
        object.__setattr__(self, "_domain_records", tuple(_clone_record(record) for record in domain_records))
        object.__setattr__(self, "_cluster_records", tuple(_clone_record(record) for record in cluster_records))
        object.__setattr__(
            self,
            "_cluster_assignments",
            MappingProxyType(
                {
                    source: value.detach().cpu().clone()
                    for source, value in sorted(cluster_assignments.items())
                }
            ),
        )
        object.__setattr__(
            self,
            "_source_graph_ids",
            MappingProxyType(
                {source: tuple(ids) for source, ids in sorted(source_graph_ids.items())}
            ),
        )
        object.__setattr__(self, "curvature_magnitude", curvature_magnitude)
        object.__setattr__(self, "sectional_curvature", sectional_curvature)
        object.__setattr__(self, "num_clusters", num_clusters)
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "n_init", n_init)
        object.__setattr__(self, "max_iter", max_iter)
        self.validate()

    @property
    def domain_records(self) -> tuple[PrototypeRecord, ...]:
        return tuple(_clone_record(record) for record in self._domain_records)

    @property
    def cluster_records(self) -> tuple[PrototypeRecord, ...]:
        return tuple(_clone_record(record) for record in self._cluster_records)

    @property
    def records(self) -> tuple[PrototypeRecord, ...]:
        return self.domain_records + self.cluster_records

    @property
    def cluster_assignments(self) -> Mapping[str, Tensor]:
        return MappingProxyType(
            {source: value.clone() for source, value in self._cluster_assignments.items()}
        )

    @property
    def source_graph_ids(self) -> Mapping[str, tuple[str, ...]]:
        return MappingProxyType(dict(self._source_graph_ids))

    @property
    def stage1_checkpoint_sha256(self) -> str:
        return self._domain_records[0].stage1_checkpoint_sha256

    @property
    def source_split_hashes(self) -> Mapping[str, str]:
        return MappingProxyType(
            {record.source_name: record.source_split_hash for record in self._domain_records}
        )

    @classmethod
    def fit(
        cls,
        source_latents: Mapping[str, SourceLatentArtifact],
        source_views: Mapping[str, TrainGraphView | EvaluationGraphView],
        manifold: PoincareBall,
        *,
        num_clusters: int,
        backend: str,
        seed: int,
        n_init: int = 10,
        max_iter: int = 100,
    ) -> "HierarchicalPrototypeBank":
        if set(source_latents) != set(source_views) or not source_latents:
            raise ValueError("source domains differ")
        checkpoints = {
            artifact.stage1_checkpoint_sha256 for artifact in source_latents.values()
        }
        if len(checkpoints) != 1:
            raise ValueError("source latents require one shared Stage-I checkpoint")
        checked: dict[str, TrainGraphView] = {}
        for source, raw_view in sorted(source_views.items()):
            view = require_train_view(raw_view)
            if view.role != "train":
                raise ValueError("prototype inputs must be source train")
            if source != view.dataset_name:
                raise ValueError("source mapping key differs from view dataset")
            checked[source] = view
        domains: list[PrototypeRecord] = []
        clusters: list[PrototypeRecord] = []
        assignments: dict[str, Tensor] = {}
        graph_ids: dict[str, tuple[str, ...]] = {}
        for source, view in checked.items():
            artifact = source_latents[source]
            artifact.validate_content()
            if artifact.source_name != source or artifact.source_split_hash != view.split_hash:
                raise ValueError("source latent provenance differs from source view")
            if len(artifact.graph_ids) != len(view.indices) or set(artifact.source_indices) != set(view.indices):
                raise ValueError("source latent identities differ from source view indices")
            result = deterministic_tangent_kmeans(
                artifact.mu,
                num_clusters=num_clusters,
                backend=backend,
                seed=seed,
                n_init=n_init,
                max_iter=max_iter,
            )
            domains.append(build_domain_prototype(artifact, manifold))
            clusters.extend(build_cluster_prototypes(artifact, result, manifold))
            assignments[source] = result.assignments
            graph_ids[source] = artifact.graph_ids
        return cls(
            domains,
            clusters,
            assignments,
            graph_ids,
            manifold.curvature_magnitude,
            manifold.sectional_curvature,
            num_clusters,
            backend,
            seed,
            n_init,
            max_iter,
        )

    def validate(self) -> None:
        if (
            not isinstance(self.curvature_magnitude, (int, float))
            or isinstance(self.curvature_magnitude, bool)
            or not isinstance(self.sectional_curvature, (int, float))
            or isinstance(self.sectional_curvature, bool)
            or not math.isfinite(self.curvature_magnitude)
            or self.curvature_magnitude <= 0
            or self.sectional_curvature != -self.curvature_magnitude
        ):
            raise ValueError("prototype bank curvature must use magnitude c and sectional curvature -c")
        if self.backend not in {"sklearn", "torch"}:
            raise ValueError("prototype bank backend is invalid")
        for value, label in ((self.num_clusters, "num_clusters"), (self.n_init, "n_init"), (self.max_iter, "max_iter")):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"prototype bank {label} must be a positive integer")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("prototype bank seed must be a nonnegative integer")
        sources = tuple(sorted(self._source_graph_ids))
        if not sources or any(not isinstance(source, str) or not source.strip() for source in sources) or set(self._cluster_assignments) != set(sources):
            raise ValueError("prototype bank source mappings differ")
        expected_domain_ids = tuple(f"domain:{source}" for source in sources)
        if tuple(record.prototype_id for record in self._domain_records) != expected_domain_ids:
            raise ValueError("domain prototype IDs must be unique, canonical, and sorted")
        expected_cluster_ids = tuple(
            f"cluster:{source}:{cluster_id}"
            for source in sources
            for cluster_id in range(self.num_clusters)
        )
        if tuple(record.prototype_id for record in self._cluster_records) != expected_cluster_ids:
            raise ValueError("cluster prototype IDs must be unique, canonical, and sorted")
        checkpoints = {record.stage1_checkpoint_sha256 for record in (*self._domain_records, *self._cluster_records)}
        if len(checkpoints) != 1:
            raise ValueError("prototype records must share one Stage-I checkpoint")
        require_sha256(next(iter(checkpoints)), "stage1_checkpoint_sha256")
        dimension = self._domain_records[0].center.numel()
        center_dtype = self._domain_records[0].center.dtype
        manifold = PoincareBall(self.curvature_magnitude)
        for record in (*self._domain_records, *self._cluster_records):
            if record.level not in {"domain", "cluster"} or record.geometry != "poincare":
                raise ValueError("prototype record level or geometry is invalid")
            if record.center.ndim != 1 or record.center.numel() != dimension or record.center.dtype != center_dtype or not torch.is_floating_point(record.center) or not torch.isfinite(record.center).all():
                raise ValueError("prototype centers must be finite same-dimensional vectors")
            if record.center.norm().item() >= manifold.radius:
                raise ValueError("prototype center must lie inside the Poincare ball")
            if record.curvature_magnitude != self.curvature_magnitude or record.sectional_curvature != self.sectional_curvature:
                raise ValueError("prototype record curvature differs from bank")
            if not isinstance(record.cluster_size, int) or isinstance(record.cluster_size, bool) or record.cluster_size < 1:
                raise ValueError("prototype cluster size must be positive")
            require_sha256(record.latent_manifest_sha256, "latent_manifest_sha256")
            if not isinstance(record.source_split_hash, str) or not record.source_split_hash.strip():
                raise ValueError("prototype source split hash must not be empty")
        for source_index, source in enumerate(sources):
            graph_ids = self._source_graph_ids[source]
            if graph_ids != tuple(sorted(graph_ids)) or not graph_ids or len(set(graph_ids)) != len(graph_ids) or any(not isinstance(graph_id, str) or not graph_id.strip() for graph_id in graph_ids):
                raise ValueError("source graph IDs must be nonempty, unique, and sorted")
            domain = self._domain_records[source_index]
            if domain.source_name != source or domain.level != "domain" or domain.cluster_id is not None or domain.cluster_size != len(graph_ids):
                raise ValueError("domain prototype schema or graph total is invalid")
            if domain.inertia is not None or domain.iterations is not None:
                raise ValueError("domain prototypes must not carry clustering metrics")
            clusters = self._cluster_records[
                source_index * self.num_clusters : (source_index + 1) * self.num_clusters
            ]
            if any(
                record.source_name != source
                or record.level != "cluster"
                or record.cluster_id != index
                or record.source_split_hash != domain.source_split_hash
                or record.stage1_checkpoint_sha256 != domain.stage1_checkpoint_sha256
                or record.latent_manifest_sha256 != domain.latent_manifest_sha256
                for index, record in enumerate(clusters)
            ):
                raise ValueError("cluster prototype owner, level, or provenance is invalid")
            if any(
                record.inertia is None
                or not isinstance(record.inertia, (int, float))
                or isinstance(record.inertia, bool)
                or not math.isfinite(float(record.inertia))
                or float(record.inertia) < 0
                or not isinstance(record.iterations, int)
                or isinstance(record.iterations, bool)
                or record.iterations < 1
                or record.iterations > self.max_iter
                for record in clusters
            ):
                raise ValueError("cluster prototype metrics are invalid")
            if len({float(record.inertia) for record in clusters}) != 1 or len({record.iterations for record in clusters}) != 1:
                raise ValueError("clusters within a source must share one fit metric record")
            assignments = self._cluster_assignments[source]
            if assignments.ndim != 1 or assignments.dtype != torch.long or len(assignments) != len(graph_ids):
                raise ValueError("cluster assignment shape or type is invalid")
            if (assignments < 0).any() or (assignments >= self.num_clusters).any():
                raise ValueError("cluster assignment value is invalid")
            sizes = torch.bincount(assignments, minlength=self.num_clusters)
            expected_sizes = torch.tensor([record.cluster_size for record in clusters])
            if not torch.equal(sizes, expected_sizes) or int(sizes.sum()) != len(graph_ids):
                raise ValueError("cluster size and assignment bincount differ")

    def clusters_for(self, source_name: str) -> tuple[PrototypeRecord, ...]:
        records = tuple(record for record in self._cluster_records if record.source_name == source_name)
        if not records:
            raise KeyError(f"unknown source domain: {source_name!r}")
        return tuple(_clone_record(record) for record in records)

    def owner(self, prototype_id: str) -> tuple[str, int]:
        for record in self._cluster_records:
            if record.prototype_id == prototype_id:
                assert record.cluster_id is not None
                return record.source_name, record.cluster_id
        raise KeyError(f"unknown cluster prototype: {prototype_id!r}")

    def metadata_dict(self) -> dict[str, object]:
        def metadata(record: PrototypeRecord) -> dict[str, object]:
            return {
                "prototype_id": record.prototype_id,
                "source_name": record.source_name,
                "level": record.level,
                "cluster_id": record.cluster_id,
                "geometry": record.geometry,
                "curvature_magnitude": record.curvature_magnitude,
                "sectional_curvature": record.sectional_curvature,
                "source_split_hash": record.source_split_hash,
                "stage1_checkpoint_sha256": record.stage1_checkpoint_sha256,
                "latent_manifest_sha256": record.latent_manifest_sha256,
                "inertia": record.inertia,
                "iterations": record.iterations,
            }
        return {
            "schema_version": 2,
            "curvature_magnitude": self.curvature_magnitude,
            "sectional_curvature": self.sectional_curvature,
            "num_clusters": self.num_clusters,
            "backend": self.backend,
            "seed": self.seed,
            "n_init": self.n_init,
            "max_iter": self.max_iter,
            "stage1_checkpoint_sha256": self.stage1_checkpoint_sha256,
            "source_split_hashes": dict(self.source_split_hashes),
            "source_graph_ids": {key: list(value) for key, value in self._source_graph_ids.items()},
            "records": [metadata(record) for record in (*self._domain_records, *self._cluster_records)],
        }

    def canonical_digest(self) -> str:
        payload = self.metadata_dict()
        payload["center_sha256"] = [tensor_sha256(record.center) for record in (*self._domain_records, *self._cluster_records)]
        payload["cluster_sizes"] = [record.cluster_size for record in (*self._domain_records, *self._cluster_records)]
        payload["assignments"] = {
            source: self._cluster_assignments[source].tolist() for source in sorted(self._cluster_assignments)
        }
        return canonical_json_sha256(payload)

    def save(self, path):
        self.validate()
        from topogenfound.models.prototypes.io import save_prototype_bank
        return save_prototype_bank(self, path)

    @classmethod
    def load(cls, paths):
        from topogenfound.models.prototypes.io import load_prototype_bank
        return load_prototype_bank(paths)


__all__ = ["HierarchicalPrototypeBank"]
