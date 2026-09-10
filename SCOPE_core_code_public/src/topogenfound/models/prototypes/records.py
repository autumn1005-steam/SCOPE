"""Identity-rich source latent and prototype records."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor

from topogenfound.data.graph_batch import collate_graphs

if TYPE_CHECKING:
    from topogenfound.data.partitions import EvaluationGraphView, TrainGraphView
    from topogenfound.models.dataset_conditioning import DatasetConditionedGraphAEWrapper
    from topogenfound.selection.probe import TrainGraphProvider


def require_sha256(value: str, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def tensor_sha256(tensor: Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(json.dumps(list(value.shape)).encode("ascii"))
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def canonical_json_sha256(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def canonical_latent_manifest_sha256(
    source_name: str,
    mu: Tensor,
    graph_ids: tuple[str, ...],
    source_indices: tuple[int, ...],
    source_split_hash: str,
    stage1_checkpoint_sha256: str,
) -> str:
    return canonical_json_sha256(
        {
            "source_name": source_name,
            "graph_ids": graph_ids,
            "source_indices": source_indices,
            "source_split_hash": source_split_hash,
            "stage1_checkpoint_sha256": stage1_checkpoint_sha256,
            "mu_sha256": tensor_sha256(mu),
        }
    )


@dataclass(frozen=True, init=False)
class SourceLatentArtifact:
    source_name: str
    _mu: Tensor
    graph_ids: tuple[str, ...]
    source_split_hash: str
    stage1_checkpoint_sha256: str
    latent_manifest_sha256: str
    source_indices: tuple[int, ...]

    def __init__(
        self,
        source_name: str,
        mu: Tensor,
        graph_ids: tuple[str, ...],
        source_split_hash: str,
        stage1_checkpoint_sha256: str,
        latent_manifest_sha256: str,
        source_indices: tuple[int, ...] = (),
    ) -> None:
        object.__setattr__(self, "source_name", source_name)
        object.__setattr__(self, "_mu", mu.detach().cpu().clone())
        object.__setattr__(self, "graph_ids", tuple(graph_ids))
        object.__setattr__(self, "source_split_hash", source_split_hash)
        object.__setattr__(self, "stage1_checkpoint_sha256", stage1_checkpoint_sha256)
        object.__setattr__(self, "latent_manifest_sha256", latent_manifest_sha256)
        object.__setattr__(self, "source_indices", tuple(source_indices))
        self.validate_content()

    @property
    def mu(self) -> Tensor:
        return self._mu.clone()

    def validate_content(self) -> None:
        if not isinstance(self.source_name, str) or not self.source_name.strip():
            raise ValueError("source_name must not be empty")
        if not isinstance(self.source_split_hash, str) or not self.source_split_hash.strip():
            raise ValueError("source_split_hash must not be empty")
        require_sha256(self.stage1_checkpoint_sha256, "stage1_checkpoint_sha256")
        require_sha256(self.latent_manifest_sha256, "latent_manifest_sha256")
        if self._mu.ndim != 2 or self._mu.shape[0] < 1 or not torch.is_floating_point(self._mu) or not torch.isfinite(self._mu).all():
            raise ValueError("mu must be a finite nonempty floating [N,D] tensor")
        if self.graph_ids != tuple(sorted(self.graph_ids)):
            raise ValueError("graph_ids must use stable sorted order")
        if len(self.graph_ids) != len(self._mu) or len(set(self.graph_ids)) != len(self.graph_ids):
            raise ValueError("graph_ids must map one-to-one to mu rows")
        if len(self.source_indices) != len(self.graph_ids) or len(set(self.source_indices)) != len(self.source_indices):
            raise ValueError("source_indices must map one-to-one to graph IDs")
        if any(not isinstance(index, int) or isinstance(index, bool) or index < 0 for index in self.source_indices):
            raise ValueError("source_indices must be nonnegative integers")
        expected = canonical_latent_manifest_sha256(
            self.source_name,
            self._mu,
            self.graph_ids,
            self.source_indices,
            self.source_split_hash,
            self.stage1_checkpoint_sha256,
        )
        if self.latent_manifest_sha256 != expected:
            raise ValueError("latent manifest SHA-256 differs from current content")


@dataclass(frozen=True)
class PrototypeRecord:
    prototype_id: str
    source_name: str
    level: Literal["domain", "cluster"]
    cluster_id: int | None
    center: Tensor
    cluster_size: int
    geometry: str
    curvature_magnitude: float
    sectional_curvature: float
    source_split_hash: str
    stage1_checkpoint_sha256: str
    latent_manifest_sha256: str
    inertia: float | None = None
    iterations: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "center", self.center.detach().cpu().clone())


def bind_model_stage1_provenance(
    model: DatasetConditionedGraphAEWrapper,
    *,
    checkpoint_sha256: str,
    source_split_hashes: Mapping[str, str],
) -> None:
    require_sha256(checkpoint_sha256, "checkpoint_sha256")
    names = tuple(model.embedding_table.index.source_names)
    if set(source_split_hashes) != set(names):
        raise ValueError("Stage-I provenance selected sources differ from embedding table")
    checked = {}
    for name in names:
        value = source_split_hashes[name]
        if not isinstance(value, str) or not value.strip():
            raise ValueError("source split hashes must be nonempty strings")
        checked[name] = value
    setattr(model, "_stage1_checkpoint_sha256", checkpoint_sha256)
    setattr(model, "_stage1_source_split_hashes", MappingProxyType(checked))


def export_source_mu_latents(
    model: DatasetConditionedGraphAEWrapper,
    source_views: Mapping[str, TrainGraphView | EvaluationGraphView],
    provider: TrainGraphProvider,
    *,
    checkpoint_sha256: str,
    max_nodes: int | None = None,
) -> Mapping[str, SourceLatentArtifact]:
    """Export exact selected-source ``mu`` rows with recomputable provenance."""

    # Keep the selection stack optional for users who only need SCOPE's core
    # structural-control and hashing utilities.
    from topogenfound.data.partitions import require_train_view

    require_sha256(checkpoint_sha256, "checkpoint_sha256")
    selected_names = tuple(model.embedding_table.index.source_names)
    if set(source_views) != set(selected_names) or not source_views:
        raise ValueError("source views must equal embedding-table selected sources")
    if max_nodes is None:
        max_nodes = int(model.graph_ae.decoder.max_nodes)
    if not isinstance(max_nodes, int) or isinstance(max_nodes, bool) or max_nodes < 1:
        raise ValueError("max_nodes must be a positive integer")
    checked: dict[str, TrainGraphView] = {}
    for source in selected_names:
        view = require_train_view(source_views[source])
        if view.role != "train":
            raise ValueError("source latent export requires source train views")
        if source != view.dataset_name:
            raise ValueError("source mapping key differs from view dataset")
        checked[source] = view

    bind_model_stage1_provenance(
        model,
        checkpoint_sha256=checkpoint_sha256,
        source_split_hashes={name: checked[name].split_hash for name in selected_names},
    )
    was_training = model.training
    model.eval()
    parameter = next(model.parameters(), None)
    device = parameter.device if parameter is not None else torch.device("cpu")
    exported: dict[str, SourceLatentArtifact] = {}
    try:
        with torch.no_grad():
            for source in sorted(checked):
                view = checked[source]
                identity_resolver = getattr(provider, "get_graph_ids", None)
                if not callable(identity_resolver):
                    raise TypeError("source export provider must expose an identity manifest")
                expected_ids = tuple(identity_resolver(view))
                if len(expected_ids) != len(view.indices) or len(set(expected_ids)) != len(expected_ids):
                    raise ValueError("provider identity manifest cardinality differs from source view")
                graphs = tuple(provider.get_graphs(view))
                if len(graphs) != len(view.indices):
                    raise ValueError("provider graph cardinality differs from source view")
                actual_ids = tuple(graph.graph_id for graph in graphs)
                if actual_ids != expected_ids:
                    raise ValueError("provider graph identities differ from identity manifest")
                if any(graph.dataset_id != source for graph in graphs):
                    raise ValueError("graph source identity differs from source view")
                ordered = sorted(zip(actual_ids, view.indices, graphs), key=lambda item: item[0])
                graph_ids = tuple(item[0] for item in ordered)
                source_indices = tuple(item[1] for item in ordered)
                batch = collate_graphs(tuple(item[2] for item in ordered), max_nodes=max_nodes).to(device)
                mu = model.encode_mu(batch).detach().cpu().clone()
                manifest = canonical_latent_manifest_sha256(
                    source,
                    mu,
                    graph_ids,
                    source_indices,
                    view.split_hash,
                    checkpoint_sha256,
                )
                exported[source] = SourceLatentArtifact(
                    source,
                    mu,
                    graph_ids,
                    view.split_hash,
                    checkpoint_sha256,
                    manifest,
                    source_indices,
                )
    finally:
        model.train(was_training)
    return MappingProxyType(exported)


__all__ = [
    "PrototypeRecord",
    "SourceLatentArtifact",
    "bind_model_stage1_provenance",
    "canonical_json_sha256",
    "canonical_latent_manifest_sha256",
    "export_source_mu_latents",
    "require_sha256",
    "tensor_sha256",
]
