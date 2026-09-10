"""Deterministic target few-shot prototype queries."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal

import torch
from torch import Tensor, nn

from topogenfound.data.partitions import (
    EvaluationGraphView,
    PartitionAccessError,
    TrainGraphView,
    require_train_view,
)
from topogenfound.geometry.poincare import PoincareBall
from topogenfound.models.prototypes.target_calibration import TargetLatentArtifact
from topogenfound.models.prototypes.records import canonical_json_sha256, require_sha256, tensor_sha256


def canonical_target_query_sha256(
    query: Tensor,
    graph_ids: tuple[str, ...],
    target_indices: tuple[int, ...],
    target_fewshot_hash: str,
    mode: str,
    target_name: str,
    stage1_checkpoint_sha256: str,
    source_split_hashes: Mapping[str, str],
) -> str:
    return canonical_json_sha256(
        {
            "query_sha256": tensor_sha256(query),
            "graph_ids": graph_ids,
            "target_indices": target_indices,
            "target_fewshot_hash": target_fewshot_hash,
            "mode": mode,
            "target_name": target_name,
            "stage1_checkpoint_sha256": stage1_checkpoint_sha256,
            "source_split_hashes": dict(sorted(source_split_hashes.items())),
        }
    )


@dataclass(frozen=True, init=False)
class TargetQueryArtifact:
    _query: Tensor
    graph_ids: tuple[str, ...]
    target_indices: tuple[int, ...]
    target_fewshot_hash: str
    mode: str
    target_name: str
    stage1_checkpoint_sha256: str
    source_split_hashes: Mapping[str, str]
    target_query_sha256: str

    def __init__(
        self,
        query: Tensor,
        graph_ids: tuple[str, ...],
        target_fewshot_hash: str,
        mode: str,
        target_name: str,
        stage1_checkpoint_sha256: str,
        source_split_hashes: Mapping[str, str],
        target_indices: tuple[int, ...],
        target_query_sha256: str | None = None,
    ) -> None:
        cloned = query.detach().cpu().clone()
        hashes = MappingProxyType(dict(sorted(source_split_hashes.items())))
        digest = target_query_sha256 or canonical_target_query_sha256(
            cloned,
            tuple(graph_ids),
            tuple(target_indices),
            target_fewshot_hash,
            mode,
            target_name,
            stage1_checkpoint_sha256,
            hashes,
        )
        object.__setattr__(self, "_query", cloned)
        object.__setattr__(self, "graph_ids", tuple(graph_ids))
        object.__setattr__(self, "target_indices", tuple(target_indices))
        object.__setattr__(self, "target_fewshot_hash", target_fewshot_hash)
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "target_name", target_name)
        object.__setattr__(self, "stage1_checkpoint_sha256", stage1_checkpoint_sha256)
        object.__setattr__(self, "source_split_hashes", hashes)
        object.__setattr__(self, "target_query_sha256", digest)
        self.validate_content()

    @property
    def query(self) -> Tensor:
        return self._query.clone()

    def validate_content(self) -> None:
        if self._query.ndim != 1 or not torch.is_floating_point(self._query) or not torch.isfinite(self._query).all():
            raise ValueError("target query must be one finite floating vector")
        if (
            not self.graph_ids
            or any(not isinstance(graph_id, str) or not graph_id.strip() for graph_id in self.graph_ids)
            or self.graph_ids != tuple(sorted(self.graph_ids))
            or len(set(self.graph_ids)) != len(self.graph_ids)
        ):
            raise ValueError("target query graph IDs must be nonempty, unique, and sorted")
        if (
            any(
                not isinstance(index, int) or isinstance(index, bool) or index < 0
                for index in self.target_indices
            )
            or len(self.target_indices) != len(self.graph_ids)
            or len(set(self.target_indices)) != len(self.target_indices)
        ):
            raise ValueError("target query indices must map one-to-one to graph IDs")
        if not self.target_name.strip() or not self.target_fewshot_hash.strip():
            raise ValueError("target query identity must be nonempty")
        if self.mode not in {"mean_query", "mlp_query"}:
            raise ValueError("target query mode is invalid")
        require_sha256(self.stage1_checkpoint_sha256, "stage1_checkpoint_sha256")
        if not self.source_split_hashes:
            raise ValueError("target query source split provenance must not be empty")
        expected = canonical_target_query_sha256(
            self._query,
            self.graph_ids,
            self.target_indices,
            self.target_fewshot_hash,
            self.mode,
            self.target_name,
            self.stage1_checkpoint_sha256,
            self.source_split_hashes,
        )
        if self.target_query_sha256 != expected:
            raise ValueError("target query SHA-256 differs from current content")


class TargetPrototypeQuery(nn.Module):
    """Map deterministic target ``mu`` rows to one point on the ball."""

    def __init__(
        self,
        mode: Literal["mean_query", "mlp_query"],
        latent_dim: int,
        *,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if (
            mode not in {"mean_query", "mlp_query"}
            or not isinstance(latent_dim, int)
            or isinstance(latent_dim, bool)
            or latent_dim < 1
            or not isinstance(seed, int)
            or isinstance(seed, bool)
            or seed < 0
        ):
            raise ValueError("invalid target query configuration")
        self.mode = mode
        self.latent_dim = latent_dim
        self.seed = seed
        if mode == "mean_query":
            self.mlp = None
        else:
            with torch.random.fork_rng(devices=[]):
                self.mlp = nn.Sequential(
                    nn.Linear(latent_dim, latent_dim),
                    nn.SiLU(),
                    nn.Linear(latent_dim, latent_dim),
                )
            generator = torch.Generator(device="cpu").manual_seed(seed)
            with torch.no_grad():
                assert self.mlp is not None
                identity = torch.eye(latent_dim)
                for layer in (self.mlp[0], self.mlp[2]):
                    noise = torch.randn(
                        (latent_dim, latent_dim), generator=generator
                    ) * 1e-4
                    layer.weight.copy_(identity + noise)
                    layer.bias.zero_()

    def forward(self, mu_latents: Tensor, manifold: PoincareBall) -> Tensor:
        if (
            not isinstance(mu_latents, Tensor)
            or mu_latents.ndim != 2
            or mu_latents.shape[0] < 1
            or mu_latents.shape[1] != self.latent_dim
            or not torch.is_floating_point(mu_latents)
            or not torch.isfinite(mu_latents).all()
        ):
            raise ValueError(
                f"mu_latents must be finite with shape [N,{self.latent_dim}]"
            )
        if not isinstance(manifold, PoincareBall):
            raise TypeError("manifold must be a PoincareBall")
        tangent = mu_latents.mean(dim=0)
        if self.mlp is not None:
            parameter = next(self.mlp.parameters())
            tangent = self.mlp(tangent.to(dtype=parameter.dtype)).to(
                dtype=mu_latents.dtype
            )
        return manifold.expmap0(tangent)


def build_target_query(
    query_model: TargetPrototypeQuery,
    target_view: TrainGraphView | EvaluationGraphView,
    target_latents: TargetLatentArtifact,
    manifold: PoincareBall,
) -> TargetQueryArtifact:
    """Build a query after validating exact few-shot identity and row order."""

    if not isinstance(query_model, TargetPrototypeQuery):
        raise TypeError("query_model must be TargetPrototypeQuery")
    target = require_train_view(target_view)
    if target.role != "fewshot_train":
        raise PartitionAccessError(
            f"target query requires fewshot_train, received {target.role!r}"
        )
    if not isinstance(target_latents, TargetLatentArtifact):
        raise TypeError("target_latents must be TargetLatentArtifact")
    target_latents.validate_content()
    if target_latents.target_fewshot_hash != target.split_hash:
        raise ValueError("target latent few-shot hash differs from target view")
    if target_latents.target_name and target_latents.target_name != target.dataset_name:
        raise ValueError("target latent dataset identity differs from target view")
    if len(target_latents.graph_ids) != len(target.indices):
        raise ValueError("target latent graph count differs from target view")
    if set(target_latents.target_indices) != set(target.indices):
        raise ValueError("target latent indices differ from target view")
    ordered = target_latents.reordered(tuple(sorted(target_latents.graph_ids)))
    query = query_model(ordered.mu, manifold)
    return TargetQueryArtifact(
        query,
        ordered.graph_ids,
        target.split_hash,
        query_model.mode,
        target.dataset_name,
        ordered.stage1_checkpoint_sha256,
        ordered.source_split_hashes,
        ordered.target_indices,
    )


__all__ = [
    "TargetPrototypeQuery",
    "TargetQueryArtifact",
    "build_target_query",
    "canonical_target_query_sha256",
]
