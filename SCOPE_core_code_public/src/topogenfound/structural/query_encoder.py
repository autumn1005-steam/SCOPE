"""Permutation-invariant structural query/key encoders for TopoRouter."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn

from .descriptors import StructuralDescriptorBatch


class StructuralQueryEncoder(nn.Module):
    """One shared DeepSets encoder per structural scale."""

    scale_names = ("local", "meso", "global")

    def __init__(self, input_dims: Mapping[str, int], query_dim: int) -> None:
        super().__init__()
        if set(input_dims) != set(self.scale_names):
            raise ValueError("input_dims must contain exactly local/meso/global")
        if isinstance(query_dim, bool) or not isinstance(query_dim, int) or query_dim < 1:
            raise ValueError("query_dim must be a positive integer")
        self.input_dims = {name: int(input_dims[name]) for name in self.scale_names}
        if any(value < 1 for value in self.input_dims.values()):
            raise ValueError("input dimensions must be positive")
        self.query_dim = query_dim
        self.phi = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(self.input_dims[name], query_dim),
                    nn.SiLU(),
                    nn.Linear(query_dim, query_dim),
                    nn.SiLU(),
                )
                for name in self.scale_names
            }
        )
        self.rho = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(query_dim, query_dim),
                    nn.SiLU(),
                    nn.Linear(query_dim, query_dim),
                )
                for name in self.scale_names
            }
        )

    @staticmethod
    def _scale_tensor(descriptors: StructuralDescriptorBatch, name: str) -> Tensor:
        if name == "local":
            return descriptors.local
        if name == "meso":
            return descriptors.meso
        if name == "global":
            return descriptors.global_
        raise KeyError(name)

    def encode_support(self, descriptors: StructuralDescriptorBatch) -> Tensor:
        """Encode one support set to `[M,Q]` using permutation-invariant mean pooling."""

        outputs: list[Tensor] = []
        for name in self.scale_names:
            values = self._scale_tensor(descriptors, name)
            if values.shape[1] != self.input_dims[name]:
                raise ValueError(f"{name} descriptor width differs from encoder input")
            embedded = self.phi[name](values)
            outputs.append(self.rho[name](embedded.mean(dim=0)))
        result = torch.stack(outputs, dim=0)
        if not torch.isfinite(result).all():
            raise ValueError("query encoder produced nonfinite output")
        return result

    def encode_sources(
        self,
        source_descriptors: Mapping[str, StructuralDescriptorBatch],
        *,
        source_order: Sequence[str],
    ) -> Tensor:
        """Encode source support sets to `[S,M,Q]` in an explicit stable order."""

        order = tuple(source_order)
        if not order or len(set(order)) != len(order):
            raise ValueError("source_order must contain unique source names")
        if set(order) != set(source_descriptors):
            raise ValueError("source_order must match source descriptor keys")
        return torch.stack([self.encode_support(source_descriptors[name]) for name in order], dim=0)


__all__ = ["StructuralQueryEncoder"]
