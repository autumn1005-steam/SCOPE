"""Factorized V4 topology plans for SafePlanGen.

This representation intentionally avoids exact duplicate coordinates from the
legacy local/meso/global descriptor stack. Density is isolated as its own
coordinate; local and motif blocks are expressed mostly as density-residualized
shape/enrichment statistics. Spectral information uses fixed heat traces rather
than zero-padded ordered eigenvalues.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import ClassVar

import networkx as nx
import numpy as np
import torch
from torch import Tensor


PLAN_NAMES: tuple[str, ...] = (
    "log1p_n",
    "density",
    "degree_resid_q10",
    "degree_resid_q25",
    "degree_resid_q50",
    "degree_resid_q75",
    "degree_resid_q90",
    "clustering_resid_q25",
    "clustering_resid_q50",
    "clustering_resid_q75",
    "triangle_log_enrichment",
    "wedge_log_enrichment",
    "transitivity_logit_residual",
    "four_cycle_log_enrichment",
    "component_count_ratio",
    "largest_component_ratio",
    "heat_trace_t0p1",
    "heat_trace_t0p5",
    "heat_trace_t1",
    "heat_trace_t2",
    "heat_trace_t5",
)

PLAN_COORDINATE_TYPES: tuple[str, ...] = (
    "real", "unit",
    "real", "real", "real", "real", "real",
    "real", "real", "real",
    "real", "real", "real", "real",
    "unit", "unit",
    "unit", "unit", "unit", "unit", "unit",
)

PLAN_DIM = len(PLAN_NAMES)
PLAN_BLOCKS: dict[str, slice] = {
    "size": slice(0, 1),
    "density": slice(1, 2),
    "local_shape": slice(2, 10),
    "motif": slice(10, 14),
    "connectivity": slice(14, 16),
    "spectrum": slice(16, 21),
}
_HEAT_TIMES = (0.1, 0.5, 1.0, 2.0, 5.0)


@dataclass(frozen=True)
class TopologyPlanBatch:
    values: Tensor

    names: ClassVar[tuple[str, ...]] = PLAN_NAMES
    coordinate_types: ClassVar[tuple[str, ...]] = PLAN_COORDINATE_TYPES
    blocks: ClassVar[dict[str, slice]] = PLAN_BLOCKS

    def __post_init__(self) -> None:
        if not isinstance(self.values, Tensor) or self.values.ndim != 2:
            raise ValueError("topology plan must have shape [B,D]")
        if self.values.shape[1] != PLAN_DIM:
            raise ValueError(f"topology plan width must be {PLAN_DIM}")
        if not self.values.is_floating_point() or not torch.isfinite(self.values).all():
            raise ValueError("topology plans must be finite floating tensors")

    @property
    def batch_size(self) -> int:
        return int(self.values.shape[0])

    def block(self, name: str) -> Tensor:
        if name not in self.blocks:
            raise KeyError(name)
        return self.values[:, self.blocks[name]]

    def to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> "TopologyPlanBatch":
        kwargs: dict[str, object] = {"device": device}
        if dtype is not None:
            kwargs["dtype"] = dtype
        return TopologyPlanBatch(self.values.to(**kwargs))


def _validate_batch(adjacency: Tensor, node_mask: Tensor | None) -> tuple[Tensor, Tensor]:
    if not isinstance(adjacency, Tensor) or adjacency.ndim not in {2, 3}:
        raise ValueError("adjacency must have shape [N,N] or [B,N,N]")
    if adjacency.ndim == 2:
        adjacency = adjacency.unsqueeze(0)
    if adjacency.shape[-1] != adjacency.shape[-2] or adjacency.shape[-1] < 2:
        raise ValueError("adjacency must be square with at least two padded nodes")
    if not adjacency.is_floating_point() or not torch.isfinite(adjacency).all():
        raise ValueError("adjacency must be finite floating point")
    if torch.any(adjacency < 0):
        raise ValueError("adjacency must be nonnegative")
    if not torch.allclose(adjacency, adjacency.transpose(-1, -2)):
        raise ValueError("adjacency must be symmetric")
    if torch.count_nonzero(torch.diagonal(adjacency, dim1=-2, dim2=-1)).item() != 0:
        raise ValueError("adjacency must not contain self-loops")

    batch_size, max_nodes, _ = adjacency.shape
    if node_mask is None:
        mask = torch.ones(batch_size, max_nodes, dtype=torch.bool, device=adjacency.device)
    else:
        mask = node_mask
        if mask.ndim == 1 and batch_size == 1:
            mask = mask.unsqueeze(0)
        if not isinstance(mask, Tensor) or mask.shape != (batch_size, max_nodes) or mask.dtype != torch.bool:
            raise ValueError("node_mask must be boolean with shape [B,N]")
        if torch.any(mask.sum(dim=1) < 2):
            raise ValueError("each graph must contain at least two valid nodes")
        positions = torch.arange(max_nodes, device=mask.device).unsqueeze(0)
        expected = positions < mask.sum(dim=1, keepdim=True)
        if not torch.equal(mask, expected):
            raise ValueError("node_mask must be left-aligned and contiguous")
        valid_pairs = mask.unsqueeze(-1) & mask.unsqueeze(-2)
        if torch.count_nonzero(adjacency.masked_select(~valid_pairs)).item() != 0:
            raise ValueError("adjacency padding must be zero")
    return adjacency, mask


def _normalized_laplacian_eigenvalues(a: np.ndarray) -> np.ndarray:
    degrees = a.sum(axis=1)
    inv_sqrt = np.zeros_like(degrees, dtype=np.float64)
    positive = degrees > 0
    inv_sqrt[positive] = 1.0 / np.sqrt(degrees[positive])
    normalized = np.eye(a.shape[0], dtype=np.float64) - (inv_sqrt[:, None] * a * inv_sqrt[None, :])
    isolated = ~positive
    normalized[isolated, isolated] = 0.0
    eigenvalues = np.linalg.eigvalsh(normalized)
    return np.clip(np.real(eigenvalues), 0.0, 2.0)


def _four_cycle_density(a: np.ndarray) -> float:
    n = int(a.shape[0])
    if n < 4:
        return 0.0
    degrees = a.sum(axis=1)
    edges = float(a.sum() / 2.0)
    a2 = a @ a
    a4_trace = float(np.trace(a2 @ a2))
    wedges = float(np.sum(degrees * (degrees - 1.0) / 2.0))
    cycles = max(0.0, (a4_trace - 2.0 * edges - 4.0 * wedges) / 8.0)
    maximum = 3.0 * math.comb(n, 4)
    return cycles / maximum if maximum > 0 else 0.0


def _log_enrichment(observed: float, expected: float, eps: float = 1e-4) -> float:
    return math.log((max(observed, 0.0) + eps) / (max(expected, 0.0) + eps))


def _logit(value: float, eps: float = 1e-4) -> float:
    x = min(max(float(value), eps), 1.0 - eps)
    return math.log(x) - math.log1p(-x)


def _heat_trace_signature(eigenvalues: np.ndarray) -> list[float]:
    result: list[float] = []
    for time in _HEAT_TIMES:
        raw = float(np.mean(np.exp(-time * eigenvalues)))
        lower = math.exp(-2.0 * time)
        normalized = (raw - lower) / max(1.0 - lower, 1e-12)
        result.append(min(max(normalized, 0.0), 1.0))
    return result


def _single_plan(adjacency: Tensor) -> list[float]:
    a = (adjacency.detach().cpu().numpy() > 0).astype(np.float64)
    n = int(a.shape[0])
    g = nx.from_numpy_array(a)
    degrees = a.sum(axis=1)
    norm_degree = degrees / max(n - 1, 1)
    edges = float(a.sum() / 2.0)
    density = edges / math.comb(n, 2) if n >= 2 else 0.0

    # Local shape: remove the exact density duplicate by centering normalized
    # degrees and clustering around density before taking robust quantiles.
    degree_residual = norm_degree - density
    degree_quantiles = np.quantile(degree_residual, [0.10, 0.25, 0.50, 0.75, 0.90])
    clustering = np.asarray(list(nx.clustering(g).values()), dtype=np.float64)
    clustering_residual = clustering - density
    clustering_quantiles = np.quantile(clustering_residual, [0.25, 0.50, 0.75])

    triangle_count = float(sum(nx.triangles(g).values()) / 3.0)
    triangle_density = triangle_count / math.comb(n, 3) if n >= 3 else 0.0
    connected_triples = float(np.sum(degrees * (degrees - 1.0) / 2.0))
    max_triples = float(n * math.comb(n - 1, 2)) if n >= 3 else 0.0
    wedge_density = connected_triples / max_triples if max_triples > 0 else 0.0
    transitivity = float(nx.transitivity(g)) if n >= 3 else 0.0
    four_cycle_density = _four_cycle_density(a)

    motif = [
        _log_enrichment(triangle_density, density**3),
        _log_enrichment(wedge_density, density**2),
        _logit(transitivity) - _logit(density),
        _log_enrichment(four_cycle_density, density**4),
    ]

    components = list(nx.connected_components(g))
    component_count_ratio = len(components) / float(n)
    largest_component_ratio = max((len(component) for component in components), default=0) / float(n)

    eigenvalues = _normalized_laplacian_eigenvalues(a)
    heat = _heat_trace_signature(eigenvalues)

    row = [
        math.log1p(n),
        density,
        *degree_quantiles.tolist(),
        *clustering_quantiles.tolist(),
        *motif,
        component_count_ratio,
        largest_component_ratio,
        *heat,
    ]
    if len(row) != PLAN_DIM or not all(math.isfinite(float(value)) for value in row):
        raise FloatingPointError("failed to construct a finite topology plan")
    return [float(value) for value in row]


def compute_topology_plan_v4(
    adjacency: Tensor,
    node_mask: Tensor | None = None,
) -> TopologyPlanBatch:
    adjacency_b, mask_b = _validate_batch(adjacency, node_mask)
    rows: list[list[float]] = []
    for index in range(adjacency_b.shape[0]):
        count = int(mask_b[index].sum().item())
        rows.append(_single_plan(adjacency_b[index, :count, :count]))
    return TopologyPlanBatch(
        torch.tensor(rows, dtype=adjacency_b.dtype, device=adjacency_b.device)
    )


__all__ = [
    "PLAN_BLOCKS",
    "PLAN_COORDINATE_TYPES",
    "PLAN_DIM",
    "PLAN_NAMES",
    "TopologyPlanBatch",
    "compute_topology_plan_v4",
]
