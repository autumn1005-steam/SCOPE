"""Multi-scale structural descriptors for TopoRouter routing evidence.

Descriptors are computed only on the literal unpadded graph extent.  They are
handcrafted evidence for routing/query construction, not hard constraints used
for graph repair at sampling time.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import networkx as nx
import numpy as np
import torch
from torch import Tensor


LOCAL_DIM = 12
MESO_DIM = 8
GLOBAL_DIM = 12
SCALE_NAMES = ("local", "meso", "global")


@dataclass(frozen=True)
class StructuralDescriptorBatch:
    """Batched local, mesoscopic and global graph descriptors."""

    local: Tensor
    meso: Tensor
    global_: Tensor

    def __post_init__(self) -> None:
        expected = ((self.local, LOCAL_DIM), (self.meso, MESO_DIM), (self.global_, GLOBAL_DIM))
        batch_size: int | None = None
        for value, width in expected:
            if not isinstance(value, Tensor) or value.ndim != 2 or value.shape[1] != width:
                raise ValueError(f"descriptor tensor must have shape [B,{width}]")
            if not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError("descriptors must be finite floating tensors")
            if batch_size is None:
                batch_size = int(value.shape[0])
            elif value.shape[0] != batch_size:
                raise ValueError("descriptor scales must share batch size")

    @property
    def batch_size(self) -> int:
        return int(self.local.shape[0])

    def to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> "StructuralDescriptorBatch":
        kwargs = {"device": device}
        if dtype is not None:
            kwargs["dtype"] = dtype
        return StructuralDescriptorBatch(
            self.local.to(**kwargs),
            self.meso.to(**kwargs),
            self.global_.to(**kwargs),
        )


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
        if adjacency.ndim == 3 and mask.ndim == 1 and batch_size == 1:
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


def _finite(value: float) -> float:
    return float(value) if math.isfinite(float(value)) else 0.0


def _normalized_laplacian_eigenvalues(a: np.ndarray) -> np.ndarray:
    degrees = a.sum(axis=1)
    inv_sqrt = np.zeros_like(degrees, dtype=np.float64)
    positive = degrees > 0
    inv_sqrt[positive] = 1.0 / np.sqrt(degrees[positive])
    normalized = np.eye(a.shape[0], dtype=np.float64) - (inv_sqrt[:, None] * a * inv_sqrt[None, :])
    isolated = ~positive
    normalized[isolated, isolated] = 0.0
    eigenvalues = np.linalg.eigvalsh(normalized)
    eigenvalues = np.clip(np.real(eigenvalues), 0.0, 2.0)
    return np.sort(eigenvalues)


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


def _single_descriptors(adjacency: Tensor) -> tuple[list[float], list[float], list[float]]:
    a = (adjacency.detach().cpu().numpy() > 0).astype(np.float64)
    n = int(a.shape[0])
    g = nx.from_numpy_array(a)
    degrees = a.sum(axis=1)
    norm_degree = degrees / max(n - 1, 1)

    hist, _ = np.histogram(norm_degree, bins=np.linspace(0.0, 1.0, 9))
    hist = hist.astype(np.float64) / max(n, 1)
    degree_mean = float(norm_degree.mean())
    degree_std = float(norm_degree.std())
    if degree_std > 1e-12:
        degree_skew = float(np.mean(((norm_degree - degree_mean) / degree_std) ** 3))
    else:
        degree_skew = 0.0
    clustering_values = np.array(list(nx.clustering(g).values()), dtype=np.float64)
    clustering_mean = float(clustering_values.mean()) if clustering_values.size else 0.0
    local = [*hist.tolist(), degree_mean, degree_std, degree_skew, clustering_mean]

    triangle_count = float(sum(nx.triangles(g).values()) / 3.0)
    triangle_density = triangle_count / math.comb(n, 3) if n >= 3 else 0.0
    connected_triples = float(np.sum(degrees * (degrees - 1.0) / 2.0))
    max_triples = float(n * math.comb(n - 1, 2)) if n >= 3 else 0.0
    wedge_density = connected_triples / max_triples if max_triples > 0 else 0.0
    transitivity = _finite(nx.transitivity(g))
    if a.sum() > 0 and np.unique(degrees).size > 1:
        assortativity = _finite(nx.degree_assortativity_coefficient(g))
    else:
        assortativity = 0.0
    clustering_std = float(clustering_values.std()) if clustering_values.size else 0.0
    components = list(nx.connected_components(g))
    component_count = len(components)
    normalized_components = component_count / n
    largest_ratio = max((len(component) for component in components), default=0) / n
    meso = [
        triangle_density,
        wedge_density,
        transitivity,
        assortativity,
        clustering_std,
        normalized_components,
        largest_ratio,
        _four_cycle_density(a),
    ]

    edges = float(a.sum() / 2.0)
    density = edges / math.comb(n, 2) if n >= 2 else 0.0
    eig = _normalized_laplacian_eigenvalues(a)
    algebraic_connectivity = float(eig[1]) if n > 1 else 0.0
    first_seven = np.zeros(7, dtype=np.float64)
    first_seven[: min(7, len(eig))] = eig[:7]
    global_values = [
        math.log1p(n),
        density,
        algebraic_connectivity,
        normalized_components,
        largest_ratio,
        *first_seven.tolist(),
    ]

    return (
        [_finite(v) for v in local],
        [_finite(v) for v in meso],
        [_finite(v) for v in global_values],
    )


def compute_structural_descriptors(adjacency: Tensor, node_mask: Tensor | None = None) -> StructuralDescriptorBatch:
    """Compute finite multi-scale descriptors on one graph or a padded batch."""

    adjacency_b, mask_b = _validate_batch(adjacency, node_mask)
    local_rows: list[list[float]] = []
    meso_rows: list[list[float]] = []
    global_rows: list[list[float]] = []
    for index in range(adjacency_b.shape[0]):
        count = int(mask_b[index].sum().item())
        local, meso, global_values = _single_descriptors(adjacency_b[index, :count, :count])
        local_rows.append(local)
        meso_rows.append(meso)
        global_rows.append(global_values)
    dtype = adjacency_b.dtype
    device = adjacency_b.device
    return StructuralDescriptorBatch(
        torch.tensor(local_rows, dtype=dtype, device=device),
        torch.tensor(meso_rows, dtype=dtype, device=device),
        torch.tensor(global_rows, dtype=dtype, device=device),
    )


__all__ = [
    "GLOBAL_DIM",
    "LOCAL_DIM",
    "MESO_DIM",
    "SCALE_NAMES",
    "StructuralDescriptorBatch",
    "compute_structural_descriptors",
]
