"""Topology-only node features computed on unpadded graph extents.

Source project: TopSHD.
Source path: audited structural-input and spectral-topology concepts documented
in docs/CODEBASE_MAPPING.md.
Source snapshot: 465AF893F78BCFBFF0374A79F53D09DD2EF58612BF666AA9E40A2D60763DFB58.
Reuse status: reimplemented.
Modifications: unified normalized/log degree and clustering features,
deterministic normalized-Laplacian eigenvector signs, optional random-walk
return probabilities, and strict unpadded adjacency validation.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor


def _validate_adjacency(adjacency: Tensor) -> Tensor:
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be a square rank-2 tensor")
    if adjacency.shape[0] < 2:
        raise ValueError("structural features require at least two nodes")
    if not torch.isfinite(adjacency).all():
        raise ValueError("adjacency must be finite")
    if torch.any(adjacency < 0):
        raise ValueError("adjacency must be nonnegative")
    if not torch.allclose(adjacency, adjacency.transpose(0, 1)):
        raise ValueError("adjacency must be symmetric")
    if torch.count_nonzero(torch.diagonal(adjacency)):
        raise ValueError("adjacency must not contain self-loops")
    if adjacency.is_floating_point():
        return adjacency
    return adjacency.to(torch.float32)


def _laplacian_pe(adjacency: Tensor, degree: Tensor, dimension: int) -> Tensor:
    num_nodes = adjacency.shape[0]
    if dimension == 0:
        return adjacency.new_zeros((num_nodes, 0))
    inverse_sqrt_degree = torch.zeros_like(degree)
    nonisolated = degree > 0
    inverse_sqrt_degree[nonisolated] = degree[nonisolated].rsqrt()
    normalized_adjacency = (
        inverse_sqrt_degree.unsqueeze(1)
        * adjacency
        * inverse_sqrt_degree.unsqueeze(0)
    )
    laplacian = torch.eye(
        num_nodes, dtype=adjacency.dtype, device=adjacency.device
    ) - normalized_adjacency
    isolate_indices = torch.nonzero(~nonisolated, as_tuple=False).flatten()
    if isolate_indices.numel():
        laplacian[isolate_indices, isolate_indices] = 0.0
    _, eigenvectors = torch.linalg.eigh(laplacian)
    available = min(dimension, max(0, num_nodes - 1))
    selected = eigenvectors[:, 1 : 1 + available].clone()
    if available:
        pivot_rows = selected.abs().argmax(dim=0)
        columns = torch.arange(available, device=adjacency.device)
        pivot_values = selected[pivot_rows, columns]
        signs = torch.where(
            pivot_values < 0,
            -torch.ones_like(pivot_values),
            torch.ones_like(pivot_values),
        )
        selected *= signs.unsqueeze(0)
    if available < dimension:
        selected = torch.cat(
            [selected, adjacency.new_zeros((num_nodes, dimension - available))], dim=1
        )
    return selected


def _random_walk_returns(
    adjacency: Tensor, degree: Tensor, steps: Sequence[int]
) -> Tensor:
    if not steps:
        return adjacency.new_zeros((adjacency.shape[0], 0))
    transition = torch.zeros_like(adjacency)
    nonisolated = degree > 0
    transition[nonisolated] = adjacency[nonisolated] / degree[nonisolated].unsqueeze(1)
    returns = [torch.diagonal(torch.matrix_power(transition, step)) for step in steps]
    return torch.stack(returns, dim=1)


def build_structural_node_features(
    adjacency: Tensor,
    laplacian_pe_dim: int,
    rw_steps: Sequence[int] = (),
) -> Tensor:
    """Build topology-only features for one exact, unpadded adjacency matrix.

    Columns are normalized degree, ``log1p`` degree, local clustering,
    normalized-Laplacian eigenvectors, then requested random-walk returns.
    """

    graph = _validate_adjacency(adjacency)
    if (
        not isinstance(laplacian_pe_dim, int)
        or isinstance(laplacian_pe_dim, bool)
        or laplacian_pe_dim < 0
    ):
        raise ValueError("laplacian_pe_dim must be a nonnegative integer")
    if any(
        not isinstance(step, int) or isinstance(step, bool) or step < 1
        for step in rw_steps
    ):
        raise ValueError("random-walk steps must be positive integers")

    degree = graph.sum(dim=1)
    normalized_degree = degree / max(1, graph.shape[0] - 1)
    denominator = degree * (degree - 1)
    closed_walks = torch.diagonal(graph @ graph @ graph)
    clustering = torch.zeros_like(degree)
    valid_clustering = denominator > 0
    clustering[valid_clustering] = (
        closed_walks[valid_clustering] / denominator[valid_clustering]
    )
    base = torch.stack((normalized_degree, torch.log1p(degree), clustering), dim=1)
    positional = _laplacian_pe(graph, degree, laplacian_pe_dim)
    random_walk = _random_walk_returns(graph, degree, tuple(rw_steps))
    features = torch.cat((base, positional, random_walk), dim=1)
    if not torch.isfinite(features).all():
        raise ValueError("structural feature construction produced nonfinite values")
    return features

