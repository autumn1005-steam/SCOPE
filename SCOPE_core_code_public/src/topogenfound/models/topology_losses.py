"""Fully masked differentiable topology losses.

Source project: TopSHD.
Source path: audited topology regularizers documented in
docs/CODEBASE_MAPPING.md.
Source snapshot: 465AF893F78BCFBFF0374A79F53D09DD2EF58612BF666AA9E40A2D60763DFB58.
Reuse status: reimplemented.
Modifications: canonical GraphBatch edge masking before every operation,
per-graph exact-size slicing, six explicit statistics, and identity-rich
nonfinite diagnostics.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from topogenfound.data.graph_batch import GraphBatch


class TopologyLossError(ValueError):
    """Raised when effective graph values cannot define a topology loss."""


def _affected_identities(mask: Tensor, batch: GraphBatch) -> str:
    indices = torch.nonzero(mask.flatten(start_dim=1).any(dim=1), as_tuple=False).flatten()
    return ", ".join(
        f"{batch.dataset_id[index]}/{batch.graph_id[index]}"
        for index in indices.tolist()
    )


def _prepare(probabilities: Tensor, target: Tensor, batch: GraphBatch) -> tuple[Tensor, Tensor]:
    if probabilities.shape != batch.adjacency.shape or target.shape != batch.adjacency.shape:
        raise TopologyLossError("probabilities and target must match batch adjacency shape")
    mask = batch.edge_mask
    nonfinite = (~torch.isfinite(probabilities) | ~torch.isfinite(target)) & mask
    if nonfinite.any():
        identities = _affected_identities(nonfinite, batch)
        raise TopologyLossError(f"nonfinite effective edge in {identities}")
    out_of_range = ((probabilities < 0) | (probabilities > 1)) & mask
    if out_of_range.any():
        identities = _affected_identities(out_of_range, batch)
        raise TopologyLossError(f"effective probability outside [0,1] in {identities}")
    masked_probabilities = probabilities.masked_fill(~mask, 0.0)
    masked_target = target.masked_fill(~mask, 0.0)
    return masked_probabilities, masked_target


def _degree(adjacency: Tensor) -> Tensor:
    normalizer = max(1, adjacency.shape[0] - 1)
    return adjacency.sum(dim=-1) / normalizer


def _spectrum(adjacency: Tensor) -> Tensor:
    degree = adjacency.sum(dim=-1)
    inverse_sqrt = degree.clamp_min(1e-8).rsqrt()
    normalized = inverse_sqrt.unsqueeze(1) * adjacency * inverse_sqrt.unsqueeze(0)
    laplacian = torch.eye(
        adjacency.shape[0], dtype=adjacency.dtype, device=adjacency.device
    ) - normalized
    return torch.linalg.eigvalsh(laplacian)


def _triangles(adjacency: Tensor) -> Tensor:
    return torch.trace(adjacency @ adjacency @ adjacency) / 6.0


def _triangle_density(adjacency: Tensor) -> Tensor:
    denominator = math.comb(adjacency.shape[0], 3) if adjacency.shape[0] >= 3 else 0
    if denominator == 0:
        return adjacency.new_zeros(())
    return _triangles(adjacency) / denominator


def _triples(adjacency: Tensor) -> Tensor:
    degree = adjacency.sum(dim=-1)
    return (degree * (degree - 1.0) / 2.0).sum()


def _transitivity(adjacency: Tensor) -> Tensor:
    triples = _triples(adjacency)
    value = 3.0 * _triangles(adjacency) / triples.abs().clamp_min(1e-8)
    return torch.where(triples.abs() > 1e-8, value, torch.zeros_like(value))


def _wedge_density(adjacency: Tensor) -> Tensor:
    denominator = 3 * math.comb(adjacency.shape[0], 3) if adjacency.shape[0] >= 3 else 0
    if denominator == 0:
        return adjacency.new_zeros(())
    return _triples(adjacency) / denominator


def _assortativity(adjacency: Tensor) -> Tensor:
    degree = adjacency.sum(dim=-1)
    total_weight = adjacency.sum()
    safe_total = total_weight.clamp_min(1e-8)
    source_degree = degree.unsqueeze(1)
    target_degree = degree.unsqueeze(0)
    endpoint_mean = (adjacency * source_degree).sum() / safe_total
    product_mean = (adjacency * source_degree * target_degree).sum() / safe_total
    square_mean = (
        adjacency * 0.5 * (source_degree.square() + target_degree.square())
    ).sum() / safe_total
    numerator = product_mean - endpoint_mean.square()
    denominator = square_mean - endpoint_mean.square()
    safe_denominator = denominator.sign() * denominator.abs().clamp_min(1e-8)
    safe_denominator = torch.where(
        safe_denominator == 0, torch.full_like(safe_denominator, 1e-8), safe_denominator
    )
    correlation = numerator / safe_denominator
    defined = (total_weight > 1e-8) & (denominator.abs() > 1e-8)
    return torch.where(defined, correlation, torch.zeros_like(correlation))


Statistic = Callable[[Tensor], Tensor]


def _statistic_loss(
    probabilities: Tensor,
    target: Tensor,
    batch: GraphBatch,
    statistic: Statistic,
    name: str,
) -> Tensor:
    predicted, expected = _prepare(probabilities, target, batch)
    graph_losses: list[Tensor] = []
    for index, count_tensor in enumerate(batch.num_nodes):
        count = int(count_tensor.item())
        predicted_statistic = statistic(predicted[index, :count, :count])
        expected_statistic = statistic(expected[index, :count, :count])
        graph_losses.append(F.mse_loss(predicted_statistic, expected_statistic))
    loss = torch.stack(graph_losses).mean()
    if not torch.isfinite(loss):
        identities = ", ".join(
            f"{dataset}/{graph}"
            for dataset, graph in zip(batch.dataset_id, batch.graph_id)
        )
        raise TopologyLossError(f"{name} produced a nonfinite loss for {identities}")
    return loss


def degree_loss(probabilities: Tensor, target: Tensor, batch: GraphBatch) -> Tensor:
    """Match normalized per-node degree vectors."""

    return _statistic_loss(probabilities, target, batch, _degree, "degree")


def spectral_loss(probabilities: Tensor, target: Tensor, batch: GraphBatch) -> Tensor:
    """Match normalized-Laplacian eigenvalues."""

    return _statistic_loss(probabilities, target, batch, _spectrum, "spectral")


def triangle_loss(probabilities: Tensor, target: Tensor, batch: GraphBatch) -> Tensor:
    """Match differentiable triangle densities."""

    return _statistic_loss(probabilities, target, batch, _triangle_density, "triangle")


def transitivity_loss(probabilities: Tensor, target: Tensor, batch: GraphBatch) -> Tensor:
    """Match differentiable global transitivity."""

    return _statistic_loss(probabilities, target, batch, _transitivity, "transitivity")


def assortativity_loss(probabilities: Tensor, target: Tensor, batch: GraphBatch) -> Tensor:
    """Match soft degree assortativity, mapping undefined constants to zero."""

    return _statistic_loss(probabilities, target, batch, _assortativity, "assortativity")


def wedge_loss(probabilities: Tensor, target: Tensor, batch: GraphBatch) -> Tensor:
    """Match connected-triple (wedge) density."""

    return _statistic_loss(probabilities, target, batch, _wedge_density, "wedge")

