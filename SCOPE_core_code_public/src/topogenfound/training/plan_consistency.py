"""Differentiable, permutation-invariant V4 topology-plan objectives."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import torch
from torch import Tensor


PLAN_LOSS_KEYS = (
    "density",
    "degree_shape",
    "clustering_shape",
    "spectrum",
)
_HEAT_TIMES = (0.1, 0.5, 1.0, 2.0, 5.0)


@dataclass(frozen=True)
class PlanConsistencyLoss:
    total: Tensor
    components: dict[str, Tensor]
    statistics: dict[str, Tensor]


def _validate_inputs(probabilities: Tensor, node_mask: Tensor) -> None:
    if (
        probabilities.ndim != 3
        or probabilities.shape[1] != probabilities.shape[2]
        or probabilities.shape[1] < 2
    ):
        raise ValueError("probabilities must have shape [B,N,N] with N >= 2")
    if node_mask.shape != probabilities.shape[:2] or node_mask.dtype != torch.bool:
        raise ValueError("node_mask must be boolean with shape [B,N]")
    if not probabilities.is_floating_point() or not torch.isfinite(probabilities).all():
        raise ValueError("probabilities must be finite floating tensors")
    if torch.any(probabilities < 0) or torch.any(probabilities > 1):
        raise ValueError("probabilities must lie in [0,1]")
    if not torch.allclose(probabilities, probabilities.transpose(1, 2)):
        raise ValueError("probabilities must be symmetric")
    counts = node_mask.sum(dim=1)
    if torch.any(counts < 2):
        raise ValueError("each graph must contain at least two nodes")
    positions = torch.arange(node_mask.shape[1], device=node_mask.device).unsqueeze(0)
    if not torch.equal(node_mask, positions < counts.unsqueeze(1)):
        raise ValueError("node_mask must be left-aligned and contiguous")


def _soft_statistics_one(probabilities: Tensor) -> dict[str, Tensor]:
    count = probabilities.shape[0]
    dtype = probabilities.dtype
    device = probabilities.device
    degree = probabilities.sum(dim=-1)
    density = probabilities.sum() / float(count * (count - 1))
    normalized_degree = degree / float(count - 1)
    degree_residual = normalized_degree - density
    degree_shape = torch.quantile(
        degree_residual,
        torch.tensor((0.10, 0.25, 0.50, 0.75, 0.90), dtype=dtype, device=device),
    )

    triangles_twice = torch.diagonal(
        probabilities @ probabilities @ probabilities
    )
    clustering_denominator = (degree * (degree - 1.0)).clamp_min(1e-6)
    clustering = (triangles_twice / clustering_denominator).clamp(0.0, 1.0)
    clustering_shape = torch.quantile(
        clustering - density,
        torch.tensor((0.25, 0.50, 0.75), dtype=dtype, device=device),
    )

    positive = degree > 1e-8
    inverse_sqrt = torch.where(
        positive,
        torch.rsqrt(degree.clamp_min(1e-8)),
        torch.zeros_like(degree),
    )
    normalized_adjacency = (
        inverse_sqrt.unsqueeze(1)
        * probabilities
        * inverse_sqrt.unsqueeze(0)
    )
    laplacian = torch.eye(count, dtype=dtype, device=device) - normalized_adjacency
    laplacian = laplacian * positive.to(dtype).unsqueeze(1)
    laplacian = 0.5 * (laplacian + laplacian.transpose(0, 1))
    eigenvalues = torch.linalg.eigvalsh(laplacian).clamp(0.0, 2.0)
    heat_values = []
    for time in _HEAT_TIMES:
        raw = torch.exp(-time * eigenvalues).mean()
        lower = math.exp(-2.0 * time)
        heat_values.append(((raw - lower) / (1.0 - lower)).clamp(0.0, 1.0))

    return {
        "density": density.reshape(1),
        "degree_shape": degree_shape,
        "clustering_shape": clustering_shape,
        "spectrum": torch.stack(heat_values),
    }


def soft_plan_statistics(
    probabilities: Tensor,
    node_mask: Tensor,
) -> dict[str, Tensor]:
    """Return differentiable V4 plan proxies while making padding unobservable."""

    _validate_inputs(probabilities, node_mask)
    rows: dict[str, list[Tensor]] = {key: [] for key in PLAN_LOSS_KEYS}
    for index in range(probabilities.shape[0]):
        count = int(node_mask[index].sum().item())
        active = probabilities[index, :count, :count]
        diagonal = torch.eye(count, dtype=torch.bool, device=active.device)
        active = (0.5 * (active + active.transpose(0, 1))).masked_fill(diagonal, 0.0)
        row = _soft_statistics_one(active)
        for key in PLAN_LOSS_KEYS:
            rows[key].append(row[key])
    return {key: torch.stack(rows[key], dim=0) for key in PLAN_LOSS_KEYS}


def plan_consistency_loss(
    probabilities: Tensor,
    node_mask: Tensor,
    target_plan: Tensor,
    weights: Mapping[str, float],
) -> PlanConsistencyLoss:
    """Match differentiable graph statistics to frozen V4 plan coordinates."""

    if target_plan.shape != (probabilities.shape[0], 21):
        raise ValueError("target_plan must have shape [B,21]")
    if not torch.isfinite(target_plan).all():
        raise ValueError("target_plan must be finite")
    if tuple(weights) != PLAN_LOSS_KEYS:
        raise ValueError(f"weights must use the ordered keys {PLAN_LOSS_KEYS}")
    numeric_weights: dict[str, float] = {}
    for key in PLAN_LOSS_KEYS:
        value = weights[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("plan loss weights must be numeric")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric < 0:
            raise ValueError("plan loss weights must be finite and nonnegative")
        numeric_weights[key] = numeric

    statistics = soft_plan_statistics(probabilities, node_mask)
    targets = {
        "density": target_plan[:, 1:2],
        "degree_shape": target_plan[:, 2:7],
        "clustering_shape": target_plan[:, 7:10],
        "spectrum": target_plan[:, 16:21],
    }
    components = {
        key: torch.mean((statistics[key] - targets[key]) ** 2)
        for key in PLAN_LOSS_KEYS
    }
    total = sum(
        components[key] * numeric_weights[key]
        for key in PLAN_LOSS_KEYS
    )
    if not torch.isfinite(total):
        raise FloatingPointError("plan consistency loss is nonfinite")
    return PlanConsistencyLoss(
        total=total,
        components=components,
        statistics=statistics,
    )


__all__ = [
    "PLAN_LOSS_KEYS",
    "PlanConsistencyLoss",
    "plan_consistency_loss",
    "soft_plan_statistics",
]
