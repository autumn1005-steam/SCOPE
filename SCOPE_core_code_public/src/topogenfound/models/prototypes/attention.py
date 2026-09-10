"""Stable ordered distance and attention primitives for prototype anchors."""

from __future__ import annotations

from collections.abc import Sequence
import math

import torch
from torch import Tensor

from topogenfound.geometry.poincare import PoincareBall
from topogenfound.models.prototypes.records import PrototypeRecord


def ordered_distances(
    query: Tensor,
    records: Sequence[PrototypeRecord],
    manifold: PoincareBall,
    distance: str,
) -> tuple[tuple[PrototypeRecord, ...], Tensor, dict[str, float]]:
    """Return prototype-ID-sorted finite distances."""

    ordered = tuple(sorted(records, key=lambda record: record.prototype_id))
    if not ordered:
        raise ValueError("attention requires at least one prototype")
    values: list[Tensor] = []
    for record in ordered:
        center = record.center
        if center.shape != query.shape or center.dtype != query.dtype or center.device != query.device:
            raise ValueError("query and prototype centers must share shape, dtype, and device")
        if distance == "poincare":
            value = manifold.distance(query, center)
        elif distance == "tangent_euclidean":
            value = torch.linalg.vector_norm(
                manifold.logmap0(query) - manifold.logmap0(center)
            )
        else:
            raise ValueError("unsupported prototype distance")
        if value.ndim != 0 or not torch.isfinite(value) or value < 0:
            raise ValueError("prototype distance must be finite and nonnegative")
        values.append(value)
    tensor = torch.stack(values)
    mapping = {
        record.prototype_id: float(value.detach().cpu().item())
        for record, value in zip(ordered, tensor)
    }
    return ordered, tensor, mapping


def stable_attention_weights(
    distances: Tensor, *, weighting: str, temperature: float
) -> Tensor:
    """Normalize distances without overflow at tiny positive temperatures."""

    if distances.ndim != 1 or len(distances) == 0 or not torch.isfinite(distances).all():
        raise ValueError("distances must be a finite nonempty vector")
    if weighting == "uniform":
        return torch.full(
            distances.shape,
            1.0 / len(distances),
            dtype=torch.float64,
            device=distances.device,
        )
    if weighting != "target_conditioned":
        raise ValueError("unsupported prototype weighting")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("attention temperature must be finite and positive")
    work = distances.to(torch.float64)
    shifted = (work - work.min()).clamp_min(0.0)
    maximum = torch.finfo(work.dtype).max
    scaled = (shifted / temperature).clamp(max=maximum)
    weights = torch.log_softmax(-scaled, dim=0).exp()
    weights = weights / weights.sum()
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("attention normalization produced invalid weights")
    return weights


__all__ = ["ordered_distances", "stable_attention_weights"]
