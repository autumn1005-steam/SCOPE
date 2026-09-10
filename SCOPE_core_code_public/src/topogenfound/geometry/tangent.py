"""Barycenters computed in the Poincare origin tangent space."""

from __future__ import annotations

import torch
from torch import Tensor

from topogenfound.geometry.poincare import GeometryError, PoincareBall


def tangent_weighted_mean(
    points: Tensor, weights: Tensor, manifold: PoincareBall
) -> Tensor:
    """Average ball points after mapping them to the origin tangent space."""

    if not isinstance(manifold, PoincareBall):
        raise GeometryError("manifold must be a PoincareBall")
    manifold._validate_tensor(points, "points")
    if points.ndim < 2:
        raise GeometryError("points must include point and coordinate dimensions")
    if points.shape[-2] == 0:
        raise GeometryError("points must contain at least one point")
    if not isinstance(weights, Tensor):
        raise GeometryError("weights must be a tensor")
    if not torch.is_floating_point(weights):
        raise GeometryError("weights must have a floating-point dtype")
    if weights.ndim != 1 or weights.shape[0] != points.shape[-2]:
        raise GeometryError("weights must be one-dimensional and match the point count")
    if weights.device != points.device:
        raise GeometryError("weights and points must be on the same device")
    if not torch.isfinite(weights).all():
        raise GeometryError("weights must contain only finite values")
    if (weights < 0).any():
        raise GeometryError("weights must be nonnegative")
    weight_scale = weights.max()
    if weight_scale <= 0:
        raise GeometryError("weights must have a positive sum")

    scaled_weights = weights / weight_scale
    total = scaled_weights.sum()
    if not torch.isfinite(total):
        raise GeometryError("weight normalization produced a nonfinite sum")
    normalized = (scaled_weights / total).to(dtype=points.dtype)
    tangent_points = manifold.logmap0(points)
    weight_shape = (1,) * (points.ndim - 2) + (normalized.shape[0], 1)
    tangent_mean = (tangent_points * normalized.reshape(weight_shape)).sum(dim=-2)
    return manifold.expmap0(tangent_mean)
