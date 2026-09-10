"""Numerically checked operations on a Poincare ball."""

from __future__ import annotations

import math

import torch
from torch import Tensor


class GeometryError(ValueError):
    """Raised when a geometry operation receives or produces invalid values."""


class PoincareBall:
    """Poincare ball with sectional curvature ``-curvature_magnitude``."""

    def __init__(self, curvature_magnitude: float, eps: float = 1e-5) -> None:
        try:
            curvature = float(curvature_magnitude)
            tolerance = float(eps)
        except (TypeError, ValueError, OverflowError) as error:
            raise GeometryError("curvature magnitude and eps must be real numbers") from error
        if not math.isfinite(curvature) or curvature <= 0:
            raise GeometryError("curvature magnitude must be finite and positive")
        if not math.isfinite(tolerance) or not 0 < tolerance < 1:
            raise GeometryError("eps must be finite and between zero and one")
        self.curvature_magnitude = curvature
        self.eps = tolerance

    @property
    def radius(self) -> float:
        return 1.0 / math.sqrt(self.curvature_magnitude)

    @property
    def sectional_curvature(self) -> float:
        return -self.curvature_magnitude

    def project(self, x: Tensor) -> Tensor:
        """Project finite points into the open ball while preserving dtype/device."""

        self._validate_tensor(x, "x")
        radius = x.new_tensor(self.radius)
        interior_radius = torch.nextafter(radius, torch.zeros_like(radius))
        rounding_margin = min(
            0.5, torch.finfo(x.dtype).eps * (4 * x.shape[-1] + 4)
        )
        margin = max(self.eps, rounding_margin)
        max_norm = torch.minimum(radius * (1.0 - margin), interior_radius)
        direction, norm, _ = self._direction_norm_and_normalizable(x)
        projected = torch.where(norm <= max_norm, x, direction * max_norm)
        return self._checked(projected, "projection")

    def expmap0(self, v: Tensor) -> Tensor:
        """Map an origin-tangent vector into the ball."""

        self._validate_tensor(v, "v")
        direction, norm, normalizable = self._direction_norm_and_normalizable(v)
        root = math.sqrt(self.curvature_magnitude)
        scaled_norm = root * norm
        radial_distance = torch.tanh(scaled_norm) / root
        mapped = torch.where(normalizable, direction * radial_distance, v)
        return self.project(mapped)

    def logmap0(self, y: Tensor) -> Tensor:
        """Map a ball point to the tangent space at the origin."""

        self._validate_tensor(y, "y")
        y = self.project(y)
        norm = torch.linalg.vector_norm(y, dim=-1, keepdim=True)
        root = math.sqrt(self.curvature_magnitude)
        argument = (root * norm).clamp(max=1.0 - self.eps)
        scaled_norm = root * norm
        safe_norm = torch.where(
            scaled_norm == 0, torch.ones_like(scaled_norm), scaled_norm
        )
        scale = torch.atanh(argument) / safe_norm
        scale = torch.where(scaled_norm == 0, torch.ones_like(scale), scale)
        tangent = scale * y
        return self._checked(tangent, "logarithmic map")

    def distance(self, x: Tensor, y: Tensor) -> Tensor:
        """Return the Poincare distance between corresponding points."""

        self._validate_tensor(x, "x")
        self._validate_tensor(y, "y")
        if x.shape != y.shape:
            raise GeometryError("distance inputs must have identical shapes")
        if x.dtype != y.dtype or x.device != y.device:
            raise GeometryError("distance inputs must share dtype and device")
        x = self.project(x)
        y = self.project(y)
        x2 = x.square().sum(dim=-1)
        y2 = y.square().sum(dim=-1)
        diff2 = (x - y).square().sum(dim=-1)
        curvature = self.curvature_magnitude
        denominator = (1.0 - curvature * x2).clamp_min(self.eps) * (
            1.0 - curvature * y2
        ).clamp_min(self.eps)
        argument = 1.0 + 2.0 * curvature * diff2 / denominator
        distance = torch.acosh(argument.clamp_min(1.0)) / math.sqrt(curvature)
        return self._checked(distance, "distance")

    @staticmethod
    def _validate_tensor(value: Tensor, name: str) -> None:
        if not isinstance(value, Tensor):
            raise GeometryError(f"{name} must be a tensor")
        if not torch.is_floating_point(value):
            raise GeometryError(f"{name} must have a floating-point dtype")
        if value.ndim == 0 or value.shape[-1] == 0:
            raise GeometryError(f"{name} must have a nonempty coordinate dimension")
        if not torch.isfinite(value).all():
            raise GeometryError(f"{name} must contain only finite values")

    @staticmethod
    def _direction_norm_and_normalizable(
        value: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        max_abs = value.abs().amax(dim=-1, keepdim=True)
        normalizable = max_abs >= torch.finfo(value.dtype).tiny
        safe_max = torch.where(normalizable, max_abs, torch.ones_like(max_abs))
        scaled = torch.where(
            normalizable, value / safe_max, torch.zeros_like(value)
        )
        scaled_norm = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
        safe_scaled_norm = torch.where(
            scaled_norm == 0, torch.ones_like(scaled_norm), scaled_norm
        )
        direction = scaled / safe_scaled_norm
        norm = max_abs * scaled_norm
        return direction, norm, normalizable

    @staticmethod
    def _checked(value: Tensor, operation: str) -> Tensor:
        if not torch.isfinite(value).all():
            raise GeometryError(f"{operation} produced nonfinite values")
        return value
