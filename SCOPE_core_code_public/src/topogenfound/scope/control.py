"""Validated structural controls and exchangeable feasible degree budgets."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from topogenfound.models.prototypes.records import canonical_json_sha256
from topogenfound.structural.topology_plan_v4 import PLAN_DIM


_MAX_NODES = 186
_QUANTILE_LOCATIONS = (0.10, 0.25, 0.50, 0.75, 0.90)
_SOFT_RANK_TEMPERATURE = 0.10
_SUM_TOLERANCE = 1e-5
_PROPENSITY_LIMIT = 2.0
_INTERCEPT_BOUND = 16.0
_INTERCEPT_BISECTION_STEPS = 64
_MARGINAL_FLOOR = 1e-4
_REFERENCE_EDGE_MARGIN = 1e-5


def _stable_accumulation_dtype(tensor: Tensor) -> torch.dtype:
    """Use float64 only for reductions that must ignore node ordering.

    CUDA/CPU reduction trees may add float32 values in different orders after a
    node permutation.  Accumulating the same float32 operands in float64 makes
    the reduction effectively order-independent at SCOPE graph sizes without
    moving the expensive elementwise budget construction to float64.
    """

    return torch.float64 if tensor.dtype in (torch.float16, torch.bfloat16, torch.float32) else tensor.dtype


def _stable_sum(tensor: Tensor, dim: int | tuple[int, ...] | None = None) -> Tensor:
    return tensor.sum(dim=dim, dtype=_stable_accumulation_dtype(tensor)).to(tensor.dtype)


def _stable_mean(tensor: Tensor, dim: int | tuple[int, ...] | None = None) -> Tensor:
    return tensor.mean(dim=dim, dtype=_stable_accumulation_dtype(tensor)).to(tensor.dtype)


def _stable_dot(left: Tensor, right: Tensor) -> Tensor:
    return _stable_sum(left * right)


@dataclass(frozen=True)
class StructuralControl:
    """Named, immutable subset of one V4 topology plan."""

    node_count: int
    density: Tensor
    degree_quantiles: Tensor
    clustering_shape: Tensor
    heat_trace: Tensor
    control_hash: str

    @classmethod
    def from_plan(cls, plan: Tensor, node_count: int) -> "StructuralControl":
        if not isinstance(plan, Tensor) or plan.shape != (PLAN_DIM,):
            raise ValueError(f"plan must have shape [{PLAN_DIM}]")
        if not plan.is_floating_point() or not torch.isfinite(plan).all():
            raise ValueError("plan must be a finite floating tensor")
        if (
            isinstance(node_count, bool)
            or not isinstance(node_count, int)
            or not 2 <= node_count <= _MAX_NODES
        ):
            raise ValueError(f"node_count must be an integer in [2,{_MAX_NODES}]")

        density_value = float(plan[1].detach().cpu().item())
        if not math.isfinite(density_value) or not 0.0 <= density_value <= 1.0:
            raise ValueError("density must be finite and lie in [0,1]")
        degree_quantiles = plan[2:7]
        if torch.any(degree_quantiles[1:] < degree_quantiles[:-1]):
            raise ValueError("degree quantiles must be monotone nondecreasing")

        control_hash = canonical_json_sha256(
            {
                "node_count": node_count,
                "plan": [float(value) for value in plan.detach().cpu().to(torch.float64).tolist()],
                "schema": "scope-structural-control-v1",
            }
        )
        return cls(
            node_count=node_count,
            density=plan[1].clone(),
            degree_quantiles=degree_quantiles.clone(),
            clustering_shape=plan[7:10].clone(),
            heat_trace=plan[16:21].clone(),
            control_hash=control_hash,
        )


@dataclass(frozen=True)
class FeasibleDegreeBudget:
    """Feasible expected degrees matching the structural edge budget.\n\n    Non-saturated controls use a strict-interior reference model; exact density\n    endpoints use their mathematically unique deterministic boundary graph.\n    """

    target_degrees: Tensor
    target_edge_count: Tensor
    soft_ranks: Tensor
    control_hash: str
    max_sum_error: Tensor
    shape_retention: Tensor
    min_fractional_graphical_slack: Tensor
    min_reference_edge_margin: Tensor


def _soft_ranks(role_scores: Tensor) -> Tensor:
    pairwise = (
        role_scores.unsqueeze(1) - role_scores.unsqueeze(0)
    ) / _SOFT_RANK_TEMPERATURE
    return _stable_mean(torch.sigmoid(pairwise), dim=1)


def _interpolate_degree_quantiles(quantiles: Tensor, positions: Tensor) -> Tensor:
    locations = quantiles.new_tensor(_QUANTILE_LOCATIONS)
    clipped = positions.clamp(float(locations[0]), float(locations[-1]))
    left = torch.bucketize(clipped, locations).sub(1).clamp(0, len(_QUANTILE_LOCATIONS) - 2)
    right = left + 1
    x0 = locations[left]
    x1 = locations[right]
    weight = (clipped - x0) / (x1 - x0)
    return quantiles[left] + weight * (quantiles[right] - quantiles[left])


def _sum_preserving_box_projection(
    raw: Tensor,
    target_sum: Tensor,
    *,
    lower: float,
    upper: float,
) -> Tensor:
    low_shift = raw.new_tensor(lower) - raw.max()
    high_shift = raw.new_tensor(upper) - raw.min()
    for _ in range(64):
        midpoint = 0.5 * (low_shift + high_shift)
        candidate_sum = _stable_sum((raw + midpoint).clamp(lower, upper))
        increase = candidate_sum < target_sum
        low_shift = torch.where(increase, midpoint, low_shift)
        high_shift = torch.where(increase, high_shift, midpoint)
    projected = (raw + 0.5 * (low_shift + high_shift)).clamp(lower, upper)
    # Float32 bisection can leave an O(N * eps) aggregate error even when the
    # mathematical projection is feasible.  Close that residual using only
    # permutation-equivariant capacity weights; never privilege a node index.
    for _ in range(4):
        correction = target_sum - _stable_sum(projected)
        upper_capacity = (upper - projected).clamp_min(0.0)
        lower_capacity = (projected - lower).clamp_min(0.0)
        increase = projected + correction.clamp_min(0.0) * (
            upper_capacity / _stable_sum(upper_capacity).clamp_min(torch.finfo(raw.dtype).tiny)
        )
        decrease = projected + correction.clamp_max(0.0) * (
            lower_capacity / _stable_sum(lower_capacity).clamp_min(torch.finfo(raw.dtype).tiny)
        )
        projected = torch.where(correction >= 0.0, increase, decrease).clamp(
            lower, upper
        )
    return projected


def _fractional_graphical_min_slack(degrees: Tensor) -> Tensor:
    """Generalized Erdos--Gallai slack for real-valued expected degrees.

    A non-increasing real vector is fractionally graphical iff every returned
    slack is non-negative.  Strictly positive slack places the vector in the
    interior of the simple-graph expected-degree polytope, where the logistic
    degree exponential family has finite dual parameters.
    """

    ordered = torch.sort(degrees, descending=True).values
    n = ordered.numel()
    prefix = torch.cumsum(ordered, dim=0)
    slacks: list[Tensor] = []
    for k in range(1, n + 1):
        lhs = prefix[k - 1]
        tail = ordered[k:]
        rhs = ordered.new_tensor(float(k * (k - 1)))
        if tail.numel():
            rhs = rhs + torch.minimum(tail, ordered.new_tensor(float(k))).sum()
        slacks.append(rhs - lhs)
    return torch.stack(slacks).min()


def _interior_feasible_degrees(
    density: Tensor,
    normalized_shape: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Realize a degree-shape request through a calibrated interior edge model.

    The old implementation projected desired marginal degrees only into the
    coordinate box with the correct sum.  That set is larger than the
    expected-degree polytope of simple undirected graphs.  Here we instead
    construct a symmetric independent-edge reference model with bounded node
    propensities and calibrate a global intercept to the requested density.
    Its row sums are therefore fractionally graphical by construction and stay
    strictly inside the polytope rather than on a zero/one edge boundary.
    """

    n = normalized_shape.numel()
    desired_fraction = (density + normalized_shape).clamp(
        _MARGINAL_FLOOR, 1.0 - _MARGINAL_FLOOR
    )
    density_for_logit = density.clamp(_MARGINAL_FLOOR, 1.0 - _MARGINAL_FLOOR)
    baseline_logit = torch.logit(density_for_logit)

    propensities = torch.logit(desired_fraction) - baseline_logit
    propensities = _PROPENSITY_LIMIT * torch.tanh(
        propensities / _PROPENSITY_LIMIT
    )
    propensities = propensities - _stable_mean(propensities)

    target_sum = density * float(n * (n - 1))
    lower = baseline_logit.new_tensor(-_INTERCEPT_BOUND)
    upper = baseline_logit.new_tensor(_INTERCEPT_BOUND)
    off_diagonal = ~torch.eye(n, dtype=torch.bool, device=density.device)

    for _ in range(_INTERCEPT_BISECTION_STEPS):
        midpoint = 0.5 * (lower + upper)
        logits = midpoint + propensities[:, None] + propensities[None, :]
        probabilities = torch.sigmoid(logits) * off_diagonal.to(logits.dtype)
        increase = _stable_sum(probabilities) < target_sum
        lower = torch.where(increase, midpoint, lower)
        upper = torch.where(increase, upper, midpoint)

    intercept = 0.5 * (lower + upper)
    logits = intercept + propensities[:, None] + propensities[None, :]
    probabilities = torch.sigmoid(logits) * off_diagonal.to(logits.dtype)
    degrees = _stable_sum(probabilities, dim=-1)

    uniform = density * float(n - 1)
    candidate_shape = normalized_shape * float(n - 1)
    feasible_shape = degrees - uniform
    candidate_norm = torch.sqrt(_stable_sum(candidate_shape.square()))
    feasible_norm = torch.sqrt(_stable_sum(feasible_shape.square()))
    tiny = torch.finfo(degrees.dtype).tiny
    alignment = torch.where(
        candidate_norm > tiny,
        _stable_dot(candidate_shape, feasible_shape)
        / (candidate_norm * feasible_norm).clamp_min(tiny),
        degrees.new_tensor(1.0),
    ).clamp(0.0, 1.0)
    amplitude = torch.where(
        candidate_norm > tiny,
        feasible_norm / candidate_norm.clamp_min(tiny),
        degrees.new_tensor(1.0),
    ).clamp(0.0, 1.0)
    shape_retention = alignment * amplitude
    slack = _fractional_graphical_min_slack(degrees)
    active_probabilities = probabilities[off_diagonal]
    reference_edge_margin = torch.minimum(
        active_probabilities, 1.0 - active_probabilities
    ).min()
    return degrees, shape_retention, slack, reference_edge_margin


def build_feasible_degree_budget(
    control: StructuralControl,
    role_scores: Tensor,
) -> FeasibleDegreeBudget:
    """Map exchangeable role scores to a feasible expected-degree vector."""

    if not isinstance(control, StructuralControl):
        raise TypeError("control must be StructuralControl")
    if not isinstance(role_scores, Tensor) or role_scores.shape != (control.node_count,):
        raise ValueError(f"role_scores must have shape [{control.node_count}]")
    if not role_scores.is_floating_point() or not torch.isfinite(role_scores).all():
        raise ValueError("role_scores must be a finite floating tensor")

    density = control.density.to(device=role_scores.device, dtype=role_scores.dtype)
    quantiles = control.degree_quantiles.to(
        device=role_scores.device, dtype=role_scores.dtype
    )
    ranks = _soft_ranks(role_scores)
    normalized_shape = _interpolate_degree_quantiles(quantiles, ranks)
    normalized_shape = normalized_shape - _stable_mean(normalized_shape)
    target_sum = density * float(control.node_count * (control.node_count - 1))

    # v2.4.9 deterministic-boundary contract.
    #
    # Exact density endpoints are not strict-interior logistic models:
    #
    #   density == 0 -> the unique empty graph,
    #   density == 1 -> the unique complete graph.
    #
    # For these saturated controls the expected-degree vector is
    # mathematically determined and lies on the boundary of the
    # simple-graph degree polytope.  Do not perturb the requested
    # density and do not fabricate an interior reference margin.
    density_value = float(
        density.detach().cpu().item()
    )
    if density_value == 0.0 or density_value == 1.0:
        boundary_degree = (
            density
            * float(control.node_count - 1)
        )
        degrees = boundary_degree.expand(
            control.node_count
        ).clone()

        sum_error = (
            _stable_sum(degrees)
            - target_sum
        ).abs()

        return FeasibleDegreeBudget(
            target_degrees=degrees,
            target_edge_count=0.5 * target_sum,
            soft_ranks=ranks,
            control_hash=control.control_hash,
            max_sum_error=sum_error,
            shape_retention=degrees.new_zeros(()),
            min_fractional_graphical_slack=(
                _fractional_graphical_min_slack(
                    degrees
                )
            ),
            min_reference_edge_margin=(
                degrees.new_zeros(())
            ),
        )

    (
        degrees,
        shape_retention,
        min_fractional_slack,
        min_reference_edge_margin,
    ) = _interior_feasible_degrees(
        density, normalized_shape
    )
    sum_error = (_stable_sum(degrees) - target_sum).abs()
    precision_bound = (
        torch.finfo(degrees.dtype).eps * float(control.node_count) * 32.0
    )
    numerical_tolerance = max(_SUM_TOLERANCE, precision_bound)
    if not torch.isfinite(degrees).all() or float(sum_error.detach().cpu()) > numerical_tolerance:
        raise ValueError("degree budget failed to preserve the density-controlled sum")
    if float(min_fractional_slack.detach().cpu()) < -numerical_tolerance:
        raise ValueError("degree budget is not fractionally graphical")
    if float(min_reference_edge_margin.detach().cpu()) < _REFERENCE_EDGE_MARGIN:
        raise ValueError("degree budget reference model is too close to an edge boundary")

    return FeasibleDegreeBudget(
        target_degrees=degrees,
        target_edge_count=0.5 * target_sum,
        soft_ranks=ranks,
        control_hash=control.control_hash,
        max_sum_error=sum_error,
        shape_retention=shape_retention,
        min_fractional_graphical_slack=min_fractional_slack,
        min_reference_edge_margin=min_reference_edge_margin,
    )


__all__ = [
    "FeasibleDegreeBudget",
    "StructuralControl",
    "build_feasible_degree_budget",
]
