from __future__ import annotations

from dataclasses import dataclass, fields
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from topogenfound.training.plan_consistency import plan_consistency_loss, soft_plan_statistics

from .decoder import SCOPEOutput, active_pair_mask
from .local_closure import (
    cdf_distance,
    degree_conditioned_clustering,
    soft_degree_conditioned_clustering_histogram,
    soft_local_clustering,
)


@dataclass(frozen=True)
class SCOPELossWeights:
    density: float = 0.10
    degree: float = 0.10
    clustering: float = 0.10
    spectrum: float = 0.10
    projection: float = 1.00
    polarization: float = 0.00
    connectivity: float = 0.10
    intervention: float = 0.25
    residual_locality: float = 0.10
    residual_kl: float = 0.01
    local_closure: float = 0.10
    local_closure_intervention: float = 0.10

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("SCOPE loss weights must be numeric")
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError("SCOPE loss weights must be finite and nonnegative")


@dataclass(frozen=True)
class SCOPELoss:
    total: Tensor
    components: dict[str, Tensor]
    statistics: dict[str, Tensor]
    effective_gradients: dict[str, Tensor]


def _active_degrees(output: SCOPEOutput) -> list[Tensor]:
    rows: list[Tensor] = []
    for index in range(output.probabilities.shape[0]):
        count = int(output.node_mask[index].sum().item())
        rows.append(output.straight_through_adjacency[index, :count, :count].sum(dim=-1))
    return rows


def _edge_counts(output: SCOPEOutput) -> Tensor:
    mask = active_pair_mask(output.node_mask)
    return (output.straight_through_adjacency * mask.to(output.probabilities.dtype)).sum(dim=(1, 2)) / 2.0


def _densities(output: SCOPEOutput) -> Tensor:
    counts = output.node_mask.sum(dim=1).to(output.probabilities.dtype)
    return 2.0 * _edge_counts(output) / (counts * (counts - 1.0))



def local_closure_profile_loss(output: SCOPEOutput) -> Tensor:
    if output.local_closure_target is None or output.local_closure_active_mask is None:
        return output.probabilities.sum() * 0.0
    if output.local_closure_target.shape != (output.probabilities.shape[0], 4):
        raise ValueError("local-closure target must have shape [B,4]")
    if output.local_closure_active_mask.shape != output.local_closure_target.shape:
        raise ValueError("local-closure active mask must have shape [B,4]")
    clustering = soft_local_clustering(
        output.probabilities, output.node_mask, degrees=output.target_degrees
    )
    losses: list[Tensor] = []
    for row in range(output.probabilities.shape[0]):
        profile, degree_active = degree_conditioned_clustering(
            clustering[row], output.target_degrees[row], output.node_mask[row]
        )
        active = output.local_closure_active_mask[row] & degree_active
        if bool(active.any()):
            losses.append(
                F.smooth_l1_loss(
                    profile[active], output.local_closure_target[row, active], reduction="mean"
                )
            )
    if not losses:
        return output.probabilities.sum() * 0.0
    return torch.stack(losses).mean()


def distributional_local_closure_loss(output: SCOPEOutput) -> Tensor:
    if (
        output.distributional_closure_target is None
        or output.distributional_closure_active_mask is None
    ):
        return output.probabilities.sum() * 0.0
    target = output.distributional_closure_target
    active_target = output.distributional_closure_active_mask
    if target.shape != (output.probabilities.shape[0], 4, 8):
        raise ValueError("distributional local-closure target must have shape [B,4,8]")
    if active_target.shape != target.shape[:2]:
        raise ValueError("distributional local-closure active mask must have shape [B,4]")
    clustering = soft_local_clustering(
        output.probabilities, output.node_mask, degrees=output.target_degrees
    )
    losses: list[Tensor] = []
    for row in range(output.probabilities.shape[0]):
        histogram, degree_active = soft_degree_conditioned_clustering_histogram(
            clustering[row], output.target_degrees[row], output.node_mask[row]
        )
        active = active_target[row] & degree_active
        if bool(active.any()):
            losses.append(cdf_distance(histogram, target[row], active))
    if not losses:
        return output.probabilities.sum() * 0.0
    return torch.stack(losses).mean()

def strict_polarization_loss(output: SCOPEOutput) -> Tensor:
    active = active_pair_mask(output.node_mask)
    values = output.probabilities * (1.0 - output.probabilities)
    return values[active].mean()


def projection_residual_loss(output: SCOPEOutput) -> Tensor:
    weights = output.node_mask.to(output.probabilities.dtype)
    degrees = output.probabilities.sum(dim=-1)
    degree_error = ((degrees - output.target_degrees) ** 2 * weights).sum() / weights.sum()
    expected_edges = (degrees * weights).sum(dim=1) / 2.0
    target_edges = (output.target_degrees * weights).sum(dim=1) / 2.0
    edge_error = torch.mean((expected_edges - target_edges) ** 2)
    return degree_error + edge_error


def connectivity_barrier_loss(
    output: SCOPEOutput,
    *,
    minimum_algebraic_connectivity: float = 0.10,
    minimum_degree: float = 0.50,
) -> Tensor:
    losses: list[Tensor] = []
    for index, degrees in enumerate(_active_degrees(output)):
        count = degrees.shape[0]
        adjacency = output.straight_through_adjacency[index, :count, :count]
        isolated = torch.relu(minimum_degree - degrees).square().mean()
        laplacian = torch.diag(degrees) - adjacency
        eigenvalues = torch.linalg.eigvalsh(0.5 * (laplacian + laplacian.T))
        algebraic = eigenvalues[1]
        spectral = torch.relu(
            torch.as_tensor(minimum_algebraic_connectivity, dtype=algebraic.dtype, device=algebraic.device)
            - algebraic
        ).square()
        losses.append(isolated + spectral)
    return torch.stack(losses).mean()


def _smooth_lower_margin(
    response: Tensor,
    margin: Tensor | float,
    *,
    temperature: float,
) -> Tensor:
    margin_tensor = torch.as_tensor(
        margin, dtype=response.dtype, device=response.device
    )
    return temperature * F.softplus((margin_tensor - response) / temperature)


def _smooth_upper_margin(
    value: Tensor,
    maximum: float,
    *,
    temperature: float,
) -> Tensor:
    maximum_tensor = torch.as_tensor(
        maximum, dtype=value.dtype, device=value.device
    )
    return temperature * F.softplus((value - maximum_tensor) / temperature)


def density_intervention_loss(
    low_density: SCOPEOutput,
    high_density: SCOPEOutput,
    *,
    minimum_edge_increase: float = 1.0,
) -> Tensor:
    if low_density.node_mask.shape != high_density.node_mask.shape or not torch.equal(
        low_density.node_mask, high_density.node_mask
    ):
        raise ValueError("density intervention outputs must share node support")
    counts = low_density.node_mask.sum(dim=1).to(low_density.probabilities.dtype)
    possible_edges = (counts * (counts - 1.0) / 2.0).clamp_min(1.0)
    density_increase = (
        _edge_counts(high_density) - _edge_counts(low_density)
    ) / possible_edges
    density_margin = torch.as_tensor(
        minimum_edge_increase,
        dtype=density_increase.dtype,
        device=density_increase.device,
    ) / possible_edges
    return _smooth_lower_margin(
        density_increase, density_margin, temperature=0.05
    ).mean()


def _degree_intervention_identifiable_rows(
    baseline: SCOPEOutput,
    changed: SCOPEOutput,
) -> Tensor:
    """Rows with a nonzero density-preserving target-degree direction.

    Exact empty/complete-graph controls have no degree-shape
    freedom.  They are therefore outside the identifiable support
    of the degree intervention rather than failed model responses.
    """
    if not torch.equal(
        baseline.node_mask,
        changed.node_mask,
    ):
        raise ValueError(
            "degree intervention outputs must share node support"
        )

    identifiable: list[Tensor] = []

    for index in range(
        baseline.probabilities.shape[0]
    ):
        count = int(
            baseline.node_mask[index]
            .sum()
            .item()
        )

        target_delta = (
            changed.target_degrees[
                index, :count
            ]
            - baseline.target_degrees[
                index, :count
            ]
        ).detach()

        target_delta = (
            target_delta
            - target_delta.mean()
        )

        direction_energy = torch.mean(
            target_delta.square()
        )

        identifiable.append(
            direction_energy > 1e-12
        )

    return torch.stack(
        identifiable
    )


def degree_intervention_loss(
    baseline: SCOPEOutput,
    changed: SCOPEOutput,
    *,
    minimum_response: float = 0.05,
    maximum_density_drift: float = 0.20,
) -> Tensor:
    identifiable = (
        _degree_intervention_identifiable_rows(
            baseline,
            changed,
        )
    )

    responses: list[Tensor] = []

    baseline_degrees = _active_degrees(
        baseline
    )

    changed_degrees = _active_degrees(
        changed
    )

    for index, (left, right) in enumerate(
        zip(
            baseline_degrees,
            changed_degrees,
            strict=True,
        )
    ):
        if not bool(
            identifiable[index]
        ):
            continue

        count = left.shape[0]

        target_delta = (
            changed.target_degrees[
                index, :count
            ]
            - baseline.target_degrees[
                index, :count
            ]
        ).detach()

        # Degree-shape interventions preserve density, so only
        # the centered component is a valid direction.  This
        # also removes numerical sum drift from the feasible-
        # budget projection.
        target_delta = (
            target_delta
            - target_delta.mean()
        )

        direction_energy = torch.mean(
            target_delta.square()
        )

        hard_delta = right - left
        hard_delta = (
            hard_delta
            - hard_delta.mean()
        )

        directional_alignment = (
            torch.mean(
                hard_delta
                * target_delta
            )
            / (
                direction_energy
                + torch.finfo(
                    target_delta.dtype
                ).eps
            )
        )

        responses.append(
            directional_alignment
        )

    if not responses:
        # No row in this batch has a mathematically identifiable
        # degree-shape intervention.  Keep the contribution
        # differentiable, but do not fabricate a response or
        # effective-gradient certificate.
        return (
            baseline.probabilities.sum()
            + changed.probabilities.sum()
        ) * 0.0

    response = torch.stack(
        responses
    )

    drift = torch.abs(
        _densities(changed)
        - _densities(baseline)
    )[identifiable]

    return (
        _smooth_lower_margin(
            response,
            minimum_response,
            temperature=0.05,
        )
        + _smooth_upper_margin(
            drift,
            maximum_density_drift,
            temperature=0.05,
        )
    ).mean()

def residual_locality_loss(
    baseline: SCOPEOutput,
    changed: SCOPEOutput,
    *,
    minimum_nondensity_response: float = 0.05,
    maximum_density_drift: float = 0.20,
) -> Tensor:
    if not torch.equal(baseline.node_mask, changed.node_mask):
        raise ValueError("residual-pair outputs must share node support")
    left = soft_plan_statistics(
        baseline.straight_through_adjacency, baseline.node_mask
    )
    right = soft_plan_statistics(
        changed.straight_through_adjacency, changed.node_mask
    )
    hard_response = (
        torch.mean(torch.abs(left["degree_shape"] - right["degree_shape"]), dim=1)
        + torch.mean(
            torch.abs(left["clustering_shape"] - right["clustering_shape"]), dim=1
        )
        + torch.mean(torch.abs(left["spectrum"] - right["spectrum"]), dim=1)
    )

    # Hard thresholding can make the forward topology summaries identical even
    # when the residual already changes pair affinities.  Preserve a training
    # signal with a centered probability redistribution term.  Centering removes
    # the graph-wide bias direction, so this surrogate cannot satisfy locality
    # by merely changing density.
    pair_mask = active_pair_mask(baseline.node_mask)
    probability_delta = changed.probabilities - baseline.probabilities
    soft_responses: list[Tensor] = []
    for index in range(probability_delta.shape[0]):
        values = probability_delta[index][pair_mask[index]]
        centered = values - values.mean()
        soft_responses.append(torch.mean(torch.abs(centered)))
    soft_response = torch.stack(soft_responses)
    response = hard_response + soft_response

    density_drift = torch.abs(left["density"][:, 0] - right["density"][:, 0])
    return (
        _smooth_lower_margin(
            response, minimum_nondensity_response, temperature=0.05
        )
        + _smooth_upper_margin(
            density_drift, maximum_density_drift, temperature=0.05
        )
    ).mean()



def _soft_global_transitivity(output: SCOPEOutput) -> Tensor:
    values: list[Tensor] = []
    for row in range(output.probabilities.shape[0]):
        count = int(output.node_mask[row].sum().item())
        p = output.probabilities[row, :count, :count]
        triangles = torch.trace(p @ p @ p) / 6.0
        degrees = output.target_degrees[row, :count]
        wedges = 0.5 * torch.sum(degrees * (degrees - 1.0))
        values.append(torch.where(wedges > 0.0, 3.0 * triangles / wedges.clamp_min(1e-8), triangles * 0.0))
    return torch.stack(values)


def _local_closure_profiles(output: SCOPEOutput) -> Tensor:
    clustering = soft_local_clustering(
        output.probabilities, output.node_mask, degrees=output.target_degrees
    )
    rows: list[Tensor] = []
    for row in range(output.probabilities.shape[0]):
        profile, _ = degree_conditioned_clustering(
            clustering[row], output.target_degrees[row], output.node_mask[row]
        )
        rows.append(profile)
    return torch.stack(rows)


def local_closure_intervention_loss(
    baseline: SCOPEOutput,
    changed: SCOPEOutput,
    *,
    minimum_response: float = 0.01,
    maximum_density_drift: float = 0.05,
    maximum_transitivity_drift: float = 0.02,
) -> Tensor:
    if baseline.local_closure_target is None or changed.local_closure_target is None:
        raise ValueError("local-closure intervention outputs require targets")
    if baseline.local_closure_active_mask is None or changed.local_closure_active_mask is None:
        raise ValueError("local-closure intervention outputs require active masks")
    if not torch.equal(baseline.node_mask, changed.node_mask):
        raise ValueError("local-closure intervention outputs must share node support")
    target_delta = (changed.local_closure_target - baseline.local_closure_target).detach()
    active = baseline.local_closure_active_mask & changed.local_closure_active_mask & (target_delta.abs() > 1e-9)
    eligible_rows = active.any(dim=1)
    if not bool(eligible_rows.any()):
        return baseline.probabilities.sum() * 0.0
    profile_delta = _local_closure_profiles(changed) - _local_closure_profiles(baseline)
    responses: list[Tensor] = []
    row_indices: list[int] = []
    for row in range(profile_delta.shape[0]):
        if not bool(eligible_rows[row]):
            continue
        mask = active[row]
        direction = torch.sign(target_delta[row, mask])
        responses.append(torch.mean(profile_delta[row, mask] * direction))
        row_indices.append(row)
    response = torch.stack(responses)
    selected = torch.as_tensor(row_indices, dtype=torch.long, device=response.device)
    density_drift = torch.abs(_densities(changed) - _densities(baseline))[selected]
    transitivity_drift = torch.abs(
        _soft_global_transitivity(changed) - _soft_global_transitivity(baseline)
    )[selected]
    return (
        _smooth_lower_margin(response, minimum_response, temperature=0.02)
        + _smooth_upper_margin(density_drift, maximum_density_drift, temperature=0.02)
        + _smooth_upper_margin(transitivity_drift, maximum_transitivity_drift, temperature=0.02)
    ).mean()


def _distributional_closure_histograms(output: SCOPEOutput) -> Tensor:
    clustering = soft_local_clustering(
        output.probabilities, output.node_mask, degrees=output.target_degrees
    )
    rows: list[Tensor] = []
    for row in range(output.probabilities.shape[0]):
        histogram, _ = soft_degree_conditioned_clustering_histogram(
            clustering[row], output.target_degrees[row], output.node_mask[row]
        )
        rows.append(histogram)
    return torch.stack(rows)


def _gradient_conditioned_relative_response(
    numerator: Tensor,
    denominator: Tensor,
    *,
    mode: str,
) -> Tensor:
    relative = numerator / denominator
    if mode == "relative":
        return relative
    if mode == "absolute_alignment_surrogate":
        # Preserve the relative-response value used by the frozen objective,
        # but differentiate through absolute directional alignment.  This
        # removes inverse-intervention-scale amplification without changing
        # any reported loss or margin decision.
        return relative.detach() + (numerator - numerator.detach())
    raise ValueError(f"unsupported distributional intervention gradient mode: {mode}")


def distributional_local_closure_intervention_loss(
    baseline: SCOPEOutput,
    changed: SCOPEOutput,
    *,
    minimum_response: float = 0.01,
    maximum_density_drift: float = 0.05,
    maximum_transitivity_drift: float = 0.02,
    gradient_mode: str = "relative",
) -> Tensor:
    if baseline.distributional_closure_target is None or changed.distributional_closure_target is None:
        raise ValueError("distributional local-closure intervention outputs require targets")
    if baseline.distributional_closure_active_mask is None or changed.distributional_closure_active_mask is None:
        raise ValueError("distributional local-closure intervention outputs require active masks")
    if not torch.equal(baseline.node_mask, changed.node_mask):
        raise ValueError("distributional intervention outputs must share node support")
    target_delta = (
        torch.cumsum(changed.distributional_closure_target, dim=-1)[..., :-1]
        - torch.cumsum(baseline.distributional_closure_target, dim=-1)[..., :-1]
    ).detach()
    active = (
        baseline.distributional_closure_active_mask
        & changed.distributional_closure_active_mask
        & (target_delta.abs().sum(dim=-1) > 1e-9)
    )
    if not bool(active.any()):
        return baseline.probabilities.sum() * 0.0
    generated_delta = (
        torch.cumsum(_distributional_closure_histograms(changed), dim=-1)[..., :-1]
        - torch.cumsum(_distributional_closure_histograms(baseline), dim=-1)[..., :-1]
    )
    numerator = torch.sum(generated_delta * target_delta, dim=-1)
    denominator = torch.sum(target_delta.square(), dim=-1).clamp_min(1e-8)
    response = _gradient_conditioned_relative_response(
        numerator,
        denominator,
        mode=gradient_mode,
    )[active]
    selected_rows = torch.nonzero(active.any(dim=1), as_tuple=False).flatten()
    density_drift = torch.abs(_densities(changed) - _densities(baseline))[selected_rows]
    transitivity_drift = torch.abs(
        _soft_global_transitivity(changed) - _soft_global_transitivity(baseline)
    )[selected_rows]
    # One row can contain multiple active intervened strata; aggregate the
    # response terms directly and apply row-level drift penalties once.
    return (
        _smooth_lower_margin(response, minimum_response, temperature=0.02).mean()
        + _smooth_upper_margin(density_drift, maximum_density_drift, temperature=0.02).mean()
        + _smooth_upper_margin(transitivity_drift, maximum_transitivity_drift, temperature=0.02).mean()
    )

def checked_effective_gradient(name: str, loss: Tensor, tensors: tuple[Tensor, ...]) -> Tensor:
    if not torch.isfinite(loss):
        raise ValueError(f"{name} loss must be finite")
    gradients = torch.autograd.grad(
        loss,
        tensors,
        retain_graph=True,
        create_graph=False,
        allow_unused=True,
    )
    finite_values = [gradient for gradient in gradients if gradient is not None]
    if not finite_values:
        raise ValueError(f"{name} has zero effective gradient")
    if any(not torch.isfinite(gradient).all() for gradient in finite_values):
        raise ValueError(f"{name} effective gradient must be finite")
    norm = sum(torch.sum(gradient.square()) for gradient in finite_values).sqrt()
    if float(norm.detach()) <= 0.0:
        raise ValueError(f"{name} has zero effective gradient")
    return norm


def hard_forward_topology_statistics(output: SCOPEOutput) -> dict[str, Tensor]:
    statistics = soft_plan_statistics(output.straight_through_adjacency, output.node_mask)
    return {
        **statistics,
        "strict_edge_count": _edge_counts(output),
        "strict_density": _densities(output),
    }


def scope_objective(
    output: SCOPEOutput,
    target_plan: Tensor,
    weights: SCOPELossWeights,
    *,
    low_density: SCOPEOutput | None = None,
    high_density: SCOPEOutput | None = None,
    degree_pair: tuple[SCOPEOutput, SCOPEOutput] | None = None,
    residual_pair: tuple[SCOPEOutput, SCOPEOutput] | None = None,
    local_closure_pair: tuple[SCOPEOutput, SCOPEOutput] | None = None,
    distributional_closure_pair: tuple[SCOPEOutput, SCOPEOutput] | None = None,
    residual_kl: Tensor | None = None,
    distributional_intervention_gradient_mode: str = "relative",
) -> SCOPELoss:
    plan_loss = plan_consistency_loss(
        output.straight_through_adjacency,
        output.node_mask,
        target_plan,
        {"density": 1.0, "degree_shape": 1.0, "clustering_shape": 1.0, "spectrum": 1.0},
    )
    zero = output.probabilities.sum() * 0.0
    intervention = zero
    locality = zero
    effective_gradients: dict[str, Tensor] = {}
    if (low_density is None) != (high_density is None):
        raise ValueError("low_density and high_density must be supplied together")
    if low_density is not None and high_density is not None:
        density_loss = density_intervention_loss(low_density, high_density)
        effective_gradients["density_intervention"] = checked_effective_gradient(
            "density_intervention", density_loss, (low_density.probabilities, high_density.probabilities)
        )
        intervention = intervention + density_loss
    if degree_pair is not None:
        identifiable_degree_rows = _degree_intervention_identifiable_rows(
            *degree_pair
        )
        degree_loss = degree_intervention_loss(*degree_pair)
        if bool(identifiable_degree_rows.any()):
            effective_gradients["degree_intervention"] = checked_effective_gradient(
                "degree_intervention",
                degree_loss,
                tuple(item.probabilities for item in degree_pair),
            )
        intervention = intervention + degree_loss
    if residual_pair is not None:
        locality = residual_locality_loss(*residual_pair)
        effective_gradients["residual_locality"] = checked_effective_gradient(
            "residual_locality", locality, tuple(item.probabilities for item in residual_pair)
        )
    local_intervention = zero
    if local_closure_pair is not None:
        local_intervention = local_closure_intervention_loss(*local_closure_pair)
        left_target = local_closure_pair[0].local_closure_target
        right_target = local_closure_pair[1].local_closure_target
        assert left_target is not None and right_target is not None
        if bool(((right_target - left_target).abs() > 1e-9).any()):
            effective_gradients["local_closure_intervention"] = checked_effective_gradient(
                "local_closure_intervention",
                local_intervention,
                tuple(item.probabilities for item in local_closure_pair),
            )
    if distributional_closure_pair is not None:
        local_intervention = distributional_local_closure_intervention_loss(
            *distributional_closure_pair,
            gradient_mode=distributional_intervention_gradient_mode,
        )
        left_target = distributional_closure_pair[0].distributional_closure_target
        right_target = distributional_closure_pair[1].distributional_closure_target
        assert left_target is not None and right_target is not None
        if bool(((right_target - left_target).abs() > 1e-9).any()):
            effective_gradients["local_closure_intervention"] = checked_effective_gradient(
                "local_closure_intervention",
                local_intervention,
                tuple(item.probabilities for item in distributional_closure_pair),
            )
    kl = zero if residual_kl is None else residual_kl
    local_mean_loss = local_closure_profile_loss(output)
    distributional_loss = distributional_local_closure_loss(output)
    if output.distributional_closure_target is not None:
        local_closure_loss = distributional_loss + 0.25 * local_mean_loss
    else:
        local_closure_loss = local_mean_loss
    if (
        (output.local_closure_target is not None or output.distributional_closure_target is not None)
        and float(weights.local_closure) > 0.0
    ):
        effective_gradients["local_closure_profile"] = checked_effective_gradient(
            "local_closure_profile", local_closure_loss, (output.probabilities,)
        )
    components = {
        "density": plan_loss.components["density"],
        "degree": plan_loss.components["degree_shape"],
        "clustering": plan_loss.components["clustering_shape"],
        "spectrum": plan_loss.components["spectrum"],
        "projection": projection_residual_loss(output),
        "polarization": strict_polarization_loss(output),
        "connectivity": connectivity_barrier_loss(output),
        "intervention": intervention,
        "residual_locality": locality,
        "residual_kl": kl,
    }
    if output.local_closure_target is not None or output.distributional_closure_target is not None:
        components["local_closure"] = local_closure_loss
    if local_closure_pair is not None or distributional_closure_pair is not None:
        components["local_closure_intervention"] = local_intervention
    total = sum(components[name] * float(getattr(weights, name)) for name in components)
    if not torch.isfinite(total):
        raise FloatingPointError("SCOPE objective is nonfinite")
    return SCOPELoss(
        total=total,
        components=components,
        statistics=hard_forward_topology_statistics(output),
        effective_gradients=effective_gradients,
    )
