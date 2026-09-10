from __future__ import annotations

import pytest
import torch

from topogenfound.scope.decoder import SCOPEOutput
from topogenfound.scope.hard_projection import HardProjectionResult
from topogenfound.scope.objective import (
    SCOPELossWeights,
    checked_effective_gradient,
    connectivity_barrier_loss,
    degree_intervention_loss,
    density_intervention_loss,
    projection_residual_loss,
    residual_locality_loss,
    scope_objective,
    strict_polarization_loss,
)
from topogenfound.scope.projection import ProjectionResult


def _plan(batch: int = 1) -> torch.Tensor:
    row = torch.tensor(
        [0.0, 0.5, -0.2, -0.1, 0.0, 0.1, 0.2, 0.1, 0.2, 0.3,
         0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.7, 0.5, 0.3, 0.2],
        dtype=torch.float64,
    )
    return row.repeat(batch, 1)


def _output(probabilities: torch.Tensor, target_degrees: torch.Tensor | None = None) -> SCOPEOutput:
    probabilities.retain_grad()
    batch, nodes, _ = probabilities.shape
    mask = torch.ones(batch, nodes, dtype=torch.bool, device=probabilities.device)
    diagonal = torch.eye(nodes, dtype=torch.bool, device=probabilities.device)[None]
    probabilities_masked = probabilities * (~diagonal).to(probabilities.dtype)
    probabilities_masked.retain_grad()
    hard = (probabilities_masked >= 0.5) & ~diagonal
    straight = hard.to(probabilities.dtype).detach() - probabilities_masked.detach() + probabilities_masked
    degrees = target_degrees if target_degrees is not None else probabilities_masked.sum(dim=-1).detach()
    residual = (degrees - probabilities_masked.sum(dim=-1)).abs().max(dim=1).values
    projection = ProjectionResult(
        projected_logits=torch.zeros_like(probabilities),
        probabilities=probabilities_masked,
        node_duals=torch.zeros(batch, nodes, dtype=probabilities.dtype),
        graph_duals=torch.zeros(batch, 1, dtype=probabilities.dtype),
        max_degree_residual=residual,
        iterations=32,
        converged=residual <= 1e-3,
    )
    hard_projection = HardProjectionResult(
        adjacency=hard,
        integer_degrees=hard.to(torch.long).sum(dim=-1),
        max_integer_degree_error=torch.abs(
            hard.to(probabilities.dtype).sum(dim=-1) - degrees
        ).max(dim=1).values,
        graphical_repair_steps=torch.zeros(batch, dtype=torch.long),
        target_transitivity=torch.full((batch,), float("nan"), dtype=probabilities.dtype),
        realized_transitivity=torch.zeros(batch, dtype=probabilities.dtype),
        target_triangle_count=torch.full((batch,), float("nan"), dtype=probabilities.dtype),
        realized_triangle_count=torch.zeros(batch, dtype=torch.long),
        transitivity_abs_error=torch.full((batch,), float("nan"), dtype=probabilities.dtype),
        triangle_swap_steps=torch.zeros(batch, dtype=torch.long),
        mode="threshold",
    )
    return SCOPEOutput(
        raw_logits=torch.zeros_like(probabilities),
        projected_logits=torch.zeros_like(probabilities),
        probabilities=probabilities_masked,
        hard_adjacency=hard,
        straight_through_adjacency=straight,
        node_mask=mask,
        target_degrees=degrees,
        budget_shape_retention=torch.ones(batch, dtype=probabilities.dtype),
        budget_fractional_graphical_slack=torch.ones(batch, dtype=probabilities.dtype),
        budget_reference_edge_margin=torch.ones(batch, dtype=probabilities.dtype),
        projection=projection,
        hard_projection=hard_projection,
    )


def _symmetric(values) -> torch.Tensor:
    tensor = torch.tensor(values, dtype=torch.float64)
    tensor = 0.5 * (tensor + tensor.T)
    return tensor.unsqueeze(0).requires_grad_(True)


def test_objective_uses_hard_forward_values_and_soft_gradients() -> None:
    output = _output(_symmetric([[0.0, 0.49, 0.51], [0.49, 0.0, 0.8], [0.51, 0.8, 0.0]]))
    loss = scope_objective(output, target_plan=_plan(), weights=SCOPELossWeights())
    assert loss.statistics["strict_edge_count"].item() == 2.0
    assert tuple(loss.components) == (
        "density", "degree", "clustering", "spectrum", "projection",
        "polarization", "connectivity", "intervention", "residual_locality", "residual_kl",
    )
    loss.total.backward()
    assert output.probabilities.grad is not None
    assert torch.isfinite(output.probabilities.grad).all()
    assert torch.count_nonzero(output.probabilities.grad).item() > 0


def test_polarization_is_active_without_allowing_collapse() -> None:
    diffuse = _output(_symmetric([[0, .5, .5, .5], [.5, 0, .5, .5], [.5, .5, 0, .5], [.5, .5, .5, 0]]), torch.full((1, 4), 1.5, dtype=torch.float64))
    decisive = _output(_symmetric([[0, .99, .01, .99], [.99, 0, .99, .01], [.01, .99, 0, .99], [.99, .01, .99, 0]]), torch.full((1, 4), 2.0, dtype=torch.float64))
    collapsed = _output(_symmetric(torch.zeros(4, 4).tolist()), torch.full((1, 4), 2.0, dtype=torch.float64))
    assert strict_polarization_loss(decisive) < strict_polarization_loss(diffuse)
    assert projection_residual_loss(collapsed) > 0


def test_connectivity_barrier_prefers_connected_graphs() -> None:
    connected = _output(_symmetric([[0, .9, .1, .9], [.9, 0, .9, .1], [.1, .9, 0, .9], [.9, .1, .9, 0]]))
    disconnected = _output(_symmetric([[0, .9, .1, .1], [.9, 0, .1, .1], [.1, .1, 0, .9], [.1, .1, .9, 0]]))
    assert connectivity_barrier_loss(connected) < connectivity_barrier_loss(disconnected)


def test_intervention_losses_have_correct_sign_and_bounded_density() -> None:
    low = _output(_symmetric([[0, .4, .4, .4], [.4, 0, .4, .4], [.4, .4, 0, .4], [.4, .4, .4, 0]]))
    high = _output(_symmetric([[0, .8, .8, .8], [.8, 0, .8, .8], [.8, .8, 0, .8], [.8, .8, .8, 0]]))
    forward = density_intervention_loss(low, high)
    reverse = density_intervention_loss(high, low)
    assert forward > 0
    assert forward < reverse

    shape_a = _output(_symmetric([[0, .9, .9, .1], [.9, 0, .1, .1], [.9, .1, 0, .9], [.1, .1, .9, 0]]))
    shape_b = _output(_symmetric([[0, .9, .1, .9], [.9, 0, .9, .1], [.1, .9, 0, .9], [.9, .1, .9, 0]]))
    degree_loss = degree_intervention_loss(shape_a, shape_b, minimum_response=0.1)
    assert degree_loss > 0


def test_residual_locality_requires_nondensity_response() -> None:
    base = _output(_symmetric([[0, .9, .9, .1], [.9, 0, .1, .1], [.9, .1, 0, .9], [.1, .1, .9, 0]]))
    changed = _output(_symmetric([[0, .9, .1, .9], [.9, 0, .9, .1], [.1, .9, 0, .9], [.9, .1, .9, 0]]))
    same = _output(_symmetric([[0, .9, .9, .1], [.9, 0, .1, .1], [.9, .1, 0, .9], [.1, .1, .9, 0]]))
    changed_loss = residual_locality_loss(base, changed)
    same_loss = residual_locality_loss(base, same)
    assert changed_loss > 0
    assert changed_loss < same_loss


def test_objective_padding_is_unobservable() -> None:
    core = _symmetric([[0, .9, .1], [.9, 0, .9], [.1, .9, 0]])
    output = _output(core)
    padded_probabilities = torch.zeros(1, 5, 5, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        padded_probabilities[:, :3, :3] = core.detach()
    padded = _output(padded_probabilities)
    padded_mask = torch.tensor([[True, True, True, False, False]])
    object.__setattr__(padded, "node_mask", padded_mask)
    object.__setattr__(padded, "target_degrees", torch.nn.functional.pad(output.target_degrees, (0, 2)))
    left = scope_objective(output, _plan(), SCOPELossWeights())
    right = scope_objective(padded, _plan(), SCOPELossWeights())
    for key in left.statistics:
        assert torch.allclose(left.statistics[key], right.statistics[key], atol=1e-8), key


def test_zero_or_nonfinite_effective_gradient_fails_closed() -> None:
    value = torch.tensor(1.0, requires_grad=True)
    with pytest.raises(ValueError, match="zero effective gradient"):
        checked_effective_gradient("constant", value * 0.0, (value,))
    with pytest.raises(ValueError, match="finite"):
        checked_effective_gradient("nonfinite", value * torch.tensor(float("nan")), (value,))


def test_degree_intervention_has_directional_gradient_before_hard_flip() -> None:
    probabilities = _symmetric(
        [[0, .40, .40, .40], [.40, 0, .40, .40], [.40, .40, 0, .40], [.40, .40, .40, 0]]
    )
    baseline = _output(
        probabilities,
        torch.tensor([[1.0, 1.0, 2.0, 2.0]], dtype=torch.float64),
    )
    changed_probabilities = probabilities.detach().clone().requires_grad_(True)
    changed = _output(
        changed_probabilities,
        torch.tensor([[0.5, 1.0, 2.0, 2.5]], dtype=torch.float64),
    )
    # Both strict graphs are empty, so a symmetric |degree_a-degree_b| loss has
    # zero subgradient exactly where the intervention most needs a direction.
    assert torch.equal(baseline.hard_adjacency, changed.hard_adjacency)
    loss = degree_intervention_loss(baseline, changed, minimum_response=0.1)
    gradient = checked_effective_gradient(
        "degree_directional_probe", loss, (baseline.probabilities, changed.probabilities)
    )
    assert gradient > 0


def test_residual_locality_uses_nondensity_probability_redistribution_before_hard_flip() -> None:
    base_prob = _symmetric(
        [[0, .40, .40, .40], [.40, 0, .40, .40], [.40, .40, 0, .40], [.40, .40, .40, 0]]
    )
    changed_prob = _symmetric(
        [[0, .46, .36, .42], [.46, 0, .38, .39], [.36, .38, 0, .43], [.42, .39, .43, 0]]
    )
    base = _output(base_prob)
    changed = _output(changed_prob)
    assert torch.equal(base.hard_adjacency, changed.hard_adjacency)
    loss = residual_locality_loss(base, changed)
    gradient = checked_effective_gradient(
        "residual_probability_probe", loss, (base.probabilities, changed.probabilities)
    )
    assert gradient > 0


def test_degree_intervention_treats_target_direction_as_stop_gradient_control() -> None:
    base_prob = _symmetric(
        [[0, .40, .40, .40], [.40, 0, .40, .40], [.40, .40, 0, .40], [.40, .40, .40, 0]]
    )
    changed_prob = _symmetric(
        [[0, .70, .30, .40], [.70, 0, .30, .40], [.30, .30, 0, .40], [.40, .40, .40, 0]]
    )
    base_target = torch.tensor([[1.0, 1.0, 2.0, 2.0]], dtype=torch.float64, requires_grad=True)
    changed_target = torch.tensor([[0.5, 1.0, 2.0, 2.5]], dtype=torch.float64, requires_grad=True)
    baseline = _output(base_prob, base_target)
    changed = _output(changed_prob, changed_target)
    loss = degree_intervention_loss(baseline, changed)
    gradients = torch.autograd.grad(
        loss, (base_target, changed_target), allow_unused=True, retain_graph=True
    )
    assert all(gradient is None or torch.count_nonzero(gradient).item() == 0 for gradient in gradients)


def test_default_feasible_realization_objective_has_no_threshold_polarization_pressure() -> None:
    # SCOPE v2+ no longer discretizes with p>=0.5, so the old threshold
    # polarization term must not push projected probabilities toward saturation.
    assert SCOPELossWeights().polarization == 0.0


def test_v24_local_closure_profile_loss_has_finite_directional_gradient() -> None:
    from topogenfound.scope.objective import local_closure_profile_loss

    probabilities = _symmetric(
        [[0, .72, .65, .30], [.72, 0, .62, .28], [.65, .62, 0, .55], [.30, .28, .55, 0]]
    )
    output = _output(probabilities, torch.full((1, 4), 2.0, dtype=torch.float64))
    object.__setattr__(output, "local_closure_target", torch.tensor([[0.0, 0.0, 0.0, 0.85]], dtype=torch.float64))
    object.__setattr__(output, "local_closure_active_mask", torch.tensor([[False, False, False, True]]))
    loss = local_closure_profile_loss(output)
    assert loss > 0
    gradient = checked_effective_gradient("local_closure_profile", loss, (output.probabilities,))
    assert torch.isfinite(gradient)
    assert gradient > 0


def test_v24_local_closure_profile_loss_is_lower_for_matching_target() -> None:
    from topogenfound.scope.local_closure import degree_conditioned_clustering, soft_local_clustering
    from topogenfound.scope.objective import local_closure_profile_loss

    probabilities = _symmetric(
        [[0, .85, .80, .25], [.85, 0, .75, .30], [.80, .75, 0, .50], [.25, .30, .50, 0]]
    )
    output = _output(probabilities, torch.full((1, 4), 2.0, dtype=torch.float64))
    clustering = soft_local_clustering(output.probabilities, output.node_mask, degrees=output.target_degrees)[0]
    profile, active = degree_conditioned_clustering(
        clustering, output.target_degrees[0], output.node_mask[0]
    )
    object.__setattr__(output, "local_closure_target", profile.unsqueeze(0).detach())
    object.__setattr__(output, "local_closure_active_mask", active.unsqueeze(0))
    matching = local_closure_profile_loss(output)
    shifted = output.local_closure_target.clone()
    shifted[active.unsqueeze(0)] = (shifted[active.unsqueeze(0)] + 0.25).clamp(max=1.0)
    object.__setattr__(output, "local_closure_target", shifted)
    mismatched = local_closure_profile_loss(output)
    assert matching < mismatched


def test_v242_distributional_closure_loss_tracks_shape_and_has_gradient() -> None:
    from topogenfound.scope.local_closure import (
        soft_degree_conditioned_clustering_histogram,
        soft_local_clustering,
    )
    from topogenfound.scope.objective import distributional_local_closure_loss

    probabilities = _symmetric(
        [[0, .78, .72, .30], [.78, 0, .68, .28], [.72, .68, 0, .52], [.30, .28, .52, 0]]
    )
    output = _output(probabilities, torch.full((1, 4), 2.0, dtype=torch.float64))
    clustering = soft_local_clustering(
        output.probabilities, output.node_mask, degrees=output.target_degrees
    )[0]
    histogram, active = soft_degree_conditioned_clustering_histogram(
        clustering, output.target_degrees[0], output.node_mask[0]
    )
    object.__setattr__(output, "distributional_closure_target", histogram.unsqueeze(0).detach())
    object.__setattr__(output, "distributional_closure_active_mask", active.unsqueeze(0))
    matching = distributional_local_closure_loss(output)

    shifted = histogram.clone()
    row = int(torch.nonzero(active, as_tuple=False)[0].item())
    shifted[row] = torch.roll(shifted[row], shifts=2)
    shifted[row] = shifted[row] / shifted[row].sum()
    object.__setattr__(output, "distributional_closure_target", shifted.unsqueeze(0).detach())
    mismatching = distributional_local_closure_loss(output)

    assert mismatching > matching + 1e-4
    gradient = checked_effective_gradient(
        "distributional_local_closure", mismatching, (output.probabilities,)
    )
    assert torch.isfinite(gradient)
    assert gradient > 0
