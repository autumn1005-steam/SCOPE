from __future__ import annotations

import pytest
import torch

from topogenfound.scope.control import (
    StructuralControl,
    build_feasible_degree_budget,
)


def _plan(*, density: float = 0.25) -> torch.Tensor:
    plan = torch.zeros(21, dtype=torch.float64)
    plan[0] = torch.log1p(torch.tensor(8.0, dtype=torch.float64))
    plan[1] = density
    plan[2:7] = torch.tensor(
        [-0.15, -0.08, 0.0, 0.08, 0.15], dtype=torch.float64
    )
    plan[7:10] = torch.tensor([-0.04, 0.0, 0.05], dtype=torch.float64)
    plan[16:21] = torch.tensor([0.8, 0.6, 0.4, 0.2, 0.1], dtype=torch.float64)
    return plan


def test_degree_budget_is_feasible_and_permutation_equivariant() -> None:
    control = StructuralControl.from_plan(_plan(), node_count=8)
    roles = torch.tensor(
        [0.4, -0.2, 1.1, 0.0, -0.7, 0.8, 0.2, -0.4],
        dtype=torch.float64,
    )

    budget = build_feasible_degree_budget(control, roles)
    permutation = torch.tensor([2, 5, 0, 7, 1, 4, 6, 3])
    permuted = build_feasible_degree_budget(control, roles[permutation])

    assert torch.all((0.0 <= budget.target_degrees) & (budget.target_degrees <= 7.0))
    assert budget.target_degrees.sum().item() == pytest.approx(14.0, abs=1e-5)
    assert budget.target_edge_count.item() == pytest.approx(7.0, abs=1e-5)
    assert budget.max_sum_error.item() <= 1e-5
    assert torch.allclose(
        permuted.target_degrees,
        budget.target_degrees[permutation],
        atol=1e-9,
    )
    assert torch.allclose(
        permuted.soft_ranks,
        budget.soft_ranks[permutation],
        atol=1e-9,
    )


def test_budget_preserves_dtype_device_and_gradients() -> None:
    roles = torch.linspace(-1.0, 1.0, 8, dtype=torch.float64, requires_grad=True)
    budget = build_feasible_degree_budget(
        StructuralControl.from_plan(_plan(), node_count=8), roles
    )

    weighted = torch.dot(
        budget.target_degrees,
        torch.arange(1, 9, dtype=torch.float64),
    )
    weighted.backward()

    assert budget.target_degrees.dtype == torch.float64
    assert roles.grad is not None
    assert torch.isfinite(roles.grad).all()
    assert torch.count_nonzero(roles.grad).item() > 0


def test_float32_large_budget_closes_sum_without_breaking_equivariance() -> None:
    node_count = 56
    plan = torch.zeros(21, dtype=torch.float32)
    plan[1] = 0.10
    plan[2:7] = torch.tensor([-0.03, -0.01, 0.0, 0.01, 0.03])
    roles = torch.randn(node_count, generator=torch.Generator().manual_seed(7))
    control = StructuralControl.from_plan(plan, node_count=node_count)

    budget = build_feasible_degree_budget(control, roles)
    permutation = torch.randperm(
        node_count, generator=torch.Generator().manual_seed(11)
    )
    permuted = build_feasible_degree_budget(control, roles[permutation])

    numerical_bound = 16 * torch.finfo(torch.float32).eps * node_count
    assert budget.max_sum_error.item() <= numerical_bound
    assert torch.allclose(
        permuted.target_degrees,
        budget.target_degrees[permutation],
        atol=2e-6,
        rtol=0.0,
    )


def test_control_hash_changes_with_plan_or_node_count() -> None:
    baseline = StructuralControl.from_plan(_plan(), node_count=8)
    changed_plan = _plan()
    changed_plan[1] = 0.30

    assert baseline.control_hash != StructuralControl.from_plan(
        changed_plan, node_count=8
    ).control_hash
    assert baseline.control_hash != StructuralControl.from_plan(
        _plan(), node_count=9
    ).control_hash
    assert len(baseline.control_hash) == 64


@pytest.mark.parametrize("density", [-0.1, 1.1, float("nan")])
def test_invalid_density_fails_closed(density: float) -> None:
    plan = _plan()
    plan[1] = density
    with pytest.raises(ValueError):
        StructuralControl.from_plan(plan, node_count=8)


def test_invalid_plan_shape_quantiles_and_count_fail_closed() -> None:
    with pytest.raises(ValueError, match="shape"):
        StructuralControl.from_plan(torch.zeros(20), node_count=8)

    nonmonotone = _plan()
    nonmonotone[3] = -0.20
    with pytest.raises(ValueError, match="monotone"):
        StructuralControl.from_plan(nonmonotone, node_count=8)

    with pytest.raises(ValueError, match="node_count"):
        StructuralControl.from_plan(_plan(), node_count=1)
    with pytest.raises(ValueError, match="node_count"):
        StructuralControl.from_plan(_plan(), node_count=187)


def test_role_shape_and_finiteness_fail_closed() -> None:
    control = StructuralControl.from_plan(_plan(), node_count=8)
    with pytest.raises(ValueError, match="shape"):
        build_feasible_degree_budget(control, torch.zeros(7))
    roles = torch.zeros(8)
    roles[3] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        build_feasible_degree_budget(control, roles)


def _fractional_graphical_min_slack(degrees: torch.Tensor) -> float:
    ordered = torch.sort(degrees.detach().to(torch.float64), descending=True).values
    slacks = []
    for k in range(1, ordered.numel() + 1):
        lhs = ordered[:k].sum()
        rhs = float(k * (k - 1)) + torch.minimum(
            ordered[k:], ordered.new_tensor(float(k))
        ).sum()
        slacks.append(float((rhs - lhs).item()))
    return min(slacks)


def test_degree_budget_repairs_fractional_graphical_infeasibility_without_erasing_shape() -> None:
    node_count = 56
    plan = torch.zeros(21, dtype=torch.float64)
    plan[1] = 0.20
    plan[2:7] = torch.tensor([-0.80, -0.40, 0.0, 0.40, 0.80], dtype=torch.float64)
    roles = torch.randn(
        node_count,
        generator=torch.Generator().manual_seed(0),
        dtype=torch.float64,
        requires_grad=True,
    )
    budget = build_feasible_degree_budget(
        StructuralControl.from_plan(plan, node_count=node_count), roles
    )

    assert budget.shape_retention.item() > 0.0
    assert budget.shape_retention.item() < 1.0
    assert budget.min_fractional_graphical_slack.item() >= -1e-8
    assert budget.min_reference_edge_margin.item() >= 1e-5
    assert _fractional_graphical_min_slack(budget.target_degrees) >= -1e-8

    # The repair must preserve the density-controlled degree sum exactly.
    expected_sum = 0.20 * node_count * (node_count - 1)
    assert budget.target_degrees.sum().item() == pytest.approx(expected_sum, abs=1e-5)

    # The retained shape still trains the role encoder; feasibility repair is
    # not allowed to turn the target into a detached constant vector.
    weighted = torch.dot(
        budget.target_degrees,
        torch.arange(1, node_count + 1, dtype=torch.float64),
    )
    weighted.backward()
    assert roles.grad is not None
    assert torch.isfinite(roles.grad).all()
    assert torch.count_nonzero(roles.grad).item() > 0


def test_float32_budget_is_bitwise_permutation_equivariant() -> None:
    node_count = 56
    plan = torch.zeros(21, dtype=torch.float32)
    plan[1] = 0.10
    plan[2:7] = torch.tensor([-0.03, -0.01, 0.0, 0.01, 0.03])
    roles = torch.randn(node_count, generator=torch.Generator().manual_seed(7))
    control = StructuralControl.from_plan(plan, node_count=node_count)

    baseline = build_feasible_degree_budget(control, roles)
    permutation = torch.randperm(
        node_count, generator=torch.Generator().manual_seed(11)
    )
    permuted = build_feasible_degree_budget(control, roles[permutation])

    assert torch.equal(
        permuted.target_degrees,
        baseline.target_degrees[permutation],
    )
