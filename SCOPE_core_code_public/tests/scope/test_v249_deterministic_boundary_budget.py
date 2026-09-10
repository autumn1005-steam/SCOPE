from __future__ import annotations

import pytest
import torch

from topogenfound.scope.control import (
    StructuralControl,
    build_feasible_degree_budget,
)
from topogenfound.scope.projection import (
    ProjectionConfig,
    SymmetricDegreeProjection,
)


def _plan(
    density: float,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    plan = torch.zeros(21, dtype=dtype)
    plan[1] = density

    # A constant degree-quantile profile is sufficient here.
    # At saturated density the degree vector is mathematically
    # determined by density alone.
    plan[2:7] = 0.0

    return plan


@pytest.mark.parametrize(
    ("density", "node_count", "expected_degree", "expected_edges"),
    [
        (1.0, 2, 1.0, 1.0),
        (0.0, 2, 0.0, 0.0),
        (1.0, 7, 6.0, 21.0),
        (0.0, 7, 0.0, 0.0),
    ],
)
def test_v249_saturated_density_has_exact_deterministic_budget(
    density: float,
    node_count: int,
    expected_degree: float,
    expected_edges: float,
) -> None:
    roles = torch.randn(
        node_count,
        generator=torch.Generator().manual_seed(17),
        dtype=torch.float32,
        requires_grad=True,
    )

    control = StructuralControl.from_plan(
        _plan(density),
        node_count=node_count,
    )

    budget = build_feasible_degree_budget(
        control,
        roles,
    )

    expected = torch.full(
        (node_count,),
        expected_degree,
        dtype=roles.dtype,
        device=roles.device,
    )

    # density=1 => the unique complete graph.
    # density=0 => the unique empty graph.
    assert torch.equal(
        budget.target_degrees,
        expected,
    )

    assert float(budget.target_edge_count) == pytest.approx(
        expected_edges,
        abs=1e-6,
    )

    assert float(budget.max_sum_error) <= 1e-5

    # There is no degree-shape freedom once the density is saturated.
    assert float(budget.shape_retention) == 0.0

    # Complete/empty graph degree vectors lie on the graphical
    # polytope boundary, hence zero minimum slack is legitimate.
    assert float(
        budget.min_fractional_graphical_slack
    ) >= -1e-8

    # This is intentionally a deterministic boundary reference,
    # not a fake strict-interior reference.
    assert float(
        budget.min_reference_edge_margin
    ) == 0.0

    assert torch.isfinite(
        budget.soft_ranks
    ).all()


@pytest.mark.parametrize(
    "density",
    [
        1.0 - 1e-3,
        1e-3,
    ],
)
def test_v249_near_endpoint_density_still_uses_strict_interior_path(
    density: float,
) -> None:
    node_count = 8

    roles = torch.randn(
        node_count,
        generator=torch.Generator().manual_seed(29),
    )

    control = StructuralControl.from_plan(
        _plan(density),
        node_count=node_count,
    )

    budget = build_feasible_degree_budget(
        control,
        roles,
    )

    assert float(
        budget.min_reference_edge_margin
    ) >= 1e-5

    assert float(
        budget.min_reference_edge_margin
    ) > 0.0


@pytest.mark.parametrize(
    ("density", "target_value"),
    [
        (1.0, 1.0),
        (0.0, 0.0),
    ],
)
def test_v249_frozen_projection_accepts_exact_k2_boundary_degree_target(
    density: float,
    target_value: float,
) -> None:
    node_count = 2

    roles = torch.tensor(
        [-0.25, 0.25],
        dtype=torch.float32,
    )

    control = StructuralControl.from_plan(
        _plan(density),
        node_count=node_count,
    )

    budget = build_feasible_degree_budget(
        control,
        roles,
    )

    # Keep the frozen formal projection tolerance.
    layer = SymmetricDegreeProjection(
        ProjectionConfig(
            tolerance=0.002,
            max_iterations=256,
        )
    )

    raw_logits = torch.zeros(
        1,
        node_count,
        node_count,
        dtype=torch.float32,
    )

    node_mask = torch.ones(
        1,
        node_count,
        dtype=torch.bool,
    )

    result = layer(
        raw_logits,
        budget.target_degrees[None],
        node_mask,
    )

    assert bool(result.converged.all())

    assert float(
        result.max_degree_residual.max()
    ) <= 0.002

    assert torch.allclose(
        budget.target_degrees,
        torch.full(
            (node_count,),
            target_value,
            dtype=torch.float32,
        ),
        atol=0.0,
        rtol=0.0,
    )
