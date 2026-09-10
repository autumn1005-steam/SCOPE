from __future__ import annotations

import torch

from topogenfound.scope.decoder import SCOPEOutput
from topogenfound.scope.hard_projection import (
    HardProjectionResult,
)
from topogenfound.scope.objective import (
    SCOPELossWeights,
    degree_intervention_loss,
    scope_objective,
)
from topogenfound.scope.projection import (
    ProjectionResult,
)


def _output(
    probabilities: torch.Tensor,
    target_degrees: torch.Tensor,
) -> SCOPEOutput:
    probabilities.retain_grad()

    batch, nodes, _ = probabilities.shape

    mask = torch.ones(
        batch,
        nodes,
        dtype=torch.bool,
        device=probabilities.device,
    )

    diagonal = torch.eye(
        nodes,
        dtype=torch.bool,
        device=probabilities.device,
    )[None]

    probabilities_masked = (
        probabilities
        * (~diagonal).to(probabilities.dtype)
    )

    probabilities_masked.retain_grad()

    hard = (
        (probabilities_masked >= 0.5)
        & ~diagonal
    )

    straight = (
        hard.to(probabilities.dtype).detach()
        - probabilities_masked.detach()
        + probabilities_masked
    )

    residual = (
        target_degrees
        - probabilities_masked.sum(dim=-1)
    ).abs().max(dim=1).values

    projection = ProjectionResult(
        projected_logits=torch.zeros_like(
            probabilities
        ),
        probabilities=probabilities_masked,
        node_duals=torch.zeros(
            batch,
            nodes,
            dtype=probabilities.dtype,
        ),
        graph_duals=torch.zeros(
            batch,
            1,
            dtype=probabilities.dtype,
        ),
        max_degree_residual=residual,
        iterations=32,
        converged=residual <= 1e-3,
    )

    hard_projection = HardProjectionResult(
        adjacency=hard,
        integer_degrees=hard.to(
            torch.long
        ).sum(dim=-1),
        max_integer_degree_error=torch.abs(
            hard.to(probabilities.dtype).sum(dim=-1)
            - target_degrees
        ).max(dim=1).values,
        graphical_repair_steps=torch.zeros(
            batch,
            dtype=torch.long,
        ),
        target_transitivity=torch.full(
            (batch,),
            float("nan"),
            dtype=probabilities.dtype,
        ),
        realized_transitivity=torch.zeros(
            batch,
            dtype=probabilities.dtype,
        ),
        target_triangle_count=torch.full(
            (batch,),
            float("nan"),
            dtype=probabilities.dtype,
        ),
        realized_triangle_count=torch.zeros(
            batch,
            dtype=torch.long,
        ),
        transitivity_abs_error=torch.full(
            (batch,),
            float("nan"),
            dtype=probabilities.dtype,
        ),
        triangle_swap_steps=torch.zeros(
            batch,
            dtype=torch.long,
        ),
        mode="threshold",
    )

    return SCOPEOutput(
        raw_logits=torch.zeros_like(
            probabilities
        ),
        projected_logits=torch.zeros_like(
            probabilities
        ),
        probabilities=probabilities_masked,
        hard_adjacency=hard,
        straight_through_adjacency=straight,
        node_mask=mask,
        target_degrees=target_degrees,
        budget_shape_retention=torch.ones(
            batch,
            dtype=probabilities.dtype,
        ),
        budget_fractional_graphical_slack=torch.ones(
            batch,
            dtype=probabilities.dtype,
        ),
        budget_reference_edge_margin=torch.ones(
            batch,
            dtype=probabilities.dtype,
        ),
        projection=projection,
        hard_projection=hard_projection,
    )


def _symmetric(
    values: list[list[float]],
) -> torch.Tensor:
    value = torch.tensor(
        values,
        dtype=torch.float64,
    )
    value = 0.5 * (
        value + value.T
    )
    return value.unsqueeze(0)


def test_all_saturated_rows_have_zero_degree_intervention_loss() -> None:
    # Complete K2: no degree-shape freedom exists.
    base_probability = _symmetric(
        [
            [0.0, 0.90],
            [0.90, 0.0],
        ]
    ).requires_grad_(True)

    changed_probability = _symmetric(
        [
            [0.0, 0.80],
            [0.80, 0.0],
        ]
    ).requires_grad_(True)

    target = torch.tensor(
        [[1.0, 1.0]],
        dtype=torch.float64,
    )

    baseline = _output(
        base_probability,
        target,
    )

    changed = _output(
        changed_probability,
        target.clone(),
    )

    loss = degree_intervention_loss(
        baseline,
        changed,
    )

    assert torch.isfinite(loss)
    assert float(loss.detach()) == 0.0
    assert loss.requires_grad

    loss.backward()

    assert baseline.probabilities.grad is not None
    assert changed.probabilities.grad is not None

    assert (
        torch.count_nonzero(
            baseline.probabilities.grad
        ).item()
        == 0
    )

    assert (
        torch.count_nonzero(
            changed.probabilities.grad
        ).item()
        == 0
    )


def test_mixed_batch_skips_only_unidentifiable_degree_rows() -> None:
    base_rows = torch.tensor(
        [
            [
                [0.0, .90, .90, .90],
                [.90, 0.0, .90, .90],
                [.90, .90, 0.0, .90],
                [.90, .90, .90, 0.0],
            ],
            [
                [0.0, .40, .40, .40],
                [.40, 0.0, .40, .40],
                [.40, .40, 0.0, .40],
                [.40, .40, .40, 0.0],
            ],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )

    changed_rows = base_rows.detach().clone().requires_grad_(
        True
    )

    base_target = torch.tensor(
        [
            [3.0, 3.0, 3.0, 3.0],
            [1.0, 1.0, 2.0, 2.0],
        ],
        dtype=torch.float64,
    )

    changed_target = torch.tensor(
        [
            [3.0, 3.0, 3.0, 3.0],
            [0.5, 1.0, 2.0, 2.5],
        ],
        dtype=torch.float64,
    )

    mixed_base = _output(
        base_rows,
        base_target,
    )

    mixed_changed = _output(
        changed_rows,
        changed_target,
    )

    mixed_loss = degree_intervention_loss(
        mixed_base,
        mixed_changed,
        minimum_response=0.1,
    )

    single_base_probability = (
        base_rows.detach()[1:2]
        .clone()
        .requires_grad_(True)
    )

    single_changed_probability = (
        changed_rows.detach()[1:2]
        .clone()
        .requires_grad_(True)
    )

    single_base = _output(
        single_base_probability,
        base_target[1:2],
    )

    single_changed = _output(
        single_changed_probability,
        changed_target[1:2],
    )

    single_loss = degree_intervention_loss(
        single_base,
        single_changed,
        minimum_response=0.1,
    )

    # Adding a mathematically unidentifiable complete-graph
    # row must not dilute or change the informative row.
    assert torch.allclose(
        mixed_loss,
        single_loss,
        atol=1e-12,
        rtol=0.0,
    )

    mixed_loss.backward()

    # Boundary row is excluded from the intervention.
    assert torch.count_nonzero(
        mixed_base.probabilities.grad[0]
    ).item() == 0

    assert torch.count_nonzero(
        mixed_changed.probabilities.grad[0]
    ).item() == 0

    # Informative row still has an effective direction.
    informative_norm = (
        mixed_base.probabilities.grad[1]
        .square()
        .sum()
        + mixed_changed.probabilities.grad[1]
        .square()
        .sum()
    ).sqrt()

    assert float(
        informative_norm.detach()
    ) > 0.0


def test_scope_objective_does_not_fabricate_degree_gradient_for_saturated_pair() -> None:
    probability = _symmetric(
        [
            [0.0, 0.90],
            [0.90, 0.0],
        ]
    ).requires_grad_(True)

    changed_probability = _symmetric(
        [
            [0.0, 0.80],
            [0.80, 0.0],
        ]
    ).requires_grad_(True)

    target = torch.tensor(
        [[1.0, 1.0]],
        dtype=torch.float64,
    )

    baseline = _output(
        probability,
        target,
    )

    changed = _output(
        changed_probability,
        target.clone(),
    )

    plan = torch.zeros(
        (1, 21),
        dtype=torch.float64,
    )

    plan[:, 1] = 1.0
    plan[:, 2:7] = torch.tensor(
        [
            -0.20,
            -0.10,
            0.0,
            0.10,
            0.20,
        ],
        dtype=torch.float64,
    )

    result = scope_objective(
        baseline,
        target_plan=plan,
        weights=SCOPELossWeights(),
        degree_pair=(
            baseline,
            changed,
        ),
    )

    assert torch.isfinite(
        result.components["intervention"]
    )

    assert float(
        result.components[
            "intervention"
        ].detach()
    ) == 0.0

    # This is deliberately absent rather than a fake zero
    # effective-gradient certificate.
    assert (
        "degree_intervention"
        not in result.effective_gradients
    )
