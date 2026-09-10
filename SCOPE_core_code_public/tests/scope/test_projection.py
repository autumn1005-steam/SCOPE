from __future__ import annotations

import pytest
import torch

from topogenfound.scope.projection import (
    ProjectionConfig,
    ProjectionConvergenceError,
    SymmetricDegreeProjection,
)


def _symmetric_logits(batch: int, nodes: int, seed: int, *, dtype=torch.float64):
    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(batch, nodes, nodes, generator=generator, dtype=dtype)
    values = 0.5 * (values + values.transpose(1, 2))
    diagonal = torch.arange(nodes)
    values[:, diagonal, diagonal] = 0.0
    return values


def test_projection_is_symmetric_equivariant_and_converged() -> None:
    layer = SymmetricDegreeProjection(
        ProjectionConfig(iterations=64, damping=0.55, tolerance=1e-3)
    )
    raw = _symmetric_logits(batch=2, nodes=6, seed=7)
    mask = torch.ones(2, 6, dtype=torch.bool)
    degrees = torch.tensor(
        [[2.0, 2.0, 2.0, 2.0, 2.0, 2.0], [1.0, 2.0, 2.0, 3.0, 3.0, 1.0]],
        dtype=raw.dtype,
    )

    result = layer(raw, degrees, mask)
    permutation = torch.tensor([4, 0, 5, 2, 1, 3])
    changed = layer(
        raw[:, permutation][:, :, permutation],
        degrees[:, permutation],
        mask[:, permutation],
    )

    assert result.converged.all()
    assert result.max_degree_residual.max().item() <= 1e-3
    assert result.iterations == 64
    assert torch.allclose(result.probabilities, result.probabilities.transpose(1, 2))
    assert torch.allclose(
        changed.probabilities,
        result.probabilities[:, permutation][:, :, permutation],
        atol=2e-5,
    )


def test_projection_masks_padding_and_diagonal() -> None:
    layer = SymmetricDegreeProjection(ProjectionConfig(iterations=64, tolerance=1e-3))
    raw = _symmetric_logits(batch=1, nodes=6, seed=11)
    mask = torch.tensor([[True, True, True, True, False, False]])
    degrees = torch.tensor([[1.5, 1.5, 1.5, 1.5, 0.0, 0.0]], dtype=raw.dtype)
    result = layer(raw, degrees, mask)

    assert torch.count_nonzero(result.probabilities[:, 4:]) == 0
    assert torch.count_nonzero(result.probabilities[:, :, 4:]) == 0
    assert torch.count_nonzero(torch.diagonal(result.probabilities, dim1=1, dim2=2)) == 0
    assert torch.count_nonzero(result.node_duals[:, 4:]) == 0


def test_projection_is_differentiable() -> None:
    layer = SymmetricDegreeProjection(
        ProjectionConfig(iterations=64, damping=0.5, tolerance=2e-3)
    )
    raw = _symmetric_logits(batch=1, nodes=4, seed=5).requires_grad_(True)
    degrees = torch.full((1, 4), 1.5, dtype=raw.dtype, requires_grad=True)
    mask = torch.ones(1, 4, dtype=torch.bool)
    result = layer(raw, degrees, mask)
    loss = (result.probabilities * torch.arange(16, dtype=raw.dtype).reshape(1, 4, 4)).sum()
    gradients = torch.autograd.grad(loss, (raw, degrees))
    assert all(torch.isfinite(value).all() for value in gradients)
    assert all(torch.count_nonzero(value).item() > 0 for value in gradients)


def test_projection_failure_has_no_raw_fallback() -> None:
    layer = SymmetricDegreeProjection(
        ProjectionConfig(iterations=1, max_iterations=1, damping=0.5, tolerance=1e-8)
    )
    with pytest.raises(ProjectionConvergenceError):
        layer(
            torch.zeros(1, 8, 8, dtype=torch.float64),
            torch.full((1, 8), 3.0, dtype=torch.float64),
            torch.ones(1, 8, dtype=torch.bool),
        )


@pytest.mark.parametrize(
    "raw,degrees,mask",
    [
        (torch.zeros(1, 3, 4), torch.ones(1, 3), torch.ones(1, 3, dtype=torch.bool)),
        (torch.zeros(1, 3, 3), torch.ones(1, 4), torch.ones(1, 3, dtype=torch.bool)),
        (torch.zeros(1, 3, 3), torch.ones(1, 3), torch.ones(1, 4, dtype=torch.bool)),
        (torch.zeros(1, 3, 3), torch.tensor([[1.0, -1.0, 1.0]]), torch.ones(1, 3, dtype=torch.bool)),
    ],
)
def test_projection_rejects_invalid_inputs(raw, degrees, mask) -> None:
    layer = SymmetricDegreeProjection()
    with pytest.raises(ValueError):
        layer(raw, degrees, mask)


def test_projection_rejects_asymmetric_logits_and_infeasible_degrees() -> None:
    layer = SymmetricDegreeProjection()
    mask = torch.ones(1, 4, dtype=torch.bool)
    asymmetric = torch.zeros(1, 4, 4)
    asymmetric[0, 0, 1] = 1.0
    with pytest.raises(ValueError, match="symmetric"):
        layer(asymmetric, torch.ones(1, 4), mask)
    with pytest.raises(ValueError, match="feasible"):
        layer(torch.zeros(1, 4, 4), torch.full((1, 4), 4.0), mask)


def test_projection_adaptively_extends_beyond_minimum_iterations() -> None:
    # This is a feasible interior target that is intentionally slow for the
    # damped Newton updates. Fixed 32-step projection leaves residual > 1e-3,
    # while continued iterations converge comfortably.
    n = 8
    generator = torch.Generator().manual_seed(21)
    raw = torch.randn(1, n, n, generator=generator, dtype=torch.float64) * 3.0
    raw = 0.5 * (raw + raw.transpose(1, 2))
    diagonal = torch.arange(n)
    raw[:, diagonal, diagonal] = 0.0
    degrees = torch.full((1, n), 0.7, dtype=raw.dtype)
    mask = torch.ones(1, n, dtype=torch.bool)

    layer = SymmetricDegreeProjection(
        ProjectionConfig(
            iterations=32,
            max_iterations=128,
            check_interval=8,
            damping=0.5,
            tolerance=1e-3,
        )
    )
    result = layer(raw, degrees, mask)

    assert 32 < result.iterations <= 128
    assert result.converged.all()
    assert result.max_degree_residual.max().item() <= 1e-3


def test_projection_converges_on_repaired_extreme_degree_intervention_budget() -> None:
    from topogenfound.scope.control import StructuralControl, build_feasible_degree_budget

    n = 56
    plan = torch.zeros(21, dtype=torch.float64)
    plan[1] = 0.20
    plan[2:7] = torch.tensor([-0.84, -0.42, 0.0, 0.42, 0.84], dtype=torch.float64)
    roles = torch.randn(n, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    budget = build_feasible_degree_budget(StructuralControl.from_plan(plan, n), roles)

    raw = _symmetric_logits(batch=1, nodes=n, seed=17, dtype=torch.float64) * 2.5
    result = SymmetricDegreeProjection(
        ProjectionConfig(
            iterations=32,
            max_iterations=128,
            check_interval=8,
            damping=0.5,
            tolerance=1e-3,
        )
    )(
        raw,
        budget.target_degrees[None],
        torch.ones(1, n, dtype=torch.bool),
    )

    assert result.converged.all()
    assert result.max_degree_residual.max().item() <= 1e-3


def test_projection_trust_region_converges_under_saturated_affinities() -> None:
    from topogenfound.scope.control import StructuralControl, build_feasible_degree_budget

    n = 56
    plan = torch.zeros(21, dtype=torch.float32)
    plan[1] = 0.20
    plan[2:7] = torch.tensor([-0.84, -0.42, 0.0, 0.42, 0.84], dtype=torch.float32)
    roles = torch.randn(n, generator=torch.Generator().manual_seed(0), dtype=torch.float32)
    budget = build_feasible_degree_budget(StructuralControl.from_plan(plan, n), roles)

    raw = _symmetric_logits(batch=1, nodes=n, seed=17, dtype=torch.float32) * 20.0
    layer = SymmetricDegreeProjection(
        ProjectionConfig(
            iterations=32,
            max_iterations=256,
            check_interval=8,
            damping=0.5,
            tolerance=1e-3,
            max_dual_step=5.0,
        )
    )
    result = layer(raw, budget.target_degrees[None], torch.ones(1, n, dtype=torch.bool))

    assert result.converged.all()
    assert result.max_degree_residual.max().item() <= 1e-3
    assert result.iterations <= 256


def test_continuation_remains_fallback_after_full_hessian_warm_start() -> None:
    """v2.4.3 must retain continuation after an insufficient Hessian warm start."""
    node_count = 16
    generator = torch.Generator().manual_seed(3)

    # Build an explicitly feasible interior degree target from a latent
    # symmetric probability matrix.  This avoids conflating fallback behavior
    # with target infeasibility.
    latent = torch.randn(
        node_count,
        generator=generator,
        dtype=torch.float32,
    ) * 2.3
    reference_logits = latent[:, None] + latent[None, :]
    reference_probabilities = torch.sigmoid(reference_logits)
    reference_probabilities.fill_diagonal_(0.0)
    target = (
        reference_probabilities.sum(dim=-1)
        .unsqueeze(0)
        .detach()
        .requires_grad_(True)
    )

    # Deterministic extreme symmetric affinity.  With this configuration the
    # ordinary direct solve is known to be insufficient, while v2.4.3 first
    # attempts the full-Hessian warm-start route and then still needs adaptive
    # continuation to finish the projection.
    raw = torch.randn(
        node_count,
        node_count,
        generator=generator,
        dtype=torch.float32,
    )
    raw = 0.5 * (raw + raw.T) * 100.0
    raw.fill_diagonal_(0.0)
    raw = raw.unsqueeze(0).requires_grad_(True)
    mask = torch.ones(1, node_count, dtype=torch.bool)

    layer = SymmetricDegreeProjection(
        ProjectionConfig(
            iterations=32,
            max_iterations=32,
            tolerance=1e-3,
        )
    )

    # Negative premise of this fixture: the ordinary direct stage alone does
    # not solve the case.
    with torch.no_grad():
        direct = layer._solve_stage(
            raw.detach(),
            target.detach(),
            mask,
        )
    assert direct.converged.tolist() == [False]

    result = layer(raw, target, mask)

    # Scientific contract: feasible target is solved to the frozen tolerance.
    assert result.converged.tolist() == [True]
    assert result.max_degree_residual.item() <= 1e-3

    # v2.4.3 solver-order contract: full-Hessian is attempted before the
    # continuation fallback.  This fixture intentionally remains difficult
    # enough that continuation is still exercised afterward.
    assert result.used_full_hessian_warm_start.tolist() == [True]
    assert result.used_continuation.tolist() == [True]
    assert result.continuation_stages.item() > 0

    # The accepted final projection must remain differentiable w.r.t. both the
    # raw affinity logits and target degrees.
    weights = torch.arange(
        node_count * node_count,
        dtype=result.probabilities.dtype,
    ).reshape(1, node_count, node_count)
    gradients = torch.autograd.grad(
        (result.probabilities * weights).sum(),
        (raw, target),
    )
    assert all(torch.isfinite(value).all() for value in gradients)
    assert all(torch.count_nonzero(value).item() > 0 for value in gradients)

def test_projection_preserves_probability_symmetry_under_large_float32_duals() -> None:
    """Converged projection must remain symmetric enough for hard realization."""
    from topogenfound.scope.control import StructuralControl, build_feasible_degree_budget

    node_count = 56
    plan = torch.zeros(21, dtype=torch.float32)
    plan[1] = 0.10
    plan[2:7] = torch.tensor([-0.03, -0.01, 0.0, 0.01, 0.03])
    roles = torch.randn(node_count, generator=torch.Generator().manual_seed(7))
    budget = build_feasible_degree_budget(
        StructuralControl.from_plan(plan, node_count=node_count),
        roles,
    )

    generator = torch.Generator().manual_seed(4)
    raw = torch.randn(1, node_count, node_count, generator=generator, dtype=torch.float32)
    raw = 0.5 * (raw + raw.transpose(1, 2)) * 40.0
    raw[:, torch.arange(node_count), torch.arange(node_count)] = 0.0

    result = SymmetricDegreeProjection(ProjectionConfig())(
        raw,
        budget.target_degrees.unsqueeze(0),
        torch.ones(1, node_count, dtype=torch.bool),
    )

    asymmetry = (result.probabilities - result.probabilities.transpose(1, 2)).abs().max()
    assert result.converged.tolist() == [True]
    assert asymmetry.item() <= 5e-7


def test_full_hessian_hotfix_recovers_after_direct_and_continuation_fail() -> None:
    node_count = 12
    generator = torch.Generator().manual_seed(4)
    latent = torch.randn(node_count, generator=generator) * 2.3
    reference_logits = latent[:, None] + latent[None, :]
    reference_probabilities = torch.sigmoid(reference_logits)
    reference_probabilities.fill_diagonal_(0.0)
    target = reference_probabilities.sum(dim=-1).unsqueeze(0)

    raw = torch.randn(node_count, node_count, generator=generator)
    raw = 0.5 * (raw + raw.T) * 50.0
    raw.fill_diagonal_(0.0)
    raw = raw.unsqueeze(0)
    mask = torch.ones(1, node_count, dtype=torch.bool)

    layer = SymmetricDegreeProjection(
        ProjectionConfig(
            iterations=32,
            max_iterations=32,
            tolerance=1e-3,
            continuation_max_attempts=1,
        )
    )
    result = layer(raw, target, mask)

    assert result.converged.tolist() == [True]
    assert result.max_degree_residual.item() <= 1e-3
    assert result.used_full_hessian_warm_start.tolist() == [True]
    assert result.full_hessian_warm_start_steps.item() > 0


def test_full_hessian_hotfix_keeps_normal_success_path_inactive() -> None:
    raw = _symmetric_logits(batch=1, nodes=8, seed=91, dtype=torch.float32)
    degrees = torch.full((1, 8), 2.5, dtype=torch.float32)
    mask = torch.ones(1, 8, dtype=torch.bool)
    result = SymmetricDegreeProjection(ProjectionConfig())(raw, degrees, mask)
    assert result.converged.tolist() == [True]
    assert result.used_full_hessian_warm_start.tolist() == [False]
    assert result.full_hessian_warm_start_steps.tolist() == [0]
