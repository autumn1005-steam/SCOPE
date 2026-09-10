from __future__ import annotations

import torch

from topogenfound.scope.hard_projection import (
    FeasibleHardProjection,
    HardProjectionConfig,
)


def _symmetric_probabilities(nodes: int, seed: int = 7) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(1, nodes, nodes, generator=generator, dtype=torch.float64)
    logits = 0.5 * (logits + logits.transpose(1, 2))
    probs = torch.sigmoid(logits)
    diagonal = torch.arange(nodes)
    probs[:, diagonal, diagonal] = 0.0
    return probs


def test_feasible_hard_projection_realizes_exact_integer_degree_budget() -> None:
    probabilities = _symmetric_probabilities(6)
    target = torch.tensor([[2.2, 2.1, 1.9, 1.8, 2.0, 2.0]], dtype=torch.float64)
    mask = torch.ones(1, 6, dtype=torch.bool)

    result = FeasibleHardProjection(HardProjectionConfig(mode="degree_feasible"))(probabilities, target, mask)

    hard_degrees = result.adjacency.to(torch.float64).sum(dim=-1)
    assert torch.equal(result.adjacency, result.adjacency.transpose(1, 2))
    assert torch.count_nonzero(torch.diagonal(result.adjacency, dim1=1, dim2=2)) == 0
    assert torch.equal(hard_degrees, result.integer_degrees.to(torch.float64))
    assert int(result.integer_degrees.sum().item()) % 2 == 0
    assert result.max_integer_degree_error.item() <= 1.0


def test_feasible_hard_projection_repairs_nongraphical_rounding_without_changing_edge_budget() -> None:
    probabilities = _symmetric_probabilities(5, seed=11)
    target = torch.tensor([[4.0, 4.0, 1.0, 1.0, 0.0]], dtype=torch.float64)
    mask = torch.ones(1, 5, dtype=torch.bool)

    result = FeasibleHardProjection(HardProjectionConfig(mode="degree_feasible"))(probabilities, target, mask)

    degrees = result.integer_degrees[0]
    assert torch.equal(result.adjacency.to(torch.long).sum(dim=-1)[0], degrees)
    assert int(degrees.sum().item()) == 10
    assert result.graphical_repair_steps.item() > 0


def test_feasible_hard_projection_uses_affinity_to_break_havel_hakimi_ties() -> None:
    probabilities = torch.full((1, 4, 4), 0.01, dtype=torch.float64)
    probabilities[:, torch.arange(4), torch.arange(4)] = 0.0
    probabilities[0, 0, 1] = probabilities[0, 1, 0] = 0.99
    probabilities[0, 2, 3] = probabilities[0, 3, 2] = 0.98
    target = torch.ones(1, 4, dtype=torch.float64)
    mask = torch.ones(1, 4, dtype=torch.bool)

    result = FeasibleHardProjection(HardProjectionConfig(mode="degree_feasible"))(probabilities, target, mask)

    assert result.adjacency[0, 0, 1]
    assert result.adjacency[0, 2, 3]
    assert int(result.adjacency.sum().item()) == 4


def test_feasible_hard_projection_is_permutation_equivariant() -> None:
    probabilities = _symmetric_probabilities(7, seed=29)
    target = torch.tensor([[1.8, 2.2, 2.9, 3.1, 2.4, 1.6, 2.0]], dtype=torch.float64)
    mask = torch.ones(1, 7, dtype=torch.bool)
    projector = FeasibleHardProjection(HardProjectionConfig(mode="degree_feasible"))

    baseline = projector(probabilities, target, mask)
    permutation = torch.tensor([4, 0, 6, 2, 1, 5, 3])
    changed = projector(
        probabilities[:, permutation][:, :, permutation],
        target[:, permutation],
        mask[:, permutation],
    )

    assert torch.equal(
        changed.adjacency,
        baseline.adjacency[:, permutation][:, :, permutation],
    )
    assert torch.equal(changed.integer_degrees, baseline.integer_degrees[:, permutation])


def test_threshold_mode_remains_available_only_as_explicit_ablation() -> None:
    probabilities = torch.tensor(
        [[[0.0, 0.4, 0.7], [0.4, 0.0, 0.6], [0.7, 0.6, 0.0]]],
        dtype=torch.float64,
    )
    target = probabilities.sum(dim=-1)
    mask = torch.ones(1, 3, dtype=torch.bool)
    projector = FeasibleHardProjection(HardProjectionConfig(mode="threshold"))

    result = projector(probabilities, target, mask)

    expected = probabilities >= 0.5
    expected[:, torch.arange(3), torch.arange(3)] = False
    assert torch.equal(result.adjacency, expected)
    assert result.mode == "threshold"


def test_degree_preserving_swaps_never_reduce_projected_affinity_score() -> None:
    probabilities = _symmetric_probabilities(12, seed=101)
    target = torch.full((1, 12), 4.0, dtype=torch.float64)
    mask = torch.ones(1, 12, dtype=torch.bool)
    baseline = FeasibleHardProjection(HardProjectionConfig(mode="degree_feasible", swap_rounds=0))(
        probabilities, target, mask
    )
    optimized = FeasibleHardProjection(HardProjectionConfig(mode="degree_feasible", swap_rounds=8))(
        probabilities, target, mask
    )
    baseline_score = (
        baseline.adjacency.to(probabilities.dtype) * probabilities
    ).sum()
    optimized_score = (
        optimized.adjacency.to(probabilities.dtype) * probabilities
    ).sum()
    assert optimized_score >= baseline_score - 1e-12
    assert torch.equal(
        optimized.adjacency.to(torch.long).sum(dim=-1),
        baseline.adjacency.to(torch.long).sum(dim=-1),
    )


def _triangle_count(adjacency: torch.Tensor) -> int:
    a = adjacency.to(torch.float64)
    return int(torch.trace(a @ a @ a).item() // 6)


def test_clustering_aware_realization_reduces_triangle_error_without_changing_degrees() -> None:
    # Havel--Hakimi realizes degree-2 on six nodes as two triangles, while a
    # six-cycle has the identical degree sequence and zero transitivity.
    probabilities = torch.full((1, 6, 6), 0.5, dtype=torch.float64)
    probabilities[:, torch.arange(6), torch.arange(6)] = 0.0
    target = torch.full((1, 6), 2.0, dtype=torch.float64)
    mask = torch.ones(1, 6, dtype=torch.bool)

    degree_only = FeasibleHardProjection(
        HardProjectionConfig(mode="degree_feasible", swap_rounds=0)
    )(probabilities, target, mask)
    clustering_aware = FeasibleHardProjection(
        HardProjectionConfig(
            mode="degree_clustering_feasible",
            triangle_swap_rounds=16,
            triangle_candidate_edges=16,
            swap_rounds=0,
        )
    )(probabilities, target, mask, target_transitivity=torch.tensor([0.0], dtype=torch.float64))

    assert _triangle_count(degree_only.adjacency[0]) == 2
    assert _triangle_count(clustering_aware.adjacency[0]) == 0
    assert torch.equal(
        clustering_aware.adjacency.to(torch.long).sum(dim=-1),
        degree_only.adjacency.to(torch.long).sum(dim=-1),
    )
    assert clustering_aware.realized_triangle_count.item() == 0
    assert clustering_aware.target_triangle_count.item() == 0.0
    assert clustering_aware.transitivity_abs_error.item() == 0.0
    assert clustering_aware.triangle_swap_steps.item() >= 0


def test_clustering_aware_realization_is_permutation_equivariant() -> None:
    probabilities = _symmetric_probabilities(8, seed=211)
    target = torch.full((1, 8), 2.0, dtype=torch.float64)
    mask = torch.ones(1, 8, dtype=torch.bool)
    transitivity = torch.tensor([0.05], dtype=torch.float64)
    projector = FeasibleHardProjection(
        HardProjectionConfig(
            mode="degree_clustering_feasible",
            triangle_swap_rounds=24,
            triangle_candidate_edges=24,
        )
    )

    baseline = projector(probabilities, target, mask, target_transitivity=transitivity)
    permutation = torch.tensor([5, 0, 7, 2, 4, 1, 6, 3])
    changed = projector(
        probabilities[:, permutation][:, :, permutation],
        target[:, permutation],
        mask[:, permutation],
        target_transitivity=transitivity,
    )

    assert torch.equal(
        changed.adjacency,
        baseline.adjacency[:, permutation][:, :, permutation],
    )
    assert torch.equal(changed.integer_degrees, baseline.integer_degrees[:, permutation])
    assert torch.allclose(changed.realized_transitivity, baseline.realized_transitivity)


def test_clustering_aware_mode_requires_target_transitivity() -> None:
    probabilities = _symmetric_probabilities(6, seed=217)
    target = torch.full((1, 6), 2.0, dtype=torch.float64)
    mask = torch.ones(1, 6, dtype=torch.bool)
    projector = FeasibleHardProjection(
        HardProjectionConfig(mode="degree_clustering_feasible")
    )

    import pytest
    with pytest.raises(ValueError, match="target_transitivity"):
        projector(probabilities, target, mask)


def test_clustering_bracket_can_select_high_transitivity_realization() -> None:
    probabilities = torch.full((1, 6, 6), 0.5, dtype=torch.float64)
    probabilities[:, torch.arange(6), torch.arange(6)] = 0.0
    target = torch.full((1, 6), 2.0, dtype=torch.float64)
    mask = torch.ones(1, 6, dtype=torch.bool)
    projector = FeasibleHardProjection(
        HardProjectionConfig(
            mode="degree_clustering_feasible",
            triangle_swap_rounds=8,
            triangle_candidate_edges=16,
            swap_rounds=0,
        )
    )

    result = projector(
        probabilities,
        target,
        mask,
        target_transitivity=torch.tensor([1.0], dtype=torch.float64),
    )

    assert result.realized_triangle_count.item() == 2
    assert result.realized_transitivity.item() == 1.0
    assert result.transitivity_abs_error.item() == 0.0


def test_triangle_aware_randomized_realizations_preserve_degrees_and_never_worsen_target() -> None:
    for seed in (3, 17, 41):
        probabilities = _symmetric_probabilities(20, seed=seed)
        target = torch.full((1, 20), 4.0, dtype=torch.float64)
        mask = torch.ones(1, 20, dtype=torch.bool)
        target_t = torch.tensor([0.05], dtype=torch.float64)

        degree_only = FeasibleHardProjection(
            HardProjectionConfig(mode="degree_feasible", swap_rounds=0)
        )(probabilities, target, mask)
        aware = FeasibleHardProjection(
            HardProjectionConfig(
                mode="degree_clustering_feasible",
                triangle_swap_rounds=24,
                triangle_candidate_edges=32,
                swap_rounds=2,
                swap_candidate_edges=16,
            )
        )(probabilities, target, mask, target_transitivity=target_t)

        baseline_degrees = degree_only.adjacency.to(torch.long).sum(dim=-1)
        aware_degrees = aware.adjacency.to(torch.long).sum(dim=-1)
        assert torch.equal(aware_degrees, baseline_degrees)
        baseline_triangles = _triangle_count(degree_only.adjacency[0])
        wedges = float((baseline_degrees[0] * (baseline_degrees[0] - 1) / 2).sum())
        baseline_t = 0.0 if wedges == 0 else 3.0 * baseline_triangles / wedges
        assert aware.transitivity_abs_error.item() <= abs(baseline_t - target_t.item()) + 1e-12
