import numpy as np
import pytest

from topogenfound.scope.hard_projection import (
    HardProjectionConfig,
    _degree_preserving_distributional_local_closure_redistribution,
    _distributional_local_closure_error,
    _hard_distributional_local_closure_histogram,
    _hard_local_closure_profile,
    _local_closure_error,
    _triangle_count,
)


SOURCE_EDGES = [
    (0, 1), (0, 2), (0, 3), (0, 6),
    (1, 3), (1, 4), (1, 5), (1, 6),
    (2, 5), (2, 6), (3, 6), (4, 5), (5, 6),
]
TARGET_SWAP = (0, 2, 1, 4, 2)


def _adjacency(edges=SOURCE_EDGES):
    value = np.zeros((7, 7), dtype=np.bool_)
    for left, right in edges:
        value[left, right] = value[right, left] = True
    return value


def _target_adjacency():
    value = _adjacency()
    a, b, c, d, orientation = TARGET_SWAP
    value[a, b] = value[b, a] = False
    value[c, d] = value[d, c] = False
    if orientation == 1:
        value[a, c] = value[c, a] = True
        value[b, d] = value[d, b] = True
    else:
        value[a, d] = value[d, a] = True
        value[b, c] = value[c, b] = True
    return value


def test_v242_diagnostic_schema_version_is_frozen():
    import topogenfound.scope.hard_projection as hard_projection
    assert getattr(hard_projection, "DIAGNOSTIC_SCHEMA_VERSION", None) == (
        "scope-v2.4.2-dclr-diagnostics-v2"
    )



def test_v242_config_accepts_distributional_mode():
    config = HardProjectionConfig(
        mode="degree_clustering_distributional_dclr_feasible",
        local_closure_swap_rounds=8,
        local_closure_candidate_edges=64,
    )
    assert config.mode == "degree_clustering_distributional_dclr_feasible"


def test_distributional_redistribution_improves_cdf_without_degree_or_triangle_drift():
    source = _adjacency()
    target = _target_adjacency()
    target_histogram, target_mask = _hard_distributional_local_closure_histogram(target)
    probabilities = target.astype(np.float64) * 0.9 + (~target).astype(np.float64) * 0.1
    np.fill_diagonal(probabilities, 0.0)

    before_histogram, _ = _hard_distributional_local_closure_histogram(source)
    before_error = _distributional_local_closure_error(
        before_histogram, target_histogram, target_mask
    )
    before_degree = source.sum(axis=1).copy()
    before_triangles = _triangle_count(source)

    realized, steps, after_error = _degree_preserving_distributional_local_closure_redistribution(
        source,
        probabilities,
        target_histogram=target_histogram,
        active_mask=target_mask,
        rounds=8,
        candidate_edges=64,
    )

    after_histogram, _ = _hard_distributional_local_closure_histogram(realized)
    assert steps >= 1
    assert after_error < before_error - 1e-12
    assert _distributional_local_closure_error(
        after_histogram, target_histogram, target_mask
    ) < before_error
    assert np.array_equal(realized.sum(axis=1), before_degree)
    assert _triangle_count(realized) == before_triangles
    assert np.array_equal(realized, realized.T)
    assert not np.diag(realized).any()


def test_feasible_hard_projection_distributional_mode_emits_distributional_evidence():
    import torch
    from topogenfound.scope.hard_projection import FeasibleHardProjection

    target_graph = _target_adjacency()
    degrees = torch.tensor(target_graph.sum(axis=1), dtype=torch.float64).unsqueeze(0)
    probabilities = torch.tensor(
        target_graph.astype(np.float64) * 0.82 + (~target_graph).astype(np.float64) * 0.18,
        dtype=torch.float64,
    )
    probabilities.fill_diagonal_(0.0)
    probabilities = probabilities.unsqueeze(0)
    mask = torch.ones((1, target_graph.shape[0]), dtype=torch.bool)
    histogram, active = _hard_distributional_local_closure_histogram(target_graph)
    triangles = _triangle_count(target_graph)
    wedges = float(np.sum(target_graph.sum(axis=1) * (target_graph.sum(axis=1) - 1)) / 2.0)
    transitivity = torch.tensor([0.0 if wedges == 0 else 3.0 * triangles / wedges], dtype=torch.float64)

    projector = FeasibleHardProjection(HardProjectionConfig(
        mode="degree_clustering_distributional_dclr_feasible",
        triangle_swap_rounds=8,
        triangle_candidate_edges=64,
        local_closure_swap_rounds=8,
        local_closure_candidate_edges=64,
        swap_rounds=0,
    ))
    result = projector(
        probabilities,
        degrees,
        mask,
        target_transitivity=transitivity,
        target_distributional_local_clustering=torch.tensor(histogram, dtype=torch.float64).unsqueeze(0),
        distributional_local_closure_active_mask=torch.tensor(active, dtype=torch.bool).unsqueeze(0),
    )
    assert result.mode == "degree_clustering_distributional_dclr_feasible"
    assert torch.equal(result.integer_degrees[0], degrees[0].to(torch.long))
    assert result.distributional_local_closure_error_before is not None
    assert result.distributional_local_closure_error_after is not None
    assert result.realized_distributional_local_clustering is not None
    assert result.realized_distributional_local_clustering.shape == (1, 4, 8)
    assert result.triangle_count_drift is not None
    assert result.triangle_count_drift.item() == 0


def test_distributional_projection_reports_scalar_closure_error_from_true_pre_and_post_graphs():
    import torch
    from topogenfound.scope.hard_projection import FeasibleHardProjection

    source = _adjacency()
    target = _target_adjacency()
    target_histogram, target_distributional_mask = (
        _hard_distributional_local_closure_histogram(target)
    )
    target_profile, target_scalar_mask = _hard_local_closure_profile(target)

    probabilities = torch.tensor(
        source.astype(np.float64) * 0.90 + (~source).astype(np.float64) * 0.10,
        dtype=torch.float64,
    )
    probabilities.fill_diagonal_(0.0)
    probabilities = probabilities.unsqueeze(0)
    degrees = torch.tensor(source.sum(axis=1), dtype=torch.float64).unsqueeze(0)
    node_mask = torch.ones((1, source.shape[0]), dtype=torch.bool)
    triangles = _triangle_count(source)
    wedges = float(
        np.sum(source.sum(axis=1) * (source.sum(axis=1) - 1)) / 2.0
    )
    transitivity = torch.tensor(
        [0.0 if wedges == 0 else 3.0 * triangles / wedges], dtype=torch.float64
    )

    projector = FeasibleHardProjection(HardProjectionConfig(
        mode="degree_clustering_distributional_dclr_feasible",
        triangle_swap_rounds=0,
        triangle_candidate_edges=64,
        local_closure_swap_rounds=8,
        local_closure_candidate_edges=64,
        swap_rounds=0,
    ))
    kwargs = dict(
        target_transitivity=transitivity,
        target_local_clustering=torch.tensor(
            target_profile, dtype=torch.float64
        ).unsqueeze(0),
        local_closure_active_mask=torch.tensor(
            target_scalar_mask, dtype=torch.bool
        ).unsqueeze(0),
        target_distributional_local_clustering=torch.tensor(
            target_histogram, dtype=torch.float64
        ).unsqueeze(0),
        distributional_local_closure_active_mask=torch.tensor(
            target_distributional_mask, dtype=torch.bool
        ).unsqueeze(0),
    )

    pre = projector(
        probabilities, degrees, node_mask,
        apply_local_closure_redistribution=False,
        **kwargs,
    )
    result = projector(
        probabilities, degrees, node_mask,
        apply_local_closure_redistribution=True,
        **kwargs,
    )

    pre_adjacency = pre.adjacency[0].cpu().numpy()
    post_adjacency = result.adjacency[0].cpu().numpy()
    pre_profile, _ = _hard_local_closure_profile(pre_adjacency)
    post_profile, _ = _hard_local_closure_profile(post_adjacency)
    expected_before = _local_closure_error(
        pre_profile, target_profile, target_scalar_mask
    )
    expected_after = _local_closure_error(
        post_profile, target_profile, target_scalar_mask
    )

    assert result.local_closure_swap_steps is not None
    assert result.local_closure_swap_steps.item() >= 1
    assert result.local_closure_error_before is not None
    assert result.local_closure_error_after is not None
    assert result.local_closure_error_before.item() == pytest.approx(expected_before)
    assert result.local_closure_error_after.item() == pytest.approx(expected_after)
    assert result.local_closure_error_before.item() != pytest.approx(
        result.local_closure_error_after.item()
    )


def test_distributional_expected_hard_gap_rejects_integer_degree_mismatch():
    import torch
    from topogenfound.scope.diagnostics import expected_hard_gap

    probabilities = torch.tensor(
        [[[0.0, 0.8, 0.2], [0.8, 0.0, 0.2], [0.2, 0.2, 0.0]]],
        dtype=torch.float64,
    )
    adjacency = torch.tensor(
        [[[False, True, False], [True, False, False], [False, False, False]]],
        dtype=torch.bool,
    )
    node_mask = torch.ones((1, 3), dtype=torch.bool)
    target_degrees = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float64)
    mismatched_integer_degrees = torch.tensor([[1, 0, 1]], dtype=torch.long)

    with pytest.raises(ValueError, match="integer degree budget"):
        expected_hard_gap(
            probabilities,
            adjacency,
            node_mask,
            target_degrees,
            integer_degrees=mismatched_integer_degrees,
            realization_mode="degree_clustering_distributional_dclr_feasible",
        )
