import numpy as np
import torch

from topogenfound.scope.hard_projection import (
    HardProjectionConfig,
    _degree_preserving_local_closure_redistribution,
    _hard_local_closure_profile,
    _triangle_count,
)


EDGES = [
    (0, 1), (0, 2), (0, 3), (0, 6),
    (1, 3), (1, 4), (1, 5), (1, 6),
    (2, 5), (2, 6), (3, 6), (4, 5), (5, 6),
]
TARGET_SWAP = (0, 2, 1, 4, 2)


def _adjacency(edges=EDGES):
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


def test_v24_config_accepts_dclr_mode_and_rejects_negative_local_rounds():
    config = HardProjectionConfig(
        mode="degree_clustering_dclr_feasible",
        local_closure_swap_rounds=8,
        local_closure_candidate_edges=32,
    )
    assert config.mode == "degree_clustering_dclr_feasible"
    try:
        HardProjectionConfig(mode="degree_clustering_dclr_feasible", local_closure_swap_rounds=-1)
    except ValueError:
        pass
    else:
        raise AssertionError("negative local-closure rounds must fail")


def test_triangle_neutral_redistribution_improves_profile_without_degree_or_triangle_drift():
    source = _adjacency()
    target = _target_adjacency()
    target_profile, target_mask = _hard_local_closure_profile(target)
    probabilities = target.astype(np.float64) * 0.9 + (~target).astype(np.float64) * 0.1
    np.fill_diagonal(probabilities, 0.0)

    before_degree = source.sum(axis=1).copy()
    before_triangles = _triangle_count(source)
    before_profile, _ = _hard_local_closure_profile(source)
    before_error = np.mean(np.abs(before_profile[target_mask] - target_profile[target_mask]))

    realized, steps, after_error = _degree_preserving_local_closure_redistribution(
        source,
        probabilities,
        target_local_clustering=target_profile,
        active_mask=target_mask,
        rounds=8,
        candidate_edges=64,
    )

    after_profile, _ = _hard_local_closure_profile(realized)
    assert steps >= 1
    assert after_error < before_error - 1e-12
    assert np.mean(np.abs(after_profile[target_mask] - target_profile[target_mask])) < before_error
    assert np.array_equal(realized.sum(axis=1), before_degree)
    assert _triangle_count(realized) == before_triangles
    assert np.array_equal(realized, realized.T)
    assert not np.diag(realized).any()


def test_triangle_neutral_redistribution_is_deterministic():
    source = _adjacency()
    target_profile, target_mask = _hard_local_closure_profile(_target_adjacency())
    probabilities = np.full((7, 7), 0.5, dtype=np.float64)
    np.fill_diagonal(probabilities, 0.0)

    left = _degree_preserving_local_closure_redistribution(
        source, probabilities,
        target_local_clustering=target_profile,
        active_mask=target_mask,
        rounds=8, candidate_edges=64,
    )[0]
    right = _degree_preserving_local_closure_redistribution(
        source, probabilities,
        target_local_clustering=target_profile,
        active_mask=target_mask,
        rounds=8, candidate_edges=64,
    )[0]
    assert np.array_equal(left, right)

COMPOUND_EDGES = [
    (0, 3), (0, 5), (0, 6),
    (1, 4), (1, 5),
    (2, 4), (2, 5),
    (3, 5),
    (4, 6),
]
COMPOUND_TARGET_EDGES = [
    (0, 2), (0, 5), (0, 6),
    (1, 3), (1, 5),
    (2, 4),
    (3, 5),
    (4, 5), (4, 6),
]


def test_compound_fallback_crosses_neutral_plateau_without_degree_or_triangle_drift():
    source = _adjacency(COMPOUND_EDGES)
    target = _adjacency(COMPOUND_TARGET_EDGES)
    target_profile, target_mask = _hard_local_closure_profile(target)
    probabilities = target.astype(np.float64) * 0.9 + (~target).astype(np.float64) * 0.1
    np.fill_diagonal(probabilities, 0.0)

    before_profile, _ = _hard_local_closure_profile(source)
    before_error = np.mean(np.abs(before_profile[target_mask] - target_profile[target_mask]))
    before_degree = source.sum(axis=1).copy()
    before_triangles = _triangle_count(source)

    realized, steps, after_error = _degree_preserving_local_closure_redistribution(
        source,
        probabilities,
        target_local_clustering=target_profile,
        active_mask=target_mask,
        rounds=2,
        candidate_edges=64,
    )

    assert steps == 2
    assert after_error < before_error - 1e-12
    assert np.array_equal(realized.sum(axis=1), before_degree)
    assert _triangle_count(realized) == before_triangles
    assert np.array_equal(realized, realized.T)
    assert not np.diag(realized).any()
