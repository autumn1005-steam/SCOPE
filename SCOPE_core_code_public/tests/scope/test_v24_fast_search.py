import time
import numpy as np

from topogenfound.scope.hard_projection import (
    _apply_double_edge_swap,
    _degree_preserving_local_closure_redistribution,
    _fast_swap_local_profile_delta,
    _hard_local_closure_profile,
    _local_candidate_edges,
    _profile_from_triangle_participation,
    _triangle_count,
    _triangle_participation,
    _vectorized_local_swap_candidates,
)


def _random_graph(n: int, p: float, seed: int):
    rng = np.random.default_rng(seed)
    adjacency = np.triu(rng.random((n, n)) < p, 1)
    adjacency = np.asarray(adjacency | adjacency.T, dtype=np.bool_)
    probabilities = rng.random((n, n))
    probabilities = (probabilities + probabilities.T) / 2.0
    np.fill_diagonal(probabilities, 0.0)
    return adjacency, probabilities


def test_fast_profile_delta_matches_exact_recomputation_for_valid_swaps():
    adjacency, probabilities = _random_graph(18, 0.22, 91)
    degrees = adjacency.sum(axis=1).astype(np.int64)
    participation = _triangle_participation(adjacency)
    profile, _ = _profile_from_triangle_participation(participation, degrees)
    edges = _local_candidate_edges(adjacency, probabilities, candidate_edges=32)
    candidates = _vectorized_local_swap_candidates(adjacency, probabilities, edges)

    checked = 0
    for orientation, values in enumerate(candidates, start=1):
        a, b, c, d, valid, triangle_delta, _ = values
        for idx in np.where(valid)[0][:25]:
            delta_profile, delta_sum = _fast_swap_local_profile_delta(
                adjacency,
                degrees,
                int(a[idx]), int(b[idx]), int(c[idx]), int(d[idx]), orientation,
            )
            changed = adjacency.copy()
            _apply_double_edge_swap(
                changed,
                int(a[idx]), int(b[idx]), int(c[idx]), int(d[idx]), orientation,
            )
            changed_participation = _triangle_participation(changed)
            exact_profile, _ = _profile_from_triangle_participation(
                changed_participation, degrees
            )
            assert np.allclose(profile + delta_profile, exact_profile, atol=1e-12, rtol=0.0)
            assert delta_sum == int(3 * int(triangle_delta[idx]))
            checked += 1
    assert checked > 0


def test_vectorized_triangle_delta_matches_exact_applied_graphs():
    adjacency, probabilities = _random_graph(20, 0.20, 113)
    edges = _local_candidate_edges(adjacency, probabilities, candidate_edges=32)
    baseline_triangles = _triangle_count(adjacency)
    candidates = _vectorized_local_swap_candidates(adjacency, probabilities, edges)

    checked = 0
    for orientation, values in enumerate(candidates, start=1):
        a, b, c, d, valid, triangle_delta, _ = values
        for idx in np.where(valid)[0][:30]:
            changed = adjacency.copy()
            _apply_double_edge_swap(
                changed,
                int(a[idx]), int(b[idx]), int(c[idx]), int(d[idx]), orientation,
            )
            assert _triangle_count(changed) - baseline_triangles == int(triangle_delta[idx])
            checked += 1
    assert checked > 0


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


def _adjacency(edges):
    value = np.zeros((7, 7), dtype=np.bool_)
    for left, right in edges:
        value[left, right] = value[right, left] = True
    return value


def test_fast_compound_path_retains_exact_known_solution():
    source = _adjacency(COMPOUND_EDGES)
    target = _adjacency(COMPOUND_TARGET_EDGES)
    target_profile, target_mask = _hard_local_closure_profile(target)
    probabilities = target.astype(np.float64) * 0.9 + (~target).astype(np.float64) * 0.1
    np.fill_diagonal(probabilities, 0.0)

    realized, steps, error = _degree_preserving_local_closure_redistribution(
        source,
        probabilities,
        target_local_clustering=target_profile,
        active_mask=target_mask,
        rounds=2,
        candidate_edges=64,
    )
    assert steps == 2
    assert error == 0.0
    assert np.array_equal(realized, target)


def test_fast_compound_search_has_bounded_runtime_on_moderate_graph():
    # A loose regression guard: the pre-hotfix compound enumerator took >120s
    # on this scale because it repeatedly materialized O(n) incidence vectors.
    adjacency, probabilities = _random_graph(30, 0.15, 207)
    profile, mask = _hard_local_closure_profile(adjacency)
    target = np.clip(profile + np.array([0.08, -0.06, 0.04, -0.03]), 0.0, 1.0)
    start = time.perf_counter()
    _degree_preserving_local_closure_redistribution(
        adjacency,
        probabilities,
        target_local_clustering=target,
        active_mask=mask,
        rounds=2,
        candidate_edges=64,
    )
    elapsed = time.perf_counter() - start
    assert elapsed < 12.0
