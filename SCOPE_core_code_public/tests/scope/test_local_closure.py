import torch

from topogenfound.scope.local_closure import (
    LOCAL_CLOSURE_VERSION,
    LocalClosureControl,
    batch_local_closure_controls,
    degree_conditioned_clustering,
    degree_strata,
    local_closure_control_from_adjacency,
    soft_local_clustering,
)


def _adjacency(n: int, edges: list[tuple[int, int]]) -> torch.Tensor:
    value = torch.zeros((n, n), dtype=torch.float32)
    for left, right in edges:
        value[left, right] = 1.0
        value[right, left] = 1.0
    return value


def test_degree_strata_use_fixed_log_normalized_buckets_and_exclude_degree_below_two():
    degrees = torch.tensor([0.0, 1.0, 2.0, 3.0, 7.0, 15.0])
    bucket_ids, active = degree_strata(degrees)
    assert bucket_ids.tolist() == [-1, -1, 1, 2, 3, 3]
    assert active.tolist() == [False, True, True, True]


def test_degree_conditioned_clustering_masks_empty_buckets():
    degrees = torch.tensor([1.0, 2.0, 2.0, 7.0, 7.0])
    clustering = torch.tensor([0.0, 0.2, 0.6, 0.3, 0.5])
    mask = torch.ones(5, dtype=torch.bool)
    profile, active = degree_conditioned_clustering(clustering, degrees, mask)
    assert active.tolist() == [False, False, True, True]
    assert torch.allclose(profile, torch.tensor([0.0, 0.0, 0.4, 0.4]))


def test_control_is_finite_and_permutation_invariant():
    adjacency = _adjacency(
        7,
        [
            (0, 1), (1, 2), (2, 0),
            (2, 3), (3, 4), (4, 2),
            (2, 5), (5, 6), (6, 2),
        ],
    )
    control = local_closure_control_from_adjacency(adjacency)
    permutation = torch.tensor([4, 2, 6, 0, 5, 1, 3])
    permuted = adjacency[permutation][:, permutation]
    other = local_closure_control_from_adjacency(permuted)

    assert isinstance(control, LocalClosureControl)
    assert control.version == LOCAL_CLOSURE_VERSION
    assert torch.isfinite(control.residuals).all()
    assert torch.equal(control.active_mask, other.active_mask)
    assert torch.allclose(control.residuals, other.residuals, atol=1e-6, rtol=0.0)
    assert control.canonical_hash == other.canonical_hash


def test_soft_local_clustering_matches_hard_triangle_formula():
    triangle = _adjacency(4, [(0, 1), (1, 2), (2, 0), (2, 3)])
    probabilities = triangle.unsqueeze(0).requires_grad_(True)
    node_mask = torch.ones((1, 4), dtype=torch.bool)
    values = soft_local_clustering(probabilities, node_mask)
    expected = torch.tensor([[1.0, 1.0, 1.0 / 3.0, 0.0]])
    assert torch.allclose(values, expected, atol=1e-6, rtol=0.0)
    values.sum().backward()
    assert probabilities.grad is not None
    assert torch.isfinite(probabilities.grad).all()


def test_batch_control_rebases_residuals_around_requested_transitivity():
    control = LocalClosureControl(
        residuals=torch.tensor([0.0, 1.0, -1.0, 0.5]),
        active_mask=torch.tensor([True, True, False, True]),
        version=LOCAL_CLOSURE_VERSION,
    )
    transitivity = torch.tensor([0.25])
    batch = batch_local_closure_controls(
        [control], target_transitivity=transitivity, dtype=torch.float32, device=torch.device('cpu')
    )
    assert batch.residuals.shape == (1, 4)
    assert batch.target_clustering.shape == (1, 4)
    assert torch.equal(batch.active_mask[0], control.active_mask)
    assert torch.allclose(batch.target_clustering[0, 0], torch.tensor(0.25), atol=1e-6)
    assert batch.target_clustering[0, 1] > batch.target_clustering[0, 0]
    assert batch.target_clustering[0, 2].item() == 0.0
