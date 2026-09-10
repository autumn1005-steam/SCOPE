import torch

from topogenfound.scope.local_closure import (
    DISTRIBUTIONAL_LOCAL_CLOSURE_VERSION,
    DistributionalLocalClosureControl,
    batch_distributional_local_closure_controls,
    cdf_distance,
    degree_conditioned_clustering,
    distributional_local_closure_control_from_adjacency,
    soft_degree_conditioned_clustering_histogram,
)


def _adjacency(n: int, edges: list[tuple[int, int]]) -> torch.Tensor:
    value = torch.zeros((n, n), dtype=torch.float32)
    for left, right in edges:
        value[left, right] = 1.0
        value[right, left] = 1.0
    return value


def test_distributional_loss_detects_equal_mean_different_shape():
    degrees = torch.full((4,), 3.0)
    mask = torch.ones(4, dtype=torch.bool)
    concentrated = torch.tensor([0.5, 0.5, 0.5, 0.5], requires_grad=True)
    polarized = torch.tensor([0.0, 0.0, 1.0, 1.0])

    mean_left, active_left = degree_conditioned_clustering(concentrated, degrees, mask)
    mean_right, active_right = degree_conditioned_clustering(polarized, degrees, mask)
    assert torch.equal(active_left, active_right)
    assert torch.allclose(mean_left, mean_right, atol=1e-7, rtol=0.0)

    hist_left, active_hist_left = soft_degree_conditioned_clustering_histogram(
        concentrated, degrees, mask
    )
    hist_right, active_hist_right = soft_degree_conditioned_clustering_histogram(
        polarized, degrees, mask
    )
    assert torch.equal(active_hist_left, active_hist_right)
    distance = cdf_distance(hist_left, hist_right, active_hist_left)
    assert float(distance.detach()) > 0.10
    distance.backward()
    assert concentrated.grad is not None
    assert torch.isfinite(concentrated.grad).all()
    assert float(concentrated.grad.abs().sum()) > 0.0


def test_distributional_control_is_permutation_invariant_and_normalized():
    adjacency = _adjacency(
        8,
        [
            (0, 1), (1, 2), (2, 0),
            (2, 3), (3, 4), (4, 2),
            (4, 5), (5, 6), (6, 4),
            (4, 7), (6, 7),
        ],
    )
    control = distributional_local_closure_control_from_adjacency(adjacency)
    permutation = torch.tensor([6, 2, 7, 0, 4, 1, 5, 3])
    other = distributional_local_closure_control_from_adjacency(
        adjacency[permutation][:, permutation]
    )

    assert isinstance(control, DistributionalLocalClosureControl)
    assert control.version == DISTRIBUTIONAL_LOCAL_CLOSURE_VERSION
    assert control.histogram.shape == (4, 8)
    assert torch.equal(control.active_mask, other.active_mask)
    assert torch.allclose(control.histogram, other.histogram, atol=1e-7, rtol=0.0)
    assert control.canonical_hash == other.canonical_hash
    for row in range(4):
        if bool(control.active_mask[row]):
            assert torch.allclose(control.histogram[row].sum(), torch.tensor(1.0), atol=1e-7)
        else:
            assert torch.count_nonzero(control.histogram[row]).item() == 0


def test_batch_distributional_controls_preserve_targets_exactly():
    adjacency = _adjacency(
        6,
        [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2), (4, 5)],
    )
    control = distributional_local_closure_control_from_adjacency(adjacency)
    batch = batch_distributional_local_closure_controls(
        [control, control], dtype=torch.float32, device=torch.device("cpu")
    )
    assert batch.target_histogram.shape == (2, 4, 8)
    assert batch.active_mask.shape == (2, 4)
    assert torch.equal(batch.active_mask[0], control.active_mask)
    assert torch.allclose(batch.target_histogram[0], control.histogram)
    assert torch.allclose(batch.target_histogram[1], control.histogram)
