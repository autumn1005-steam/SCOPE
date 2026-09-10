from __future__ import annotations

import pytest
import torch

from topogenfound.scope.decoder import SCOPEConfig, SCOPEDecoder
from topogenfound.scope.hard_projection import HardProjectionConfig
from topogenfound.scope.projection import ProjectionConfig


def _plan(batch: int, density: float = 0.45) -> torch.Tensor:
    row = torch.tensor(
        [
            0.0,
            density,
            -0.18,
            -0.09,
            0.0,
            0.09,
            0.18,
            0.12,
            0.20,
            0.31,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.92,
            0.74,
            0.58,
            0.43,
            0.31,
        ],
        dtype=torch.float64,
    )
    return row.repeat(batch, 1)


def _decoder(seed: int = 42) -> SCOPEDecoder:
    torch.manual_seed(seed)
    return SCOPEDecoder(
        SCOPEConfig(
            max_nodes=6,
            node_noise_dim=5,
            context_dim=12,
            node_hidden_dim=10,
            pair_hidden_dim=16,
            projection=ProjectionConfig(iterations=64, damping=0.5, tolerance=2e-3),
        )
    ).double()


def _fixture():
    generator = torch.Generator().manual_seed(73)
    plan = _plan(2)
    residual = torch.randn(2, 8, generator=generator, dtype=torch.float64) * 0.2
    counts = torch.tensor([6, 4])
    noise = torch.randn(2, 6, 5, generator=generator, dtype=torch.float64)
    return plan, residual, counts, noise


def test_scope_is_exchangeable_strict_and_condition_sensitive() -> None:
    decoder = _decoder()
    plan, residual, counts, noise = _fixture()
    output = decoder(plan, residual, counts, noise)
    permutation = torch.tensor([3, 0, 5, 1, 4, 2])
    changed = decoder(plan[:1], residual[:1], counts[:1], noise[:1, permutation])

    assert output.hard_projection.mode == "degree_clustering_feasible"
    assert torch.equal(
        output.hard_adjacency.to(torch.long).sum(dim=-1),
        output.hard_projection.integer_degrees,
    )
    assert output.hard_projection.max_integer_degree_error.max().item() <= 1.0
    assert output.budget_shape_retention.shape == (2,)
    assert torch.all((0.0 < output.budget_shape_retention) & (output.budget_shape_retention <= 1.0))
    assert torch.all(output.budget_fractional_graphical_slack >= -1e-8)
    assert torch.all(output.budget_reference_edge_margin >= 1e-5)
    assert torch.equal(
        changed.hard_adjacency,
        output.hard_adjacency[:1, permutation][:, :, permutation],
    )
    assert torch.allclose(output.probabilities, output.probabilities.transpose(1, 2))
    assert torch.count_nonzero(torch.diagonal(output.hard_adjacency, dim1=1, dim2=2)) == 0

    denser = plan.clone()
    denser[:, 1] = 0.70
    dense_output = decoder(denser, residual, counts, noise)
    assert dense_output.hard_adjacency.sum() > output.hard_adjacency.sum()


def test_scope_padding_is_invariant() -> None:
    decoder = _decoder()
    plan, residual, _, noise = _fixture()
    padded = decoder(plan[:1], residual[:1], torch.tensor([4]), noise[:1])
    compact = decoder(plan[:1], residual[:1], torch.tensor([4]), noise[:1, :4])
    assert torch.allclose(padded.probabilities[:, :4, :4], compact.probabilities)
    assert torch.count_nonzero(padded.probabilities[:, 4:]) == 0
    assert torch.count_nonzero(padded.probabilities[:, :, 4:]) == 0


def test_scope_is_deterministically_initialized() -> None:
    left = _decoder(seed=19)
    right = _decoder(seed=19)
    assert left.state_dict().keys() == right.state_dict().keys()
    for name, value in left.state_dict().items():
        assert torch.equal(value, right.state_dict()[name]), name


def test_scope_residual_changes_non_density_affinity() -> None:
    decoder = _decoder()
    plan, residual, counts, noise = _fixture()
    baseline = decoder(plan[:1], residual[:1], counts[:1], noise[:1])
    changed_residual = residual[:1].clone()
    changed_residual[:, 2] += 1.5
    changed = decoder(plan[:1], changed_residual, counts[:1], noise[:1])
    assert not torch.allclose(changed.raw_logits, baseline.raw_logits)
    assert not torch.allclose(changed.probabilities, baseline.probabilities)
    assert torch.allclose(
        changed.target_degrees.sum(dim=1), baseline.target_degrees.sum(dim=1), atol=1e-8
    )


def test_scope_has_no_persistent_node_or_legacy_parameters() -> None:
    decoder = _decoder()
    names = tuple(name for name, _ in decoder.named_parameters())
    assert names
    assert all("node_embedding" not in name and "position" not in name for name in names)
    with pytest.raises(RuntimeError):
        decoder.load_state_dict({"decoder.edge_bias": torch.zeros(1)}, strict=True)


def test_scope_straight_through_path_has_finite_gradient() -> None:
    decoder = _decoder()
    plan, residual, counts, noise = _fixture()
    residual = residual.requires_grad_(True)
    output = decoder(plan, residual, counts, noise)
    weights = torch.arange(36, dtype=torch.float64).reshape(1, 6, 6)
    loss = (output.straight_through_adjacency * weights).sum()
    loss.backward()
    assert residual.grad is not None
    assert torch.isfinite(residual.grad).all()
    assert torch.count_nonzero(residual.grad).item() > 0


def test_scope_threshold_realization_is_retained_as_explicit_ablation() -> None:
    torch.manual_seed(42)
    decoder = SCOPEDecoder(
        SCOPEConfig(
            max_nodes=6,
            node_noise_dim=5,
            context_dim=12,
            node_hidden_dim=10,
            pair_hidden_dim=16,
            projection=ProjectionConfig(iterations=64, damping=0.5, tolerance=2e-3),
            hard_projection=HardProjectionConfig(mode="threshold"),
        )
    ).double()
    plan, residual, counts, noise = _fixture()
    output = decoder(plan, residual, counts, noise)
    pair_mask = output.node_mask[:, :, None] & output.node_mask[:, None, :]
    diagonal = torch.eye(output.node_mask.shape[1], dtype=torch.bool)[None]
    expected = (output.probabilities >= 0.5) & pair_mask & ~diagonal
    assert output.hard_projection.mode == "threshold"
    assert torch.equal(output.hard_adjacency, expected)


@pytest.mark.parametrize(
    "plan_shape,residual_shape,count,noise_shape",
    [
        ((1, 20), (1, 8), [4], (1, 4, 5)),
        ((1, 21), (1, 7), [4], (1, 4, 5)),
        ((1, 21), (1, 8), [1], (1, 4, 5)),
        ((1, 21), (1, 8), [7], (1, 6, 5)),
        ((1, 21), (1, 8), [4], (1, 4, 4)),
    ],
)
def test_scope_rejects_invalid_shapes(plan_shape, residual_shape, count, noise_shape) -> None:
    decoder = _decoder()
    with pytest.raises(ValueError):
        decoder(
            torch.zeros(*plan_shape, dtype=torch.float64),
            torch.zeros(*residual_shape, dtype=torch.float64),
            torch.tensor(count),
            torch.zeros(*noise_shape, dtype=torch.float64),
        )


def test_scope_v23_derives_hard_transitivity_target_from_plan() -> None:
    decoder = _decoder()
    plan, residual, counts, noise = _fixture()
    plan = plan[:1].clone()
    residual = residual[:1]
    counts = counts[:1]
    noise = noise[:1]
    plan[:, 1] = 0.20
    plan[:, 12] = 0.0  # logit(transitivity) - logit(density) == 0

    output = decoder(plan, residual, counts, noise)

    assert output.hard_projection.mode == "degree_clustering_feasible"
    assert torch.allclose(
        output.hard_projection.target_transitivity,
        torch.tensor([0.20], dtype=torch.float64),
        atol=1e-10,
        rtol=0.0,
    )
    assert torch.equal(
        output.hard_adjacency.to(torch.long).sum(dim=-1),
        output.hard_projection.integer_degrees,
    )


def test_scope_v24_threads_local_closure_control_into_hard_projection() -> None:
    from topogenfound.scope.local_closure import LocalClosureBatch

    torch.manual_seed(42)
    decoder = SCOPEDecoder(
        SCOPEConfig(
            max_nodes=6,
            node_noise_dim=5,
            context_dim=12,
            node_hidden_dim=10,
            pair_hidden_dim=16,
            projection=ProjectionConfig(iterations=64, damping=0.5, tolerance=2e-3),
            hard_projection=HardProjectionConfig(
                mode="degree_clustering_dclr_feasible",
                local_closure_swap_rounds=0,
            ),
        )
    ).double()
    plan, residual, counts, noise = _fixture()
    transitivity = torch.tensor([0.45, 0.45], dtype=torch.float64)
    control = LocalClosureBatch(
        residuals=torch.zeros((2, 4), dtype=torch.float64),
        active_mask=torch.tensor([[False, False, True, True], [False, False, True, True]]),
        target_clustering=transitivity[:, None].expand(-1, 4).clone(),
    )
    output = decoder(plan, residual, counts, noise, local_closure=control)
    assert output.hard_projection.mode == "degree_clustering_dclr_feasible"
    assert torch.all(output.local_closure_active_mask <= control.active_mask)
    assert torch.allclose(output.local_closure_target, control.target_clustering)
    assert output.hard_projection.local_closure_error_before is not None
    assert output.hard_projection.local_closure_error_after is not None
    assert output.hard_projection.triangle_count_drift is not None
    assert torch.count_nonzero(output.hard_projection.triangle_count_drift).item() == 0


def test_v242_distributional_control_plumbs_targets_and_is_exchangeable() -> None:
    from topogenfound.scope.local_closure import DistributionalLocalClosureBatch

    decoder = _decoder(seed=91)
    plan, residual, counts, noise = _fixture()
    histogram = torch.zeros((2, 4, 8), dtype=torch.float64)
    histogram[:, 3, 4] = 0.70
    histogram[:, 3, 5] = 0.30
    active = torch.zeros((2, 4), dtype=torch.bool)
    active[:, 3] = True
    control = DistributionalLocalClosureBatch(histogram, active)
    output = decoder(
        plan, residual, counts, noise,
        distributional_closure=control,
        apply_local_closure_redistribution=False,
    )
    assert output.distributional_closure_active_mask is not None
    assert torch.equal(
        output.distributional_closure_active_mask & active,
        output.distributional_closure_active_mask,
    )
    assert bool(output.distributional_closure_active_mask[0, 3])
    assert torch.allclose(output.distributional_closure_target, histogram)

    permutation = torch.tensor([3, 0, 5, 1, 4, 2])
    changed = decoder(
        plan[:1], residual[:1], counts[:1], noise[:1, permutation],
        distributional_closure=DistributionalLocalClosureBatch(histogram[:1], active[:1]),
        apply_local_closure_redistribution=False,
    )
    assert torch.allclose(
        changed.probabilities,
        output.probabilities[:1, permutation][:, :, permutation],
        atol=1e-8,
        rtol=0.0,
    )
