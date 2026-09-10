from __future__ import annotations

import torch

from topogenfound.scope.interventions import build_training_interventions


def _plans() -> torch.Tensor:
    plan = torch.zeros(3, 21)
    plan[:, 1] = torch.tensor([0.03, 0.25, 0.90])
    plan[:, 2:7] = torch.tensor(
        [
            [-0.12, -0.06, 0.00, 0.05, 0.11],
            [-0.20, -0.10, 0.00, 0.10, 0.20],
            [-0.08, -0.04, 0.00, 0.04, 0.08],
        ]
    )
    return plan


def test_training_interventions_are_paired_valid_and_nonmutating() -> None:
    plan = _plans()
    residual = torch.zeros(3, 8)
    original_plan = plan.clone()
    original_residual = residual.clone()

    pairs = build_training_interventions(plan, residual)

    assert torch.equal(plan, original_plan)
    assert torch.equal(residual, original_residual)
    assert torch.all(pairs.density_low[:, 1] < pairs.density_high[:, 1])
    assert torch.all((pairs.density_low[:, 1] >= 0.0) & (pairs.density_high[:, 1] <= 1.0))
    assert torch.equal(pairs.density_low[:, 2:], plan[:, 2:])
    assert torch.equal(pairs.density_high[:, 2:], plan[:, 2:])

    changed_q = pairs.degree_changed[:, 2:7]
    assert torch.all(changed_q[:, 1:] >= changed_q[:, :-1])
    assert torch.equal(pairs.degree_changed[:, 1], plan[:, 1])
    assert not torch.equal(changed_q, plan[:, 2:7])

    assert torch.equal(pairs.residual_changed[:, 1:], residual[:, 1:])
    assert torch.allclose(pairs.residual_changed[:, 0], residual[:, 0] + 0.75)
