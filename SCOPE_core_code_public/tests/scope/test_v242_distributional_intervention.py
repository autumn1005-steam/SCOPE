import torch

from topogenfound.scope.interventions import build_distributional_local_closure_intervention
from topogenfound.scope.local_closure import DistributionalLocalClosureBatch


def test_distributional_intervention_moves_mass_in_one_active_stratum_and_preserves_sum():
    hist = torch.zeros((2, 4, 8), dtype=torch.float64)
    hist[0, 2, 4] = 0.75
    hist[0, 2, 5] = 0.25
    hist[0, 3, 3] = 1.0
    hist[1, 3, 4] = 0.60
    hist[1, 3, 5] = 0.40
    active = torch.tensor(
        [[False, False, True, True], [False, False, False, True]],
        dtype=torch.bool,
    )
    control = DistributionalLocalClosureBatch(hist, active)
    changed = build_distributional_local_closure_intervention(control)

    delta = changed.target_histogram - control.target_histogram
    assert torch.equal(changed.active_mask, active)
    assert torch.allclose(changed.target_histogram.sum(dim=-1), control.target_histogram.sum(dim=-1))
    assert torch.all(changed.target_histogram >= 0.0)
    changed_strata = (delta.abs().sum(dim=-1) > 1e-12).sum(dim=1)
    assert torch.equal(changed_strata, torch.tensor([1, 1]))
    assert torch.all(delta.sum(dim=-1).abs() < 1e-12)
