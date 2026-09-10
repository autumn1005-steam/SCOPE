import torch

from topogenfound.scope.interventions import build_local_closure_intervention
from topogenfound.scope.local_closure import LocalClosureBatch


def test_local_closure_intervention_changes_exactly_one_active_bucket_per_row():
    control = LocalClosureBatch(
        residuals=torch.tensor([[0.0, 0.2, -0.3, 0.5], [0.1, -0.2, 0.4, 0.0]], dtype=torch.float64),
        active_mask=torch.tensor([[False, True, True, True], [False, False, True, True]]),
        target_clustering=torch.tensor([[0.0, 0.25, 0.35, 0.45], [0.0, 0.0, 0.30, 0.40]], dtype=torch.float64),
    )
    changed = build_local_closure_intervention(control)
    delta = changed.residuals - control.residuals
    assert torch.equal(changed.active_mask, control.active_mask)
    assert torch.all((delta != 0).sum(dim=1) == 1)
    assert torch.equal(torch.argmax((delta != 0).to(torch.long), dim=1), torch.tensor([1, 2]))
    assert torch.all(changed.target_clustering[changed.active_mask] >= control.target_clustering[changed.active_mask])
    assert torch.equal(changed.target_clustering[~control.active_mask], control.target_clustering[~control.active_mask])


def test_local_closure_intervention_rejects_rows_without_active_bucket():
    control = LocalClosureBatch(
        residuals=torch.zeros((1, 4)),
        active_mask=torch.zeros((1, 4), dtype=torch.bool),
        target_clustering=torch.zeros((1, 4)),
    )
    try:
        build_local_closure_intervention(control)
    except ValueError:
        pass
    else:
        raise AssertionError("inactive local-closure control must fail closed")
