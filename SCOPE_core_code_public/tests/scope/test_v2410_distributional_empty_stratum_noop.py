from __future__ import annotations

import torch

from topogenfound.scope.interventions import (
    build_distributional_local_closure_intervention,
)
from topogenfound.scope.local_closure import (
    DistributionalLocalClosureBatch,
)


def test_distributional_intervention_allows_empty_row_as_noop() -> None:
    histogram = torch.zeros(
        (2, 4, 8),
        dtype=torch.float64,
    )

    # Row 0 has no mathematically available local-closure stratum.
    #
    # Row 1 retains the ordinary intervention semantics.
    histogram[1, 2, 4] = 0.75
    histogram[1, 2, 5] = 0.25
    histogram[1, 3, 3] = 1.0

    active = torch.tensor(
        [
            [False, False, False, False],
            [False, False, True, True],
        ],
        dtype=torch.bool,
    )

    control = DistributionalLocalClosureBatch(
        target_histogram=histogram,
        active_mask=active,
    )

    changed = build_distributional_local_closure_intervention(
        control
    )

    # Empty-support row is a legitimate no-op.
    assert torch.equal(
        changed.target_histogram[0],
        control.target_histogram[0],
    )

    # Intervention does not invent support.
    assert torch.equal(
        changed.active_mask,
        control.active_mask,
    )

    delta = (
        changed.target_histogram
        - control.target_histogram
    )

    # Ordinary supported row still receives exactly one
    # distributional intervention.
    changed_strata = (
        delta[1].abs().sum(dim=-1) > 1e-12
    ).sum()

    assert int(changed_strata) == 1

    # Probability mass is conserved per stratum.
    assert torch.allclose(
        changed.target_histogram.sum(dim=-1),
        control.target_histogram.sum(dim=-1),
        atol=1e-12,
        rtol=0.0,
    )

    assert torch.all(
        changed.target_histogram >= 0.0
    )


def test_distributional_intervention_all_empty_batch_is_identity() -> None:
    histogram = torch.zeros(
        (3, 4, 8),
        dtype=torch.float32,
    )

    active = torch.zeros(
        (3, 4),
        dtype=torch.bool,
    )

    control = DistributionalLocalClosureBatch(
        target_histogram=histogram,
        active_mask=active,
    )

    changed = build_distributional_local_closure_intervention(
        control
    )

    assert torch.equal(
        changed.target_histogram,
        control.target_histogram,
    )

    assert torch.equal(
        changed.active_mask,
        control.active_mask,
    )


def test_distributional_intervention_empty_supported_intersection_is_noop() -> None:
    histogram = torch.zeros(
        (1, 4, 8),
        dtype=torch.float64,
    )

    histogram[0, 3, 4] = 0.6
    histogram[0, 3, 5] = 0.4

    active = torch.tensor(
        [[False, False, False, True]],
        dtype=torch.bool,
    )

    supported = torch.zeros(
        (1, 4),
        dtype=torch.bool,
    )

    control = DistributionalLocalClosureBatch(
        target_histogram=histogram,
        active_mask=active,
    )

    changed = build_distributional_local_closure_intervention(
        control,
        supported_mask=supported,
    )

    assert torch.equal(
        changed.target_histogram,
        control.target_histogram,
    )

    assert torch.equal(
        changed.active_mask,
        control.active_mask,
    )
