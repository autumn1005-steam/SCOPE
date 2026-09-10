from __future__ import annotations

import pytest
import torch

from topogenfound.scope.diagnostics import expected_hard_gap, summarize_expected_hard_gap


def test_expected_hard_gap_separates_projection_from_strict_realization() -> None:
    probabilities = torch.tensor(
        [[[0.0, 0.49, 0.51], [0.49, 0.0, 0.80], [0.51, 0.80, 0.0]]],
        dtype=torch.float64,
    )
    node_mask = torch.ones(1, 3, dtype=torch.bool)
    adjacency = probabilities >= 0.5
    target_degrees = probabilities.sum(dim=-1).clone()

    gap = expected_hard_gap(
        probabilities, adjacency, node_mask, target_degrees,
        threshold_margin=0.02,
    )
    summary = summarize_expected_hard_gap(gap)

    assert gap.expected_degree_mae.item() == pytest.approx(0.0, abs=1e-12)
    assert gap.hard_degree_mae.item() == pytest.approx((0.0 + 0.29 + 0.69) / 3.0)
    assert gap.expected_edge_abs_error.item() == pytest.approx(0.0, abs=1e-12)
    assert gap.hard_edge_abs_error.item() == pytest.approx(0.20)
    assert gap.near_threshold_ratio.item() == pytest.approx(2.0 / 3.0)
    assert summary["mean_hard_degree_mae"] > summary["mean_expected_degree_mae"]
    assert summary["max_hard_edge_abs_error"] == pytest.approx(0.20)


def test_expected_hard_gap_rejects_non_strict_adjacency() -> None:
    probabilities = torch.tensor(
        [[[0.0, 0.8], [0.8, 0.0]]], dtype=torch.float32,
    )
    mask = torch.ones(1, 2, dtype=torch.bool)
    wrong = torch.zeros(1, 2, 2, dtype=torch.bool)
    target = probabilities.sum(dim=-1)
    with pytest.raises(ValueError, match="strict"):
        expected_hard_gap(probabilities, wrong, mask, target)


def test_expected_hard_gap_accepts_degree_feasible_realization_and_exposes_integer_gap() -> None:
    probabilities = torch.tensor(
        [[[0.0, 0.20, 0.40], [0.20, 0.0, 0.40], [0.40, 0.40, 0.0]]],
        dtype=torch.float64,
    )
    mask = torch.ones(1, 3, dtype=torch.bool)
    target = probabilities.sum(dim=-1)
    adjacency = torch.tensor(
        [[[False, True, False], [True, False, False], [False, False, False]]]
    )
    integer = adjacency.to(torch.long).sum(dim=-1)

    gap = expected_hard_gap(
        probabilities,
        adjacency,
        mask,
        target,
        integer_degrees=integer,
        realization_mode="degree_feasible",
    )

    assert gap.expected_degree_mae.item() == pytest.approx(0.0, abs=1e-12)
    assert gap.hard_vs_integer_degree_mae.item() == pytest.approx(0.0, abs=1e-12)
    assert gap.integer_degree_mae.item() == gap.hard_degree_mae.item()
    assert gap.hard_vs_integer_edge_abs_gap.item() == pytest.approx(0.0, abs=1e-12)


def test_expected_hard_gap_accepts_v24_dclr_realization_mode() -> None:
    probabilities = torch.tensor(
        [[[0.0, 0.20, 0.40], [0.20, 0.0, 0.40], [0.40, 0.40, 0.0]]],
        dtype=torch.float64,
    )
    mask = torch.ones(1, 3, dtype=torch.bool)
    target = probabilities.sum(dim=-1)
    adjacency = torch.tensor(
        [[[False, True, False], [True, False, False], [False, False, False]]]
    )
    integer = adjacency.to(torch.long).sum(dim=-1)

    gap = expected_hard_gap(
        probabilities,
        adjacency,
        mask,
        target,
        integer_degrees=integer,
        realization_mode="degree_clustering_dclr_feasible",
    )

    assert gap.hard_vs_integer_degree_mae.item() == pytest.approx(0.0, abs=1e-12)
