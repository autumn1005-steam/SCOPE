from __future__ import annotations

from dataclasses import fields

import pytest

from topogenfound.scope.projection import ProjectionConfig


def test_v244_exposes_distinct_total_and_stagnation_budgets():
    """
    Protocol contract for v2.4.4.

    continuation_max_attempts retains its historical meaning:
        total continuation proposal budget.

    v2.4.4 introduces a separate field for:
        consecutive rejected proposals without accepted progress.

    A field must never silently change semantics across protocol versions.
    """

    names = {
        field.name
        for field in fields(ProjectionConfig)
    }

    assert "continuation_max_attempts" in names

    assert (
        "continuation_max_rejections_without_progress"
        in names
    )

    cfg = ProjectionConfig()

    assert cfg.continuation_max_attempts == 256

    assert (
        cfg.continuation_max_rejections_without_progress
        == 256
    )


def test_v244_rejection_watchdog_requires_positive_budget():
    with pytest.raises(
        ValueError,
        match=(
            "continuation_max_rejections_without_progress "
            "must be positive"
        ),
    ):
        ProjectionConfig(
            continuation_max_rejections_without_progress=0
        )


def test_v244_total_attempt_budget_keeps_original_validation():
    with pytest.raises(
        ValueError,
        match="continuation_max_attempts must be positive",
    ):
        ProjectionConfig(
            continuation_max_attempts=0
        )
