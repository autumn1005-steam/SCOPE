from __future__ import annotations

import pytest

from topogenfound.scope.runner import (
    _TARGET_COUNT_REPAIRS,
    _TARGET_COUNTS,
    _effective_target_count_and_manifest,
)


V2411_EXISTING_PANEL = {
    "AIDS": (
        2000,
        "004322909e2cb0021d64db674e6a3128412442c4430fb46a59e3ae429f738d60",
    ),
    "MSRC_21C": (
        209,
        "e6cf3e73b1f0ddc9b72de362061fef78d5e8daad8c09df8570def3372349a446",
    ),
    "PTC_FR": (
        351,
        "004322909e2cb0021d64db674e6a3128412442c4430fb46a59e3ae429f738d60",
    ),
}


PREREGISTERED_UNSEEN_PANEL = {
    "DD": (
        1178,
        "2e4ef5706e09fdb358ae3c746630802fdd3059f4dda23ef7f4bb3b4d4e246903",
    ),
    "DHFR": (
        756,
        "29e24ce190f8699661f1496b9e64937fedefeb0378f6cfb2d4a005f7b51205d4",
    ),
}


@pytest.mark.parametrize(
    ("target", "expected_count", "expected_manifest_hash"),
    [
        (
            target,
            count,
            manifest_hash,
        )
        for target, (
            count,
            manifest_hash,
        ) in PREREGISTERED_UNSEEN_PANEL.items()
    ],
)
def test_preregistered_unseen_target_has_frozen_effective_semantics(
    target: str,
    expected_count: int,
    expected_manifest_hash: str,
) -> None:
    count, manifest_hash = (
        _effective_target_count_and_manifest(target)
    )

    assert count == expected_count
    assert manifest_hash == expected_manifest_hash


def test_v2413_preserves_v2411_existing_panel_exactly() -> None:
    assert _TARGET_COUNTS == {
        "AIDS": 2000,
        "MSRC_21C": 563,
        "PTC_FR": 351,
    }

    assert _TARGET_COUNT_REPAIRS == {
        "MSRC_21C": 209,
    }

    for target, (
        expected_count,
        expected_manifest_hash,
    ) in V2411_EXISTING_PANEL.items():
        count, manifest_hash = (
            _effective_target_count_and_manifest(target)
        )

        assert count == expected_count
        assert manifest_hash == expected_manifest_hash


def test_unknown_target_remains_fail_closed() -> None:
    with pytest.raises(
        ValueError,
        match="target is outside the frozen SCOPE panel",
    ):
        _effective_target_count_and_manifest(
            "NOT_A_PREREGISTERED_TARGET"
        )
