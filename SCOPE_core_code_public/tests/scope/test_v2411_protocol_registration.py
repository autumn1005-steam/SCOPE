from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

from topogenfound.scope.protocol import (
    SCOPEMechanismProtocol,
    scope_protocol_hash,
)


V2410 = (
    "scope-target-only-mechanism-"
    "v2.4.10-distributional-empty-stratum-noop"
)

V2411 = (
    "scope-target-only-mechanism-"
    "v2.4.11-degree-boundary-identifiability-noop"
)


def _v2410() -> SCOPEMechanismProtocol:
    return SCOPEMechanismProtocol.from_yaml(
        Path(
            "configs/"
            "scope_target_only_v2410.yaml"
        )
    )


def test_v2411_protocol_identity_is_registered() -> None:
    old = _v2410()

    new = replace(
        old,
        protocol_version=V2411,
    )

    new._validate_frozen()

    digest = scope_protocol_hash(new)

    assert isinstance(digest, str)
    assert len(digest) == 64
    assert digest != scope_protocol_hash(old)


def test_v2411_changes_no_frozen_field_except_version() -> None:
    old = _v2410()

    new = replace(
        old,
        protocol_version=V2411,
    )

    a = asdict(old)
    b = asdict(new)

    assert a.pop("protocol_version") == V2410
    assert b.pop("protocol_version") == V2411

    assert a == b

    assert new.projection_tolerance == 0.002
    assert new.optimizer_steps == 1500
    assert new.generated_graphs == 64
    assert new.batch_size == 8
    assert new.learning_rate == 0.001


def test_v2411_yaml_equals_v2410_except_version() -> None:
    old = _v2410()

    new = SCOPEMechanismProtocol.from_yaml(
        Path(
            "configs/"
            "scope_target_only_v2411.yaml"
        )
    )

    a = asdict(old)
    b = asdict(new)

    assert a.pop("protocol_version") == V2410
    assert b.pop("protocol_version") == V2411

    assert a == b

    assert (
        scope_protocol_hash(new)
        != scope_protocol_hash(old)
    )
