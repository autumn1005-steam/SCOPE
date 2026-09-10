from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

from topogenfound.scope.protocol import (
    SCOPEMechanismProtocol,
    scope_protocol_hash,
)


V249 = (
    "scope-target-only-mechanism-"
    "v2.4.9-deterministic-boundary-budget"
)

V2410 = (
    "scope-target-only-mechanism-"
    "v2.4.10-distributional-empty-stratum-noop"
)


def _v249() -> SCOPEMechanismProtocol:
    return SCOPEMechanismProtocol.from_yaml(
        Path("configs/scope_target_only_v249.yaml")
    )


def test_v2410_protocol_identity_is_registered() -> None:
    old = _v249()

    new = replace(
        old,
        protocol_version=V2410,
    )

    new._validate_frozen()

    digest = scope_protocol_hash(new)

    assert isinstance(digest, str)
    assert len(digest) == 64
    assert digest != scope_protocol_hash(old)


def test_v2410_changes_no_frozen_scientific_field_except_version() -> None:
    old = _v249()

    new = replace(
        old,
        protocol_version=V2410,
    )

    a = asdict(old)
    b = asdict(new)

    assert a.pop("protocol_version") == V249
    assert b.pop("protocol_version") == V2410

    assert a == b

    assert new.projection_tolerance == 0.002
    assert new.optimizer_steps == 1500
    assert new.generated_graphs == 64
    assert new.batch_size == 8
    assert new.learning_rate == 0.001


def test_v2410_yaml_equals_v249_except_version() -> None:
    old = _v249()

    new = SCOPEMechanismProtocol.from_yaml(
        Path("configs/scope_target_only_v2410.yaml")
    )

    a = asdict(old)
    b = asdict(new)

    assert a.pop("protocol_version") == V249
    assert b.pop("protocol_version") == V2410

    assert a == b

    assert scope_protocol_hash(new) != scope_protocol_hash(old)
