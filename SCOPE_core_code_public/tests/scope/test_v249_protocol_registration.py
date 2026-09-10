from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

from topogenfound.scope.protocol import (
    SCOPEMechanismProtocol,
    scope_protocol_hash,
)


V248 = (
    "scope-target-only-mechanism-"
    "v2.4.8-stall-boundary-hessian-rescue"
)

V249 = (
    "scope-target-only-mechanism-"
    "v2.4.9-deterministic-boundary-budget"
)


def _v248() -> SCOPEMechanismProtocol:
    return SCOPEMechanismProtocol.from_yaml(
        Path("configs/scope_target_only_v248.yaml")
    )


def test_v249_protocol_identity_is_registered() -> None:
    old = _v248()

    new = replace(
        old,
        protocol_version=V249,
    )

    # Must not be rejected as an unsupported protocol.
    new._validate_frozen()

    digest = scope_protocol_hash(new)

    assert isinstance(digest, str)
    assert len(digest) == 64

    # Version identity must produce a distinct frozen digest.
    assert digest != scope_protocol_hash(old)


def test_v249_changes_no_frozen_scientific_field_except_version() -> None:
    old = _v248()
    new = replace(
        old,
        protocol_version=V249,
    )

    old_payload = asdict(old)
    new_payload = asdict(new)

    assert old_payload.pop("protocol_version") == V248
    assert new_payload.pop("protocol_version") == V249

    assert new_payload == old_payload

    # Explicitly protect the most important frozen contract.
    assert new.projection_tolerance == 0.002
    assert new.optimizer_steps == 1500
    assert new.generated_graphs == 64
    assert new.seeds == (42, 43, 44)
    assert new.fewshot_ratios == (0.10, 0.25)


def test_v249_yaml_is_exact_v248_payload_except_version() -> None:
    old = _v248()

    new = SCOPEMechanismProtocol.from_yaml(
        Path("configs/scope_target_only_v249.yaml")
    )

    old_payload = asdict(old)
    new_payload = asdict(new)

    assert old_payload.pop("protocol_version") == V248
    assert new_payload.pop("protocol_version") == V249

    assert new_payload == old_payload

    assert scope_protocol_hash(new) != scope_protocol_hash(old)
