from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from topogenfound.scope.protocol import (
    SCOPEMechanismProtocol,
    scope_protocol_hash,
)

V247_VERSION = (
    "scope-target-only-mechanism-v2.4.7-"
    "terminal-continuation-hessian-rescue"
)


def test_v247_protocol_changes_identity_for_solver_revision_only() -> None:
    v246 = SCOPEMechanismProtocol.from_yaml(
        Path("configs/scope_target_only_v246.yaml")
    )
    v247 = SCOPEMechanismProtocol.from_yaml(
        Path("configs/scope_target_only_v247.yaml")
    )

    assert v247.protocol_version == V247_VERSION

    left = asdict(v246)
    right = asdict(v247)
    left.pop("protocol_version")
    right.pop("protocol_version")

    assert left == right
    assert v247.projection_tolerance == 0.002
    assert v247.optimizer_steps == 1500
    assert v247.batch_size == 8
    assert v247.learning_rate == 0.001
    assert v247.generated_graphs == 64
    assert scope_protocol_hash(v247) != scope_protocol_hash(v246)

    # Solver-source identity is enforced by the version-boundary gate,
    # not by a protocol-schema test that must survive future revisions.
