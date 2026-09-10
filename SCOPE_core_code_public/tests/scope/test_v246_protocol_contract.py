from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from topogenfound.scope.protocol import SCOPEMechanismProtocol, scope_protocol_hash


V246_VERSION = "scope-target-only-mechanism-v2.4.6-observable-resumable-equivalent-execution"


def test_v246_protocol_changes_identity_only_and_preserves_v245_science() -> None:
    v245 = SCOPEMechanismProtocol.from_yaml(Path("configs/scope_target_only_v245.yaml"))
    v246 = SCOPEMechanismProtocol.from_yaml(Path("configs/scope_target_only_v246.yaml"))

    assert v246.protocol_version == V246_VERSION
    left = asdict(v245)
    right = asdict(v246)
    left.pop("protocol_version")
    right.pop("protocol_version")
    assert left == right
    assert v246.projection_tolerance == 0.002
    assert v246.optimizer_steps == 1500
    assert v246.batch_size == 8
    assert v246.learning_rate == 0.001
    assert v246.generated_graphs == 64
    assert scope_protocol_hash(v246) != scope_protocol_hash(v245)

    # Historical protocol-contract tests must remain valid on later
    # scientific revisions. The v2.4.6 projection source SHA is frozen by
    # version-boundary evidence in the v2.4.6 worktree, not by asserting that
    # every future branch keeps the v2.4.6 projection.py bytes unchanged.
