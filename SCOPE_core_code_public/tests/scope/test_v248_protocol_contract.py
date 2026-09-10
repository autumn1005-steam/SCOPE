from dataclasses import asdict
from pathlib import Path

from topogenfound.scope.protocol import SCOPEMechanismProtocol, scope_protocol_hash

V248_VERSION = "scope-target-only-mechanism-v2.4.8-stall-boundary-hessian-rescue"

def test_v248_protocol_changes_identity_for_solver_revision_only() -> None:
    v247 = SCOPEMechanismProtocol.from_yaml(Path("configs/scope_target_only_v247.yaml"))
    v248 = SCOPEMechanismProtocol.from_yaml(Path("configs/scope_target_only_v248.yaml"))

    assert v248.protocol_version == V248_VERSION

    left = asdict(v247)
    right = asdict(v248)
    left.pop("protocol_version")
    right.pop("protocol_version")

    assert left == right
    assert v248.projection_tolerance == 0.002
    assert v248.optimizer_steps == 1500
    assert v248.batch_size == 8
    assert v248.learning_rate == 0.001
    assert v248.generated_graphs == 64
    assert scope_protocol_hash(v248) != scope_protocol_hash(v247)
