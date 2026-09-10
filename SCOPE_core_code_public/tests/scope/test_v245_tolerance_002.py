from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from topogenfound.scope.protocol import (
    SCOPEMechanismProtocol,
    build_scope_jobs,
    scope_protocol_hash,
)

V244 = Path("configs/scope_target_only_v244.yaml")
V245 = Path("configs/scope_target_only_v245.yaml")

OLD_VERSION = (
    "scope-target-only-mechanism-v2.4.4-"
    "scale-aware-predictor-corrector"
)

NEW_VERSION = (
    "scope-target-only-mechanism-v2.4.5-"
    "tolerance-002"
)

OLD_HASH = (
    "3231fdaf814b152169bf9264ccca7b2b0"
    "f88733a938c14f4f19946165a790c11"
)


def test_v245_is_tolerance_only_revision():
    old = SCOPEMechanismProtocol.from_yaml(V244)
    new = SCOPEMechanismProtocol.from_yaml(V245)

    assert old.protocol_version == OLD_VERSION
    assert scope_protocol_hash(old) == OLD_HASH

    assert new.protocol_version == NEW_VERSION
    assert new.projection_tolerance == pytest.approx(0.002)

    a = asdict(old)
    b = asdict(new)

    b["protocol_version"] = a["protocol_version"]
    b["projection_tolerance"] = a["projection_tolerance"]

    assert b == a
    assert scope_protocol_hash(new) != OLD_HASH


def test_v245_rejects_old_tolerance(tmp_path):
    payload = yaml.safe_load(V245.read_text())
    payload["projection_tolerance"] = 0.001

    path = tmp_path / "bad.yaml"
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False)
    )

    with pytest.raises(
        ValueError,
        match="projection_tolerance",
    ):
        SCOPEMechanismProtocol.from_yaml(path)


def test_v245_jobs_bind_002(tmp_path):
    protocol = SCOPEMechanismProtocol.from_yaml(V245)

    jobs = build_scope_jobs(
        protocol,
        data_root=tmp_path / "data",
        output_root=tmp_path / "out",
    )

    assert len(jobs) == 36

    assert all(
        job.projection_tolerance == pytest.approx(0.002)
        for job in jobs
    )
