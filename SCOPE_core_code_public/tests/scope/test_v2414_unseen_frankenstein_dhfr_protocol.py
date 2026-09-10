from dataclasses import asdict, replace
from pathlib import Path

import pytest

from topogenfound.scope.protocol import (
    SCOPEMechanismProtocol,
    build_scope_jobs,
    scope_protocol_hash,
)
from topogenfound.scope.runner import (
    _effective_target_count_and_manifest,
)

V2411 = "scope-target-only-mechanism-v2.4.11-degree-boundary-identifiability-noop"
V2414 = "scope-target-only-mechanism-v2.4.14-unseen-frankenstein-dhfr-panel"

OLD_CONFIG = Path("configs/scope_target_only_v2411.yaml")
NEW_CONFIG = Path("configs/scope_target_only_v2414_unseen_frankenstein_dhfr.yaml")

TARGETS = ("FRANKENSTEIN", "DHFR")
FR_COUNT = 4337
FR_MANIFEST = "7553c9593972dbf313f353463762563072b61aef68eeea3ed2de5370910d0b23"
DHFR_COUNT = 756
DHFR_MANIFEST = "29e24ce190f8699661f1496b9e64937fedefeb0378f6cfb2d4a005f7b51205d4"


def _base() -> SCOPEMechanismProtocol:
    protocol = SCOPEMechanismProtocol.from_yaml(OLD_CONFIG)
    assert protocol.protocol_version == V2411
    return protocol


def _candidate() -> SCOPEMechanismProtocol:
    return replace(
        _base(),
        protocol_version=V2414,
        targets=TARGETS,
    )


def test_v2414_protocol_registers_exact_new_target_panel() -> None:
    candidate = _candidate()
    candidate._validate_frozen()

    assert candidate.targets == TARGETS
    assert scope_protocol_hash(candidate) != scope_protocol_hash(_base())

    invalid = replace(
        candidate,
        targets=("FRANKENSTEIN", "MUTAG"),
    )
    with pytest.raises(ValueError, match="targets|panel"):
        invalid._validate_frozen()


def test_v2414_yaml_is_exact_v2411_except_version_and_targets() -> None:
    new = SCOPEMechanismProtocol.from_yaml(NEW_CONFIG)
    expected = _candidate()

    assert asdict(new) == asdict(expected)
    assert new.optimizer_steps == 1500
    assert new.batch_size == 8
    assert new.learning_rate == 0.001
    assert new.generated_graphs == 64
    assert new.max_nodes == 186
    assert new.projection_tolerance == 0.002


def test_frankenstein_has_frozen_replacement_semantics() -> None:
    assert _effective_target_count_and_manifest("FRANKENSTEIN") == (
        FR_COUNT,
        FR_MANIFEST,
    )


def test_dhfr_manifest_identity_is_preserved() -> None:
    assert _effective_target_count_and_manifest("DHFR") == (
        DHFR_COUNT,
        DHFR_MANIFEST,
    )


def test_v2414_builds_exact_24_cell_matrix(tmp_path: Path) -> None:
    protocol = SCOPEMechanismProtocol.from_yaml(NEW_CONFIG)

    jobs = build_scope_jobs(
        protocol,
        data_root=Path("data/tu"),
        output_root=tmp_path / "out",
    )

    assert len(jobs) == 24
    assert len({job.paired_cell_identity for job in jobs}) == 12
    assert {job.target for job in jobs} == set(TARGETS)
    assert {job.ratio for job in jobs} == {0.10, 0.25}
    assert {job.seed for job in jobs} == {42, 43, 44}
    assert {job.method for job in jobs} == {
        "legacy_target_only",
        "scope_target_only",
    }

    assert all(job.optimizer_steps == 1500 for job in jobs)
    assert all(job.generated_graphs == 64 for job in jobs)
    assert all(job.projection_tolerance == 0.002 for job in jobs)
