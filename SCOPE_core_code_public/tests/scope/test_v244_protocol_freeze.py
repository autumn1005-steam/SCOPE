from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from topogenfound.scope.protocol import (
    SCOPEMechanismProtocol,
    build_scope_jobs,
    scope_protocol_hash,
)


V243_HASH = (
    "1a818d53192e0f6d4690bdb0d368b033"
    "fb489721e4c0936b820a7081e0de206a"
)

V244_VERSION = (
    "scope-target-only-mechanism-"
    "v2.4.4-scale-aware-predictor-corrector"
)

HELDOUT_TARGET = "FIRSTMM_DB"

HELDOUT_LOCK_SHA = (
    "1ba37a1c8e76e998820982f159e91e8b"
    "8ba46e09115d64ef2287fa4b6f4afd3a"
)


def test_v243_protocol_hash_remains_bitwise_frozen():
    protocol = SCOPEMechanismProtocol.from_yaml(
        Path("configs/scope_target_only_v243.yaml")
    )

    assert scope_protocol_hash(protocol) == V243_HASH


def test_v244_protocol_binds_numerical_policy_and_heldout_identity(
    tmp_path: Path,
):
    config = Path("configs/scope_target_only_v244.yaml")

    assert config.exists()

    protocol = SCOPEMechanismProtocol.from_yaml(config)

    assert protocol.protocol_version == V244_VERSION

    # Primary matrix remains the original frozen panel.
    assert protocol.targets == (
        "AIDS",
        "MSRC_21C",
        "PTC_FR",
    )

    assert (
        protocol
        .projection_continuation_max_rejections_without_progress
        == 256
    )

    assert protocol.external_heldout_target == HELDOUT_TARGET

    assert (
        protocol.external_heldout_preregistration_sha256
        == HELDOUT_LOCK_SHA
    )

    jobs = build_scope_jobs(
        protocol,
        data_root=Path("data/tu"),
        output_root=tmp_path / "primary",
    )

    assert len(jobs) == 36

    assert {
        job.target
        for job in jobs
    } == {
        "AIDS",
        "MSRC_21C",
        "PTC_FR",
    }

    assert all(
        job.projection_continuation_max_rejections_without_progress
        == 256
        for job in jobs
    )


def test_v244_protocol_hash_binds_new_frozen_fields():
    protocol = SCOPEMechanismProtocol.from_yaml(
        Path("configs/scope_target_only_v244.yaml")
    )

    baseline = scope_protocol_hash(protocol)

    changed_watchdog = replace(
        protocol,
        projection_continuation_max_rejections_without_progress=255,
    )

    changed_target = replace(
        protocol,
        external_heldout_target="NCI-H23",
    )

    changed_lock = replace(
        protocol,
        external_heldout_preregistration_sha256="0" * 64,
    )

    assert scope_protocol_hash(changed_watchdog) != baseline
    assert scope_protocol_hash(changed_target) != baseline
    assert scope_protocol_hash(changed_lock) != baseline


def test_v244_runner_and_audit_explicitly_wire_watchdog():
    runner = Path(
        "src/topogenfound/scope/runner.py"
    ).read_text()

    audit = Path(
        "src/topogenfound/scope/audit.py"
    ).read_text()

    assert (
        '"projection_continuation_max_rejections_without_progress"'
        in runner
    )

    assert (
        "continuation_max_rejections_without_progress="
        "job.projection_continuation_max_rejections_without_progress"
        in runner
    )

    assert (
        'provenance.get('
        '"projection_continuation_max_rejections_without_progress"'
        in audit
    )
