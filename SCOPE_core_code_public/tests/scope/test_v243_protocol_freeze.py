from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from topogenfound.scope.protocol import (
    SCOPEMechanismProtocol,
    build_scope_jobs,
    scope_protocol_hash,
)

V242_HASH = "50617d6db5821153938bace6a3d6e5d714a68a7e8dcce02c22dc9b05ab872465"
V243_HASH = "1a818d53192e0f6d4690bdb0d368b033fb489721e4c0936b820a7081e0de206a"
V243_VERSION = "scope-target-only-mechanism-v2.4.3-full-hessian-solver-revision"
PROJECTION_SHA = "c53ac1d6d9984bc4e1131067e9c7adc2d0cb079137241c9b9c94bfc1e7ac5ac8"
PATH_TEST_SHA = "253ba64b750d0211e78a2a2e9efc498945826621b01ee3b5f680adc523aa087e"
FIXTURE_SHA = "8d4ca561ac3df9f06b910b618951555f9e123945f30e802dd5f15d3cfac094ea"


def test_v243_protocol_is_version_only_successor_and_old_hash_stays_frozen(tmp_path: Path) -> None:
    v242 = SCOPEMechanismProtocol.from_yaml(Path("configs/scope_target_only_v242.yaml"))
    v243 = SCOPEMechanismProtocol.from_yaml(Path("configs/scope_target_only_v243.yaml"))

    assert scope_protocol_hash(v242) == V242_HASH
    assert scope_protocol_hash(v243) == V243_HASH
    assert v243.protocol_version == V243_VERSION

    old = asdict(v242)
    new = asdict(v243)
    old.pop("protocol_version")
    new.pop("protocol_version")
    assert new == old

    old_jobs = build_scope_jobs(v242, data_root=Path("data/tu"), output_root=tmp_path / "v242")
    new_jobs = build_scope_jobs(v243, data_root=Path("data/tu"), output_root=tmp_path / "v243")
    assert len(old_jobs) == len(new_jobs) == 36
    assert {job.target for job in new_jobs} == {"AIDS", "MSRC_21C", "PTC_FR"}
    assert {job.ratio for job in new_jobs} == {0.10, 0.25}
    assert {job.seed for job in new_jobs} == {42, 43, 44}
    assert {job.method for job in new_jobs} == {"legacy_target_only", "scope_target_only"}
    assert all(job.optimizer_steps == 1500 for job in new_jobs)
    assert all(job.generated_graphs == 64 for job in new_jobs)
    assert all(job.protocol_hash == V243_HASH for job in new_jobs)
    assert {job.config_hash for job in old_jobs}.isdisjoint({job.config_hash for job in new_jobs})


def test_v243_dev_smoke_remains_restricted_to_frozen_development_targets() -> None:
    text = Path("server/run_scope_v243_dev_smoke.sh").read_text()
    assert 'CONFIG="configs/scope_target_only_v243.yaml"' in text
    assert f'EXPECTED_PROJECTION_SHA="{PROJECTION_SHA}"' in text
    assert f'protocol={V243_VERSION}' in text
    assert 'projection_solver_revision=early-full-hessian-before-continuation-v1' in text
    assert 'run_cell "MSRC_21C" "msrc_21c_r010_s42"' in text
    assert 'run_cell "AIDS" "aids_r010_s42"' in text
    assert 'run_cell "PTC_FR"' not in text
    assert 'PTC_FR=FORBIDDEN_BEFORE_FREEZE' in text
    assert '--ratio 0.10' in text
    assert '--seed 42' in text
    assert '--method scope_target_only' in text


def test_v243_verifier_binds_protocol_solver_and_regression_evidence() -> None:
    text = Path("verify_v243_patch.sh").read_text()
    for wanted in (
        V243_HASH,
        PROJECTION_SHA,
        PATH_TEST_SHA,
        FIXTURE_SHA,
        V243_VERSION,
        "scope_v2_4_2_distributional_dclr",
        "scope-v2.4.2-distributional-cdf-local-delta-v1",
        "SCOPE_V243_PROTOCOL_CANDIDATE_VERIFY_PASS",
    ):
        assert wanted in text
