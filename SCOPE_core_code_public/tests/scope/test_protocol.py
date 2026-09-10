from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from topogenfound.scope.protocol import (
    SCOPEMechanismProtocol,
    build_inner_folds,
    build_scope_jobs,
    scope_job_config_hash,
    scope_protocol_hash,
)


CONFIG = Path("configs/scope_target_only.yaml")


@dataclass(frozen=True)
class Evidence:
    graph_id: str
    role: str = "fewshot_train"


def test_protocol_freezes_exact_matrix_and_hashes(tmp_path: Path) -> None:
    protocol = SCOPEMechanismProtocol.from_yaml(CONFIG)
    assert protocol.protocol_version == "scope-target-only-mechanism-v2.3.3-symmetry-preserving-projection"
    jobs = build_scope_jobs(protocol, data_root=Path("data/tu"), output_root=tmp_path / "out")
    assert len(jobs) == 36
    assert len({job.paired_cell_identity for job in jobs}) == 18
    assert {(job.target, job.ratio, job.seed) for job in jobs} == {
        (target, ratio, seed)
        for target in ("AIDS", "MSRC_21C", "PTC_FR")
        for ratio in (0.10, 0.25)
        for seed in (42, 43, 44)
    }
    assert {job.method for job in jobs} == {"legacy_target_only", "scope_target_only"}
    assert all(job.optimizer_steps == 1500 and job.threshold == 0.5 and job.evaluation_degree_width == 512 for job in jobs)
    assert len({job.config_hash for job in jobs}) == 36


def test_protocol_hash_changes_for_every_frozen_field() -> None:
    protocol = SCOPEMechanismProtocol.from_yaml(CONFIG)
    alternatives = (
        replace(protocol, optimizer_steps=1499),
        replace(protocol, batch_size=7),
        replace(protocol, learning_rate=0.002),
        replace(protocol, generated_graphs=63),
        replace(protocol, projection_iterations=31),
        replace(protocol, projection_max_iterations=255),
        replace(protocol, projection_check_interval=7),
        replace(protocol, projection_damping=0.4),
        replace(protocol, projection_max_dual_step=4.0),
        replace(protocol, projection_continuation_min_step=0.0015),
        replace(protocol, projection_continuation_max_attempts=255),
        replace(protocol, projection_continuation_min_iterations=7),
        replace(protocol, projection_tolerance=0.002),
        replace(protocol, evaluation_degree_width=511),
        replace(protocol, hard_realization_mode="degree_feasible"),
        replace(protocol, hard_triangle_swap_rounds=31),
        replace(protocol, hard_triangle_candidate_edges=63),
        replace(protocol, hard_affinity_swap_rounds=3),
        replace(protocol, hard_affinity_candidate_edges=31),
    )
    baseline = scope_protocol_hash(protocol)
    assert all(scope_protocol_hash(item) != baseline for item in alternatives)


def test_job_hash_binds_effective_smoke_budget(tmp_path: Path) -> None:
    protocol = SCOPEMechanismProtocol.from_yaml(CONFIG)
    job = build_scope_jobs(
        protocol, data_root=Path("data/tu"), output_root=tmp_path / "out"
    )[0]
    changed_steps = replace(job, optimizer_steps=2)
    changed_graphs = replace(job, generated_graphs=8)

    assert scope_job_config_hash(job) == job.config_hash
    assert scope_job_config_hash(changed_steps) != job.config_hash
    assert scope_job_config_hash(changed_graphs) != job.config_hash


def test_inner_folds_are_deterministic_disjoint_and_sealed() -> None:
    records = [Evidence(f"MUTAG:{index}") for index in range(12)]
    first = build_inner_folds(records, seed=42)
    second = build_inner_folds(records, seed=42)
    changed = build_inner_folds(records, seed=43)
    assert first == second
    assert first != changed
    heldout = [graph_id for fold in first for graph_id in fold.heldout_graph_ids]
    assert sorted(heldout) == sorted(record.graph_id for record in records)
    assert len(heldout) == len(set(heldout))
    for fold in first:
        groups = (set(fold.train_graph_ids), set(fold.calibration_graph_ids), set(fold.heldout_graph_ids))
        assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        assert len(fold.split_hash) == 64


def test_protocol_rejects_target_validation_test_and_sources() -> None:
    for forbidden in ("target_validation", "target_test", "source_train"):
        records = [Evidence(f"x:{index}", forbidden) for index in range(6)]
        with pytest.raises(ValueError, match="fewshot_train"):
            build_inner_folds(records, seed=42)


def test_output_root_is_immutable(tmp_path: Path) -> None:
    protocol = SCOPEMechanismProtocol.from_yaml(CONFIG)
    output = tmp_path / "out"
    jobs = build_scope_jobs(protocol, data_root=tmp_path / "data", output_root=output)
    jobs[0].output_directory.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        build_scope_jobs(protocol, data_root=tmp_path / "data", output_root=output)


def test_yaml_fails_closed_on_extra_or_forbidden_values(tmp_path: Path) -> None:
    text = CONFIG.read_text()
    extra = tmp_path / "extra.yaml"
    extra.write_text(text + "unknown: true\n")
    with pytest.raises(ValueError, match="keys"):
        SCOPEMechanismProtocol.from_yaml(extra)
    forbidden = tmp_path / "forbidden.yaml"
    forbidden.write_text(text.replace("test_access: forbidden", "test_access: allowed"))
    with pytest.raises(ValueError, match="forbidden"):
        SCOPEMechanismProtocol.from_yaml(forbidden)


def test_v24_protocol_validates_separately_while_v233_hash_remains_stable(tmp_path: Path) -> None:
    old = SCOPEMechanismProtocol.from_yaml(CONFIG)
    old_hash = scope_protocol_hash(old)
    v24 = SCOPEMechanismProtocol.from_yaml(Path("configs/scope_target_only_v24.yaml"))
    assert v24.protocol_version == "scope-target-only-mechanism-v2.4-degree-conditioned-local-closure"
    assert v24.hard_realization_mode == "degree_clustering_dclr_feasible"
    assert v24.hard_local_closure_swap_rounds == 32
    assert v24.local_closure_loss_weight == 0.10
    assert scope_protocol_hash(v24) != old_hash
    jobs = build_scope_jobs(v24, data_root=Path("data/tu"), output_root=tmp_path / "v24")
    assert len(jobs) == 36
    assert all(job.hard_local_closure_swap_rounds == 32 for job in jobs)
    assert all(job.local_closure_loss_weight == 0.10 for job in jobs)


def test_v233_job_hash_does_not_gain_v24_default_fields(tmp_path: Path) -> None:
    protocol = SCOPEMechanismProtocol.from_yaml(CONFIG)
    job = build_scope_jobs(protocol, data_root=Path("data/tu"), output_root=tmp_path / "old")[0]
    assert job.hard_local_closure_swap_rounds == 0
    assert job.local_closure_loss_weight == 0.0
    assert scope_job_config_hash(job) == job.config_hash
