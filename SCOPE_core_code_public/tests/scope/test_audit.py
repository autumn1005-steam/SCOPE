from __future__ import annotations

from copy import deepcopy

from topogenfound.scope.audit import audit_cell_rows


def _rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for target in ("AIDS", "MSRC_21C", "PTC_FR"):
        for ratio in (0.10, 0.25):
            for seed in (42, 43, 44):
                common = {
                    "target": target,
                    "ratio": ratio,
                    "seed": seed,
                    "empty_ratio": 0.0,
                    "complete_ratio": 0.0,
                    "validation_access_count": 0,
                    "test_access_count": 0,
                    "source_access_count": 0,
                    "forbidden_postprocess_count": 0,
                }
                rows.append({
                    **common,
                    "method": "legacy_target_only",
                    "degree_mmd": 0.20,
                    "clustering_mmd": 0.20,
                    "spectral_mmd": 0.20,
                })
                rows.append({
                    **common,
                    "method": "scope_target_only",
                    "degree_mmd": 0.15,
                    "clustering_mmd": 0.15,
                    "spectral_mmd": 0.15,
                    "density_edge_increase_mean": 2.0,
                    "density_flip_ratio": 0.08,
                    "degree_response": 0.04,
                    "degree_density_drift": 0.01,
                    "degree_flip_ratio": 0.03,
                    "residual_nondensity_response": 0.02,
                    "residual_density_drift": 0.01,
                    "residual_flip_ratio": 0.02,
                    "projection_converged": True,
                    "max_degree_error": 0.0005,
                    "hard_realization_mode": "degree_clustering_feasible",
                    "max_hard_integer_degree_error": 0.8,
                })
    return rows


def test_audit_passes_complete_preregistered_fixture() -> None:
    result = audit_cell_rows(_rows(), reproducibility_passed=True)
    assert result.decision == "SCOPE_TARGET_ONLY_PASS"
    assert result.protocol["all_passed"] is True
    assert result.science["all_passed"] is True
    assert result.science["density_responsive_cells"] == 18
    assert result.science["degree_responsive_cells"] == 18
    assert result.science["residual_responsive_cells"] == 18


def test_audit_protocol_failure_precedes_science() -> None:
    rows = _rows()
    rows[0]["validation_access_count"] = 1
    result = audit_cell_rows(rows, reproducibility_passed=True)
    assert result.decision == "SCOPE_PROTOCOL_FAILURE"


def test_audit_fails_density_and_projection_gates() -> None:
    rows = _rows()
    scope = next(row for row in rows if row["method"] == "scope_target_only")
    scope["density_flip_ratio"] = 0.049
    result = audit_cell_rows(rows, reproducibility_passed=True)
    assert result.decision == "SCOPE_SCIENTIFIC_FAILURE"
    assert result.science["density_responsive_cells"] == 17

    rows = _rows()
    scope = next(row for row in rows if row["method"] == "scope_target_only")
    scope["max_degree_error"] = 0.0011
    result = audit_cell_rows(rows, reproducibility_passed=True)
    assert result.decision == "SCOPE_SCIENTIFIC_FAILURE"
    assert result.science["projection_passed"] is False

    rows = _rows()
    scope = next(row for row in rows if row["method"] == "scope_target_only")
    scope["max_hard_integer_degree_error"] = 1.01
    result = audit_cell_rows(rows, reproducibility_passed=True)
    assert result.decision == "SCOPE_SCIENTIFIC_FAILURE"
    assert result.science["hard_realization_passed"] is False


def test_audit_requires_15_degree_and_12_residual_cells() -> None:
    rows = _rows()
    scope_rows = [row for row in rows if row["method"] == "scope_target_only"]
    for row in scope_rows[:4]:
        row["degree_flip_ratio"] = 0.0
    for row in scope_rows[:7]:
        row["residual_flip_ratio"] = 0.0
    result = audit_cell_rows(rows, reproducibility_passed=True)
    assert result.science["degree_responsive_cells"] == 14
    assert result.science["residual_responsive_cells"] == 11
    assert result.decision == "SCOPE_SCIENTIFIC_FAILURE"


def test_audit_requires_reproducibility_and_complete_paired_matrix() -> None:
    result = audit_cell_rows(_rows(), reproducibility_passed=False)
    assert result.decision == "SCOPE_PROTOCOL_FAILURE"
    rows = _rows()[:-1]
    result = audit_cell_rows(rows, reproducibility_passed=True)
    assert result.decision == "SCOPE_PROTOCOL_FAILURE"


def test_job_from_provenance_restores_projection_configuration(tmp_path) -> None:
    from topogenfound.scope.audit import _job_from_provenance

    provenance = {
        "target": "AIDS",
        "ratio": 0.10,
        "seed": 42,
        "method": "scope_target_only",
        "optimizer_steps": 1500,
        "batch_size": 8,
        "learning_rate": 0.001,
        "generated_graphs": 64,
        "threshold": 0.5,
        "evaluation_degree_width": 512,
        "projection_iterations": 32,
        "projection_max_iterations": 256,
        "projection_check_interval": 8,
        "projection_damping": 0.5,
        "projection_max_dual_step": 5.0,
        "projection_continuation_min_step": 0.0009765625,
        "projection_continuation_max_attempts": 256,
        "projection_continuation_min_iterations": 8,
        "projection_tolerance": 0.001,
        "hard_realization_mode": "degree_clustering_feasible",
        "hard_triangle_swap_rounds": 32,
        "hard_triangle_candidate_edges": 64,
        "hard_affinity_swap_rounds": 4,
        "hard_affinity_candidate_edges": 32,
        "paired_cell_identity": "cell",
        "protocol_hash": "protocol",
        "config_hash": "config",
    }

    job = _job_from_provenance(
        provenance,
        tmp_path / "run",
        tmp_path / "data",
    )

    assert job.projection_iterations == 32
    assert job.projection_max_iterations == 256
    assert job.projection_check_interval == 8
    assert job.projection_damping == 0.5
    assert job.projection_max_dual_step == 5.0
    assert job.projection_continuation_min_step == 0.0009765625
    assert job.projection_continuation_max_attempts == 256
    assert job.projection_continuation_min_iterations == 8
    assert job.projection_tolerance == 0.001
    assert job.hard_realization_mode == "degree_clustering_feasible"
    assert job.hard_triangle_swap_rounds == 32


def _v24_rows() -> list[dict[str, object]]:
    rows = _rows()
    for row in rows:
        if row["method"] != "scope_target_only":
            continue
        row.update({
            "hard_realization_mode": "degree_clustering_dclr_feasible",
            "max_abs_triangle_count_drift": 0,
            "mean_local_closure_error_before": 0.20,
            "mean_local_closure_error_after": 0.12,
            "local_closure_intervention_eligible_graphs": 32,
            "local_closure_directional_response": 0.03,
            "local_closure_density_drift": 0.0,
            "local_closure_transitivity_drift": 0.0,
            "local_closure_flip_ratio": 0.02,
        })
    return rows


def test_audit_accepts_v24_mode_and_requires_exact_dclr_hard_invariants() -> None:
    result = audit_cell_rows(_v24_rows(), reproducibility_passed=True)
    assert result.decision == "SCOPE_TARGET_ONLY_PASS"
    assert result.protocol["hard_mode_consistent"] is True
    assert result.science["dclr_hard_invariants_passed"] is True
    assert result.science["local_closure_responsive_cells"] == 18

    rows = _v24_rows()
    scope = next(row for row in rows if row["method"] == "scope_target_only")
    scope["max_abs_triangle_count_drift"] = 1
    result = audit_cell_rows(rows, reproducibility_passed=True)
    assert result.decision == "SCOPE_SCIENTIFIC_FAILURE"
    assert result.science["dclr_hard_invariants_passed"] is False


def test_job_from_provenance_restores_v24_local_closure_configuration(tmp_path) -> None:
    from topogenfound.scope.audit import _job_from_provenance

    provenance = {
        "target": "MSRC_21C",
        "ratio": 0.10,
        "seed": 42,
        "method": "scope_target_only",
        "optimizer_steps": 1500,
        "batch_size": 8,
        "learning_rate": 0.001,
        "generated_graphs": 64,
        "threshold": 0.5,
        "evaluation_degree_width": 512,
        "projection_iterations": 32,
        "projection_max_iterations": 256,
        "projection_check_interval": 8,
        "projection_damping": 0.5,
        "projection_max_dual_step": 5.0,
        "projection_continuation_min_step": 0.0009765625,
        "projection_continuation_max_attempts": 256,
        "projection_continuation_min_iterations": 8,
        "projection_tolerance": 0.001,
        "hard_realization_mode": "degree_clustering_dclr_feasible",
        "hard_triangle_swap_rounds": 32,
        "hard_triangle_candidate_edges": 64,
        "hard_affinity_swap_rounds": 4,
        "hard_affinity_candidate_edges": 32,
        "hard_local_closure_swap_rounds": 16,
        "hard_local_closure_candidate_edges": 64,
        "local_closure_loss_weight": 0.5,
        "local_closure_intervention_weight": 0.25,
        "paired_cell_identity": "cell",
        "protocol_hash": "protocol",
        "config_hash": "config",
    }

    job = _job_from_provenance(provenance, tmp_path / "run", tmp_path / "data")
    assert job.hard_realization_mode == "degree_clustering_dclr_feasible"
    assert job.hard_local_closure_swap_rounds == 16
    assert job.hard_local_closure_candidate_edges == 64
    assert job.local_closure_loss_weight == 0.5
    assert job.local_closure_intervention_weight == 0.25


def test_collect_cell_row_exports_v24_local_closure_diagnostics(tmp_path, monkeypatch) -> None:
    import topogenfound.scope.audit as audit
    from dataclasses import replace
    from topogenfound.scope.runner import run_scope_job
    from tests.scope.test_runner import _rich_record, _v24_job

    job = _v24_job(tmp_path)
    records = tuple(_rich_record(index) for index in range(8))
    run_scope_job(job, records=records)
    monkeypatch.setattr(audit, "_load_sealed_records", lambda _job: records)

    row = audit.collect_cell_row(job.output_directory, data_root=tmp_path / "unused")
    assert row["hard_realization_mode"] == "degree_clustering_dclr_feasible"
    assert row["max_abs_triangle_count_drift"] == 0
    assert row["mean_local_closure_error_after"] <= row["mean_local_closure_error_before"] + 1e-12
    assert row["local_closure_intervention_eligible_graphs"] >= 0
    assert row["local_closure_density_drift"] >= 0.0
    assert row["local_closure_transitivity_drift"] >= 0.0
    assert row["local_closure_flip_ratio"] >= 0.0


def _v242_rows() -> list[dict[str, object]]:
    rows = _rows()
    for row in rows:
        if row["method"] != "scope_target_only":
            continue
        row.update({
            "hard_realization_mode": "degree_clustering_distributional_dclr_feasible",
            "max_abs_triangle_count_drift": 0,
            "mean_distributional_local_closure_error_before": 0.20,
            "mean_distributional_local_closure_error_after": 0.10,
            "local_closure_intervention_eligible_graphs": 32,
            "local_closure_directional_response": 0.25,
            "local_closure_density_drift": 0.0,
            "local_closure_transitivity_drift": 0.0,
            "local_closure_flip_ratio": 0.02,
        })
    return rows


def test_audit_accepts_v242_distributional_mode_and_requires_cdf_improvement() -> None:
    result = audit_cell_rows(_v242_rows(), reproducibility_passed=True)
    assert result.decision == "SCOPE_TARGET_ONLY_PASS"
    assert result.protocol["hard_mode_consistent"] is True
    assert result.science["dclr_hard_invariants_passed"] is True
    assert result.science["local_closure_responsive_cells"] == 18

    rows = _v242_rows()
    scope = next(row for row in rows if row["method"] == "scope_target_only")
    scope["mean_distributional_local_closure_error_after"] = 0.21
    result = audit_cell_rows(rows, reproducibility_passed=True)
    assert result.decision == "SCOPE_SCIENTIFIC_FAILURE"
    assert result.science["dclr_hard_invariants_passed"] is False


def test_distributional_directional_response_tracks_cdf_motion() -> None:
    import torch
    from topogenfound.scope.audit import _distributional_directional_response

    base_target = torch.tensor([[[0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0]]])
    moved_target = torch.tensor([[[0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.0, 0.0]]])
    base_realized = base_target.clone()
    moved_realized_good = torch.tensor([[[0.0, 0.0, 0.0, 0.40, 0.10, 0.5, 0.0, 0.0]]])
    moved_realized_bad = torch.tensor([[[0.0, 0.0, 0.0, 0.75, 0.0, 0.25, 0.0, 0.0]]])
    active = torch.tensor([[True]])

    good = _distributional_directional_response(
        base_target, moved_target, base_realized, moved_realized_good, active
    )
    bad = _distributional_directional_response(
        base_target, moved_target, base_realized, moved_realized_bad, active
    )
    assert good > 0.0
    assert bad < 0.0


def test_job_from_provenance_restores_v242_training_stage_setting(tmp_path) -> None:
    from topogenfound.scope.audit import _job_from_provenance

    provenance = {
        "target": "MSRC_21C", "ratio": 0.10, "seed": 42,
        "method": "scope_target_only", "optimizer_steps": 300,
        "batch_size": 8, "learning_rate": 0.001, "generated_graphs": 64,
        "threshold": 0.5, "evaluation_degree_width": 512,
        "projection_iterations": 32, "projection_max_iterations": 256,
        "projection_check_interval": 8, "projection_damping": 0.5,
        "projection_max_dual_step": 5.0,
        "projection_continuation_min_step": 0.0009765625,
        "projection_continuation_max_attempts": 256,
        "projection_continuation_min_iterations": 8,
        "projection_tolerance": 0.001,
        "hard_realization_mode": "degree_clustering_distributional_dclr_feasible",
        "hard_triangle_swap_rounds": 32, "hard_triangle_candidate_edges": 64,
        "hard_affinity_swap_rounds": 4, "hard_affinity_candidate_edges": 32,
        "hard_local_closure_swap_rounds": 32,
        "hard_local_closure_candidate_edges": 64,
        "local_closure_loss_weight": 0.10,
        "local_closure_intervention_weight": 0.10,
        "training_local_closure_redistribution": "disabled",
        "paired_cell_identity": "cell", "protocol_hash": "protocol",
        "config_hash": "config",
    }
    job = _job_from_provenance(provenance, tmp_path / "run", tmp_path / "data")
    assert job.hard_realization_mode == "degree_clustering_distributional_dclr_feasible"
    assert job.training_local_closure_redistribution == "disabled"
