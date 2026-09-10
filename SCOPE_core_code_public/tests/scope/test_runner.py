from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from topogenfound.data.graph_batch import GraphRecord
from topogenfound.scope.decoder import active_pair_mask
from topogenfound.scope.protocol import (
    SCOPEJobSpec,
    SCOPEMechanismProtocol,
    build_scope_jobs,
)
from topogenfound.scope.runner import (
    dry_run_manifest,
    run_scope_job,
    sample_paired_plan_counts,
)


def _record(index: int, nodes: int = 5) -> GraphRecord:
    adjacency = torch.zeros(nodes, nodes)
    for node in range(nodes - 1):
        adjacency[node, node + 1] = adjacency[node + 1, node] = 1.0
    return GraphRecord(adjacency, torch.ones(nodes, 1), "AIDS", f"AIDS:{index}")


def _job(tmp_path, *, method: str = "scope_target_only") -> SCOPEJobSpec:
    return SCOPEJobSpec(
        target="AIDS", ratio=0.10, seed=42, method=method,
        optimizer_steps=2, batch_size=4, learning_rate=0.001,
        generated_graphs=4, threshold=0.5, evaluation_degree_width=512,
        projection_iterations=32, projection_max_iterations=256,
        projection_check_interval=8, projection_damping=0.5,
        projection_max_dual_step=5.0,
        projection_continuation_min_step=0.0009765625,
        projection_continuation_max_attempts=256,
        projection_continuation_min_iterations=8,
        projection_tolerance=0.001,
        hard_realization_mode="degree_clustering_feasible",
        hard_triangle_swap_rounds=32,
        hard_triangle_candidate_edges=64,
        hard_affinity_swap_rounds=4,
        hard_affinity_candidate_edges=32,
        data_root=tmp_path / "unused", output_directory=tmp_path / method,
        paired_cell_identity="cell", protocol_hash="protocol", config_hash="config",
    )


def test_runner_seals_strict_immutable_scope_job(tmp_path) -> None:
    job = _job(tmp_path)
    run_scope_job(job, records=tuple(_record(index) for index in range(8)))
    tensors = torch.load(
        job.output_directory / "generated_graphs.pt",
        map_location="cpu", weights_only=True,
    )
    mask = active_pair_mask(tensors["node_mask"])
    assert torch.equal(tensors["adjacency"], tensors["adjacency"].transpose(1, 2))
    assert not torch.any(tensors["adjacency"] & ~mask)
    assert torch.equal(
        tensors["adjacency"].to(torch.long).sum(dim=-1),
        tensors["integer_degrees"],
    )
    assert int(tensors["adjacency"].sum().item()) > 0
    assert tensors["adjacency"].shape[0] == 4
    assert set(tensors["interventions"]) == {
        "density", "degree", "residual_pair"
    }
    provenance = json.loads((job.output_directory / "provenance.json").read_text())
    assert provenance["validation_access_count"] == 0
    assert provenance["test_access_count"] == 0
    assert provenance["source_access_count"] == 0
    assert provenance["forbidden_postprocess_count"] == 0
    assert provenance["config_hash"] == "config"
    assert (job.output_directory / "ACCEPTED.json").is_file()
    with pytest.raises(FileExistsError):
        run_scope_job(job, records=tuple(_record(index) for index in range(8)))


def test_runner_records_projection_and_intervention_hashes(tmp_path) -> None:
    job = _job(tmp_path)
    run_scope_job(job, records=tuple(_record(index) for index in range(8)))
    projection = json.loads(
        (job.output_directory / "projection_evidence.json").read_text()
    )
    provenance = json.loads((job.output_directory / "provenance.json").read_text())
    assert projection["all_converged"] is True
    assert projection["max_degree_error"] <= projection["tolerance"]
    assert set(projection["expected_hard_gap"]) == {
        "base", "density", "degree", "residual_pair"
    }
    base_gap = projection["expected_hard_gap"]["base"]
    assert projection["hard_realization_mode"] == "degree_clustering_feasible"
    assert projection["projection_min_iterations"] == 32
    assert projection["projection_max_iterations"] == 256
    assert projection["projection_check_interval"] == 8
    assert projection["projection_max_dual_step"] == 5.0
    assert projection["projection_continuation_min_step"] == 0.0009765625
    assert projection["projection_continuation_max_attempts"] == 256
    assert projection["projection_continuation_min_iterations"] == 8
    assert projection["polarization_weight"] == 0.0
    assert projection["continuation_used_graphs"] >= 0
    assert projection["max_continuation_stages"] >= 0
    assert projection["max_raw_logit_abs"] >= 0.0
    assert 32 <= projection["max_projection_iterations_used"] <= 256
    assert projection["min_budget_shape_retention"] > 0.0
    assert projection["min_budget_fractional_graphical_slack"] >= -1e-6
    assert projection["min_budget_reference_edge_margin"] >= 1e-5
    assert base_gap["mean_hard_degree_mae"] >= 0.0
    assert base_gap["mean_expected_degree_mae"] <= projection["tolerance"]
    assert base_gap["mean_hard_vs_integer_degree_mae"] == pytest.approx(0.0)
    assert base_gap["mean_hard_vs_integer_edge_abs_gap"] == pytest.approx(0.0)
    assert set(provenance["intervention_tensor_hashes"]) == {
        "base", "density", "degree", "residual_pair"
    }
    assert len(set(provenance["intervention_tensor_hashes"].values())) == 4
    assert len(set(provenance["shared_noise_hashes"].values())) == 1


def test_generation_samples_plan_and_node_count_as_one_evidence_row() -> None:
    plans = torch.zeros(3, 21)
    plans[:, 0] = torch.tensor([11.0, 22.0, 33.0])
    counts = torch.tensor([4, 7, 10])
    sampled_plans, sampled_counts, _ = sample_paired_plan_counts(
        plans, counts, sample_count=12, seed=42,
    )
    mapping = {11.0: 4, 22.0: 7, 33.0: 10}
    assert all(mapping[float(plan[0])] == int(count) for plan, count in zip(sampled_plans, sampled_counts))


def test_dry_run_lists_frozen_matrix_without_loading_data(tmp_path) -> None:
    protocol = SCOPEMechanismProtocol.from_yaml(
        __import__("pathlib").Path("configs/scope_target_only.yaml")
    )
    jobs = build_scope_jobs(protocol, data_root=tmp_path / "missing", output_root=tmp_path / "out")
    manifest = dry_run_manifest(jobs)
    assert manifest["dry_run"] is True
    assert manifest["job_count"] == 36
    assert len(manifest["paired_cells"]) == 18
    assert {row["method"] for row in manifest["jobs"]} == {
        "legacy_target_only", "scope_target_only"
    }


def test_cli_help_runs_from_the_repository_without_an_editable_install() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/run_scope_mechanism.py", "--help"],
        cwd=Path.cwd(), capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--dry-run" in completed.stdout
    assert "--telemetry" in completed.stdout
    assert "--checkpoint-interval-steps" in completed.stdout
    assert "--projection-failure-capture" in completed.stdout


def test_runner_failure_is_not_accepted(tmp_path, monkeypatch) -> None:
    job = _job(tmp_path)
    import topogenfound.scope.runner as runner

    def fail(*args, **kwargs):
        raise RuntimeError("injected generation failure")

    monkeypatch.setattr(runner, "_generate_scope", fail)
    with pytest.raises(RuntimeError, match="injected generation failure"):
        run_scope_job(job, records=tuple(_record(index) for index in range(8)))
    assert (job.output_directory / "FAILURE.json").is_file()
    assert not (job.output_directory / "ACCEPTED.json").exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA boundary regression")
def test_legacy_runner_uses_cpu_named_rng_with_a_cuda_model(tmp_path) -> None:
    job = _job(tmp_path, method="legacy_target_only")
    run_scope_job(
        job,
        records=tuple(_record(index) for index in range(8)),
        device="cuda",
    )
    tensors = torch.load(
        job.output_directory / "generated_graphs.pt",
        map_location="cpu", weights_only=True,
    )
    mask = active_pair_mask(tensors["node_mask"])
    assert torch.equal(tensors["adjacency"], (tensors["probabilities"] >= 0.5) & mask)


def _rich_record(index: int) -> GraphRecord:
    edges = [
        (0, 3), (0, 5), (0, 6),
        (1, 4), (1, 5),
        (2, 4), (2, 5),
        (3, 5), (4, 6),
    ]
    adjacency = torch.zeros(7, 7)
    for left, right in edges:
        adjacency[left, right] = adjacency[right, left] = 1.0
    return GraphRecord(adjacency, torch.ones(7, 1), "AIDS", f"AIDS:{index}")


def _v24_job(tmp_path) -> SCOPEJobSpec:
    base = _job(tmp_path)
    return replace(
        base,
        optimizer_steps=1,
        generated_graphs=2,
        hard_realization_mode="degree_clustering_dclr_feasible",
        hard_local_closure_swap_rounds=2,
        hard_local_closure_candidate_edges=32,
        local_closure_loss_weight=0.10,
        local_closure_intervention_weight=0.10,
        output_directory=tmp_path / "scope_v24",
        config_hash="config-v24",
    )


def test_hotfix2_effective_target_count_preserves_unaffected_manifest() -> None:
    from topogenfound.scope.runner import (
        _TARGET_COUNTS,
        _effective_target_count_and_manifest,
        _canonical_hash,
    )

    aids_count, aids_manifest = _effective_target_count_and_manifest("AIDS")
    msrc_count, msrc_manifest = _effective_target_count_and_manifest("MSRC_21C")
    assert aids_count == 2000
    assert aids_manifest == _canonical_hash(_TARGET_COUNTS)
    assert msrc_count == 209
    assert msrc_manifest != aids_manifest


def test_v24_runner_exports_paired_dclr_evidence_and_preserves_triangle_count(tmp_path) -> None:
    job = _v24_job(tmp_path)
    run_scope_job(job, records=tuple(_rich_record(index) for index in range(8)))

    tensors = torch.load(
        job.output_directory / "generated_graphs.pt",
        map_location="cpu", weights_only=True,
    )
    projection = json.loads(
        (job.output_directory / "projection_evidence.json").read_text()
    )
    provenance = json.loads((job.output_directory / "provenance.json").read_text())

    assert set(tensors["interventions"]) == {
        "density", "degree", "residual_pair", "local_closure"
    }
    assert tensors["target_local_clustering"].shape == (2, 4)
    assert tensors["realized_local_clustering"].shape == (2, 4)
    assert torch.equal(
        tensors["hard_projection" if False else "integer_degrees"],
        tensors["adjacency"].to(torch.long).sum(dim=-1),
    )
    assert projection["hard_realization_mode"] == "degree_clustering_dclr_feasible"
    assert projection["max_abs_triangle_count_drift"] == 0
    assert projection["mean_local_closure_error_after"] <= projection["mean_local_closure_error_before"] + 1e-12
    assert set(projection["expected_hard_gap"]) == {
        "base", "density", "degree", "residual_pair", "local_closure"
    }
    assert provenance["hard_local_closure_swap_rounds"] == 2
    assert provenance["hard_local_closure_candidate_edges"] == 32
    assert provenance["local_closure_loss_weight"] == pytest.approx(0.10)
    assert provenance["local_closure_intervention_weight"] == pytest.approx(0.10)
    assert provenance["dclr_search_implementation_version"] == "scope-v2.4-hotfix1-vectorized-local-delta-v1"


def _v242_job(tmp_path) -> SCOPEJobSpec:
    base = _v24_job(tmp_path)
    return replace(
        base,
        hard_realization_mode="degree_clustering_distributional_dclr_feasible",
        training_local_closure_redistribution="disabled",
        output_directory=tmp_path / "scope_v242",
        config_hash="config-v242",
    )


def test_v242_runner_exports_distributional_dclr_evidence(tmp_path) -> None:
    job = _v242_job(tmp_path)
    run_scope_job(job, records=tuple(_rich_record(index) for index in range(8)))

    tensors = torch.load(
        job.output_directory / "generated_graphs.pt",
        map_location="cpu", weights_only=True,
    )
    projection = json.loads(
        (job.output_directory / "projection_evidence.json").read_text()
    )
    provenance = json.loads((job.output_directory / "provenance.json").read_text())

    assert set(tensors["interventions"]) == {
        "density", "degree", "residual_pair", "local_closure"
    }
    assert tensors["target_distributional_local_clustering"].shape == (2, 4, 8)
    assert tensors["realized_distributional_local_clustering"].shape == (2, 4, 8)
    assert projection["hard_realization_mode"] == "degree_clustering_distributional_dclr_feasible"
    assert projection["max_abs_triangle_count_drift"] == 0
    assert (
        projection["mean_distributional_local_closure_error_after"]
        <= projection["mean_distributional_local_closure_error_before"] + 1e-12
    )
    assert provenance["distributional_dclr_implementation_version"] == "scope-v2.4.2-distributional-cdf-local-delta-v1"
    assert provenance["diagnostic_schema_version"] == "scope-v2.4.2-dclr-diagnostics-v2"
    assert projection["diagnostic_schema_version"] == "scope-v2.4.2-dclr-diagnostics-v2"
    assert provenance["training_local_closure_redistribution"] == "disabled"
