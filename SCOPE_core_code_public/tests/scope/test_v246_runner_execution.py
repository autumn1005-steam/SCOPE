from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import torch

from topogenfound.data.graph_batch import GraphRecord
from topogenfound.scope.protocol import SCOPEJobSpec, scope_job_config_hash
from topogenfound.scope.runner import SCOPEExecutionOptions, run_scope_job


def _record(index: int) -> GraphRecord:
    nodes = 5
    adjacency = torch.zeros(nodes, nodes)
    for node in range(nodes - 1):
        adjacency[node, node + 1] = 1.0
        adjacency[node + 1, node] = 1.0
    return GraphRecord(
        adjacency,
        torch.ones(nodes, 1),
        "AIDS",
        f"AIDS:{index}",
    )


def _job(tmp_path: Path) -> SCOPEJobSpec:
    base = SCOPEJobSpec(
        target="AIDS",
        ratio=0.10,
        seed=42,
        method="scope_target_only",
        optimizer_steps=2,
        batch_size=4,
        learning_rate=0.001,
        generated_graphs=2,
        threshold=0.5,
        evaluation_degree_width=512,
        projection_iterations=32,
        projection_max_iterations=256,
        projection_check_interval=8,
        projection_damping=0.5,
        projection_max_dual_step=5.0,
        projection_continuation_min_step=0.0009765625,
        projection_continuation_max_attempts=256,
        projection_continuation_min_iterations=8,
        projection_tolerance=0.002,
        hard_realization_mode="degree_clustering_feasible",
        hard_triangle_swap_rounds=32,
        hard_triangle_candidate_edges=64,
        hard_affinity_swap_rounds=4,
        hard_affinity_candidate_edges=32,
        data_root=tmp_path / "unused",
        output_directory=tmp_path / "scope_v246_runner",
        paired_cell_identity="cell",
        protocol_hash="v246-test-protocol",
        config_hash="",
    )
    return replace(base, config_hash=scope_job_config_hash(base))


def test_runner_execution_options_are_observable_but_not_scientific(tmp_path: Path) -> None:
    job = _job(tmp_path)
    scientific_hash_before = scope_job_config_hash(job)
    assert scientific_hash_before == job.config_hash

    run_scope_job(
        job,
        records=tuple(_record(index) for index in range(8)),
        execution_options=SCOPEExecutionOptions(
            telemetry_enabled=True,
            checkpoint_interval_steps=1,
            projection_failure_capture_enabled=True,
        ),
    )

    scientific_hash_after = scope_job_config_hash(job)
    assert scientific_hash_after == scientific_hash_before

    progress = json.loads((job.output_directory / "progress.json").read_text())
    assert progress["status"] == "COMPLETED"
    assert progress["completed_step"] == 2

    rows = [
        json.loads(line)
        for line in (job.output_directory / "step_trace.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 2
    assert [row["step"] for row in rows] == [1, 2]

    checkpoints = job.output_directory / "checkpoints"
    assert (checkpoints / "checkpoint_step_0001.pt").is_file()
    assert (checkpoints / "checkpoint_step_0002.pt").is_file()
    manifest = json.loads((checkpoints / "latest_checkpoint.json").read_text())
    assert manifest["step"] == 2

    projection_trace = job.output_directory / "projection_trace.jsonl"
    assert projection_trace.is_file()
    projection_rows = [
        json.loads(line)
        for line in projection_trace.read_text().splitlines()
    ]
    assert projection_rows
    assert all(row["status"] == "PASS" for row in projection_rows)
