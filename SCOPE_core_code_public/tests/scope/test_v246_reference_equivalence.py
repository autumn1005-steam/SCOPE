from __future__ import annotations

import json
from pathlib import Path

import torch

from topogenfound.data.graph_batch import GraphRecord
from topogenfound.scope.decoder import SCOPEConfig
from topogenfound.scope.projection import ProjectionConfig
from topogenfound.scope.telemetry import ExecutionTelemetryConfig, RunTelemetry
from topogenfound.scope.trainer import (
    SCOPETrainingConfig,
    SCOPEDecoderTrainer,
    load_scope_checkpoint,
)


def _records() -> list[GraphRecord]:
    rows = []
    edge_sets = (
        [(0, 1), (1, 2), (2, 3), (3, 0)],
        [(0, 1), (1, 2), (2, 3)],
        [(0, 1), (0, 2), (0, 3)],
        [(0, 1), (1, 2), (2, 0), (2, 3)],
    )
    for index, edges in enumerate(edge_sets):
        adjacency = torch.zeros(4, 4)
        for left, right in edges:
            adjacency[left, right] = 1.0
            adjacency[right, left] = 1.0
        rows.append(
            GraphRecord(
                adjacency,
                torch.ones(4, 1),
                "MUTAG",
                f"MUTAG:{index}",
            )
        )
    return rows


def _config(steps: int) -> SCOPETrainingConfig:
    return SCOPETrainingConfig(
        target_dataset="MUTAG",
        optimizer_steps=steps,
        batch_size=2,
        learning_rate=1e-3,
        seed=42,
        model=SCOPEConfig(
            max_nodes=4,
            node_noise_dim=4,
            context_dim=8,
            node_hidden_dim=8,
            pair_hidden_dim=12,
            projection=ProjectionConfig(
                iterations=64,
                tolerance=2e-3,
            ),
        ),
    )


def _assert_nested_exact(left, right) -> None:
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor)
        assert left.dtype == right.dtype
        assert left.shape == right.shape
        assert torch.equal(left, right)
        return
    if isinstance(left, dict):
        assert isinstance(right, dict)
        assert set(left) == set(right)
        for key in left:
            _assert_nested_exact(left[key], right[key])
        return
    if isinstance(left, (tuple, list)):
        assert isinstance(right, type(left))
        assert len(left) == len(right)
        for lvalue, rvalue in zip(left, right):
            _assert_nested_exact(lvalue, rvalue)
        return
    assert left == right


def _assert_equivalent(tmp_path: Path, *, steps: int) -> None:
    config = _config(steps)
    records = _records()
    reference_path = tmp_path / f"reference_{steps}.pt"
    observed_path = tmp_path / f"observed_{steps}.pt"
    observed_dir = tmp_path / f"observed_run_{steps}"

    reference = SCOPEDecoderTrainer(
        config,
        checkpoint_path=reference_path,
        device="cpu",
    )
    observed = SCOPEDecoderTrainer(
        config,
        checkpoint_path=observed_path,
        device="cpu",
        telemetry=RunTelemetry(
            observed_dir,
            total_steps=config.optimizer_steps,
            config=ExecutionTelemetryConfig(enabled=True),
        ),
    )

    ref = reference.fit(
        records,
        role="fewshot_train",
        resume_from=None,
        stop_after_steps=steps,
    )
    obs = observed.fit(
        records,
        role="fewshot_train",
        resume_from=None,
        stop_after_steps=steps,
    )

    assert ref.batch_sequence_hash == obs.batch_sequence_hash
    assert ref.trace == obs.trace
    assert set(ref.model_state) == set(obs.model_state)
    for name in ref.model_state:
        assert torch.equal(ref.model_state[name], obs.model_state[name])

    ref_checkpoint = load_scope_checkpoint(reference_path)
    obs_checkpoint = load_scope_checkpoint(observed_path)
    for key in (
        "model_state",
        "optimizer_state",
        "optimizer_step",
        "trace",
        "batch_sequence",
        "batch_generator_state",
        "residual_generator_state",
        "node_noise_generator_state",
        "python_rng_state",
        "numpy_rng_state",
        "torch_rng_state",
        "cuda_rng_states",
    ):
        _assert_nested_exact(ref_checkpoint[key], obs_checkpoint[key])

    rows = [
        json.loads(line)
        for line in (observed_dir / "step_trace.jsonl").read_text().splitlines()
    ]
    assert len(rows) == steps
    progress = json.loads((observed_dir / "progress.json").read_text())
    assert progress["status"] == "COMPLETED"
    assert progress["completed_step"] == steps


def test_one_step_telemetry_is_exactly_equivalent(tmp_path: Path) -> None:
    _assert_equivalent(tmp_path, steps=1)


def test_ten_step_telemetry_is_exactly_equivalent(tmp_path: Path) -> None:
    _assert_equivalent(tmp_path, steps=10)
