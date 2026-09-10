from __future__ import annotations

import json
from pathlib import Path

import torch
import pytest

from topogenfound.data.graph_batch import GraphRecord
from topogenfound.scope.decoder import SCOPEConfig
from topogenfound.scope.projection import (
    ProjectionConfig,
    ProjectionConvergenceError,
)
from topogenfound.scope.projection_failure_capture import (
    ProjectionFailureCapture,
    ProjectionFailureCaptureConfig,
)
from topogenfound.scope.trainer import (
    SCOPETrainingConfig,
    SCOPEDecoderTrainer,
    load_scope_checkpoint,
)


def _records() -> list[GraphRecord]:
    edge_sets = (
        [(0, 1), (1, 2), (2, 3), (3, 0)],
        [(0, 1), (1, 2), (2, 3)],
        [(0, 1), (0, 2), (0, 3)],
        [(0, 1), (1, 2), (2, 0), (2, 3)],
    )
    rows: list[GraphRecord] = []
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


def _config(
    steps: int,
    *,
    force_projection_failure: bool = False,
) -> SCOPETrainingConfig:
    projection = (
        ProjectionConfig(
            iterations=1,
            max_iterations=1,
            check_interval=1,
            tolerance=1e-12,
        )
        if force_projection_failure
        else ProjectionConfig(
            iterations=64,
            tolerance=2e-3,
        )
    )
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
            projection=projection,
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


def test_projection_failure_capture_saves_immutable_replay_packet(
    tmp_path: Path,
) -> None:
    config = _config(1, force_projection_failure=True)
    capture_root = tmp_path / "capture"

    trainer = SCOPEDecoderTrainer(
        config,
        checkpoint_path=tmp_path / "failed.pt",
        device="cpu",
        projection_failure_capture=ProjectionFailureCapture(
            capture_root,
            config=ProjectionFailureCaptureConfig(enabled=True),
            protocol_hash="v246-test",
        ),
    )

    with pytest.raises(ProjectionConvergenceError):
        trainer.fit(
            _records(),
            role="fewshot_train",
            resume_from=None,
            stop_after_steps=1,
        )

    packet_path = capture_root / "projection_failure_input.pt"
    metadata_path = capture_root / "projection_failure.json"

    assert packet_path.is_file()
    assert metadata_path.is_file()

    packet = torch.load(
        packet_path,
        map_location="cpu",
        weights_only=True,
    )
    metadata = json.loads(metadata_path.read_text())

    assert packet["schema_version"] == "scope-projection-failure-input-v1"
    assert packet["step"] == 1
    assert packet["role"].startswith("forward_")
    assert packet["batch_graph_ids"]
    assert packet["raw_logits"].ndim == 3
    assert packet["target_degrees"].ndim == 2
    assert packet["node_mask"].ndim == 2
    assert packet["projection_config"]["tolerance"] == 1e-12

    assert metadata["error_type"] == "ProjectionConvergenceError"
    assert metadata["step"] == 1
    assert metadata["failure_row"] is not None
    assert metadata["failure_graph_id"] in packet["batch_graph_ids"]
    assert metadata["packet_sha256"]

    trace_rows = [
        json.loads(line)
        for line in (capture_root / "projection_trace.jsonl")
        .read_text()
        .splitlines()
    ]
    assert trace_rows[-1]["status"] == "FAILED"
    assert trace_rows[-1]["role"] == packet["role"]


def test_projection_capture_is_exactly_equivalent_when_no_failure(
    tmp_path: Path,
) -> None:
    config = _config(10)
    records = _records()

    reference_path = tmp_path / "reference.pt"
    observed_path = tmp_path / "observed.pt"

    reference = SCOPEDecoderTrainer(
        config,
        checkpoint_path=reference_path,
        device="cpu",
    )
    observed = SCOPEDecoderTrainer(
        config,
        checkpoint_path=observed_path,
        device="cpu",
        projection_failure_capture=ProjectionFailureCapture(
            tmp_path / "capture_success",
            config=ProjectionFailureCaptureConfig(enabled=True),
            protocol_hash="v246-test",
        ),
    )

    ref = reference.fit(
        records,
        role="fewshot_train",
        resume_from=None,
        stop_after_steps=10,
    )
    obs = observed.fit(
        records,
        role="fewshot_train",
        resume_from=None,
        stop_after_steps=10,
    )

    assert ref.batch_sequence_hash == obs.batch_sequence_hash
    assert ref.trace == obs.trace
    assert set(ref.model_state) == set(obs.model_state)
    for name in ref.model_state:
        assert torch.equal(ref.model_state[name], obs.model_state[name])

    left = load_scope_checkpoint(reference_path)
    right = load_scope_checkpoint(observed_path)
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
        _assert_nested_exact(left[key], right[key])

    projection_trace = (
        tmp_path / "capture_success" / "projection_trace.jsonl"
    )
    assert projection_trace.is_file()
    rows = [
        json.loads(line)
        for line in projection_trace.read_text().splitlines()
    ]
    assert len(rows) >= 50
    assert all(row["status"] == "PASS" for row in rows)
