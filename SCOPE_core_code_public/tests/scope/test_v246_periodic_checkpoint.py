from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from topogenfound.data.graph_batch import GraphRecord
from topogenfound.scope.checkpointing import (
    PeriodicCheckpointConfig,
    PeriodicCheckpointManager,
)
from topogenfound.scope.decoder import SCOPEConfig
from topogenfound.scope.projection import ProjectionConfig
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


def _assert_final_exact(continuous, resumed, continuous_path: Path, resumed_path: Path) -> None:
    assert continuous.optimizer_step == resumed.optimizer_step
    assert continuous.batch_sequence_hash == resumed.batch_sequence_hash
    assert continuous.trace == resumed.trace
    assert set(continuous.model_state) == set(resumed.model_state)
    for name in continuous.model_state:
        assert torch.equal(continuous.model_state[name], resumed.model_state[name])

    left = load_scope_checkpoint(continuous_path)
    right = load_scope_checkpoint(resumed_path)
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


def test_periodic_checkpoint_manager_uses_numbered_immutable_paths(tmp_path: Path) -> None:
    manager = PeriodicCheckpointManager(
        tmp_path,
        config=PeriodicCheckpointConfig(enabled=True, interval_steps=50),
    )
    assert manager.should_checkpoint(49) is False
    assert manager.should_checkpoint(50) is True
    assert manager.checkpoint_path(50).name == "checkpoint_step_0050.pt"

    path = manager.save(step=50, payload={"value": torch.tensor([1, 2, 3])})
    manifest = json.loads((tmp_path / "latest_checkpoint.json").read_text())
    expected_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert manifest == {
        "path": str(path),
        "sha256": expected_sha,
        "step": 50,
    }

    try:
        manager.save(step=50, payload={"value": torch.tensor([4])})
    except FileExistsError:
        pass
    else:
        raise AssertionError("periodic checkpoints must be immutable")


def test_trainer_writes_periodic_checkpoints_at_exact_completed_steps(tmp_path: Path) -> None:
    manager = PeriodicCheckpointManager(
        tmp_path / "checkpoints",
        config=PeriodicCheckpointConfig(enabled=True, interval_steps=2),
    )
    final_path = tmp_path / "final.pt"
    trainer = SCOPEDecoderTrainer(
        _config(5),
        checkpoint_path=final_path,
        device="cpu",
        periodic_checkpoint_manager=manager,
    )
    trainer.fit(
        _records(),
        role="fewshot_train",
        resume_from=None,
        stop_after_steps=5,
    )

    step2 = tmp_path / "checkpoints" / "checkpoint_step_0002.pt"
    step4 = tmp_path / "checkpoints" / "checkpoint_step_0004.pt"
    assert step2.is_file()
    assert step4.is_file()
    assert final_path.is_file()
    assert load_scope_checkpoint(step2)["optimizer_step"] == 2
    assert load_scope_checkpoint(step4)["optimizer_step"] == 4


def test_resume_5_plus_5_matches_continuous_10_exactly(tmp_path: Path) -> None:
    config = _config(10)
    records = _records()

    continuous_path = tmp_path / "continuous10.pt"
    continuous = SCOPEDecoderTrainer(
        config,
        checkpoint_path=continuous_path,
        device="cpu",
    ).fit(records, role="fewshot_train", resume_from=None, stop_after_steps=10)

    manager = PeriodicCheckpointManager(
        tmp_path / "split5_checkpoints",
        config=PeriodicCheckpointConfig(enabled=True, interval_steps=5),
    )
    first_path = tmp_path / "split5_final.pt"
    SCOPEDecoderTrainer(
        config,
        checkpoint_path=first_path,
        device="cpu",
        periodic_checkpoint_manager=manager,
    ).fit(records, role="fewshot_train", resume_from=None, stop_after_steps=5)

    resume_from = tmp_path / "split5_checkpoints" / "checkpoint_step_0005.pt"
    assert resume_from.is_file()
    resumed_path = tmp_path / "resumed10.pt"
    resumed = SCOPEDecoderTrainer(
        config,
        checkpoint_path=resumed_path,
        device="cpu",
    ).fit(records, role="fewshot_train", resume_from=resume_from, stop_after_steps=10)

    _assert_final_exact(continuous, resumed, continuous_path, resumed_path)


def test_resume_50_plus_50_matches_continuous_100_exactly(tmp_path: Path) -> None:
    config = _config(100)
    records = _records()

    continuous_path = tmp_path / "continuous100.pt"
    continuous = SCOPEDecoderTrainer(
        config,
        checkpoint_path=continuous_path,
        device="cpu",
    ).fit(records, role="fewshot_train", resume_from=None, stop_after_steps=100)

    manager = PeriodicCheckpointManager(
        tmp_path / "split50_checkpoints",
        config=PeriodicCheckpointConfig(enabled=True, interval_steps=50),
    )
    SCOPEDecoderTrainer(
        config,
        checkpoint_path=tmp_path / "split50_final.pt",
        device="cpu",
        periodic_checkpoint_manager=manager,
    ).fit(records, role="fewshot_train", resume_from=None, stop_after_steps=50)

    resume_from = tmp_path / "split50_checkpoints" / "checkpoint_step_0050.pt"
    assert resume_from.is_file()
    resumed_path = tmp_path / "resumed100.pt"
    resumed = SCOPEDecoderTrainer(
        config,
        checkpoint_path=resumed_path,
        device="cpu",
    ).fit(records, role="fewshot_train", resume_from=resume_from, stop_after_steps=100)

    _assert_final_exact(continuous, resumed, continuous_path, resumed_path)
