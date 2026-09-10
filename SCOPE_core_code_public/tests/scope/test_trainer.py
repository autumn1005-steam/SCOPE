from __future__ import annotations

import io
from pathlib import Path

import pytest
import torch

from topogenfound.data.graph_batch import GraphRecord
from topogenfound.scope.decoder import SCOPEConfig
from topogenfound.scope.projection import ProjectionConfig, ProjectionConvergenceError
from topogenfound.scope.trainer import (
    SCOPETrainingConfig,
    SCOPEDecoderTrainer,
    load_scope_checkpoint,
    scope_training_config_hash,
)


def _records() -> list[GraphRecord]:
    rows = []
    for index, edges in enumerate(([(0, 1), (1, 2), (2, 3), (3, 0)], [(0, 1), (1, 2), (2, 3)], [(0, 1), (0, 2), (0, 3)], [(0, 1), (1, 2), (2, 0), (2, 3)])):
        adjacency = torch.zeros(4, 4)
        for left, right in edges:
            adjacency[left, right] = adjacency[right, left] = 1.0
        rows.append(GraphRecord(adjacency, torch.ones(4, 1), "MUTAG", f"MUTAG:{index}"))
    return rows


def _config(steps: int = 7, seed: int = 42) -> SCOPETrainingConfig:
    return SCOPETrainingConfig(
        target_dataset="MUTAG",
        optimizer_steps=steps,
        batch_size=2,
        learning_rate=1e-3,
        seed=seed,
        model=SCOPEConfig(
            max_nodes=4,
            node_noise_dim=4,
            context_dim=8,
            node_hidden_dim=8,
            pair_hidden_dim=12,
            projection=ProjectionConfig(iterations=64, tolerance=2e-3),
        ),
    )


def _state_bytes(state: dict[str, torch.Tensor]) -> bytes:
    stream = io.BytesIO()
    torch.save(state, stream)
    return stream.getvalue()


def test_trainer_rejects_non_fewshot_and_runs_exact_budget(tmp_path: Path) -> None:
    trainer = SCOPEDecoderTrainer(_config(), checkpoint_path=tmp_path / "scope.pt")
    with pytest.raises(ValueError, match="fewshot_train"):
        trainer.fit(_records(), role="source_train", resume_from=None)
    result = trainer.fit(_records(), role="fewshot_train", resume_from=None)
    assert result.optimizer_step == 7
    assert result.validation_access_count == result.test_access_count == 0
    assert result.source_access_count == 0
    assert len(result.trace) == 7


def test_resume_is_byte_identical(tmp_path: Path) -> None:
    continuous = SCOPEDecoderTrainer(_config(steps=12), checkpoint_path=tmp_path / "continuous.pt").fit(
        _records(), role="fewshot_train", resume_from=None
    )
    checkpoint = tmp_path / "resumed.pt"
    SCOPEDecoderTrainer(_config(steps=12), checkpoint_path=checkpoint).fit(
        _records(), role="fewshot_train", resume_from=None, stop_after_steps=5
    )
    resumed = SCOPEDecoderTrainer(_config(steps=12), checkpoint_path=checkpoint).fit(
        _records(), role="fewshot_train", resume_from=checkpoint
    )
    assert _state_bytes(continuous.model_state) == _state_bytes(resumed.model_state)
    assert continuous.batch_sequence_hash == resumed.batch_sequence_hash
    assert continuous.trace == resumed.trace


def test_checkpoint_load_is_weights_only_and_schema_closed(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "scope.pt"
    SCOPEDecoderTrainer(_config(steps=2), checkpoint_path=path).fit(
        _records(), role="fewshot_train", resume_from=None
    )
    original = torch.load
    calls = []
    def observed(*args, **kwargs):
        calls.append(kwargs.get("weights_only"))
        return original(*args, **kwargs)
    monkeypatch.setattr(torch, "load", observed)
    payload = load_scope_checkpoint(path)
    assert calls == [True]
    assert payload["schema_version"] == 8
    assert payload["model_family"] == "scope_v2_3_3_symmetry_preserving_projection"
    monkeypatch.setattr(torch, "load", original)
    payload.pop("node_noise_generator_state")
    torch.save(payload, path)
    with pytest.raises(ValueError, match="schema"):
        load_scope_checkpoint(path)


def test_fit_does_not_consume_implicit_global_rng(tmp_path: Path) -> None:
    trainer = SCOPEDecoderTrainer(_config(steps=2), checkpoint_path=tmp_path / "scope.pt")
    before = torch.random.get_rng_state().clone()
    trainer.fit(_records(), role="fewshot_train", resume_from=None)
    assert torch.equal(before, torch.random.get_rng_state())


def test_config_hash_is_sensitive_and_no_source_identity_is_serialized() -> None:
    assert scope_training_config_hash(_config(seed=42)) != scope_training_config_hash(_config(seed=43))
    assert "source" not in scope_training_config_hash(_config()).lower()


def test_projection_failure_produces_no_checkpoint(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "scope.pt"
    trainer = SCOPEDecoderTrainer(_config(steps=2), checkpoint_path=path)
    def fail(*args, **kwargs):
        raise ProjectionConvergenceError(torch.tensor([1.0]), 1e-3)
    monkeypatch.setattr(trainer.model.projection, "forward", fail)
    with pytest.raises(ProjectionConvergenceError):
        trainer.fit(_records(), role="fewshot_train", resume_from=None)
    assert not path.exists()


def test_trainer_activates_all_identifiability_terms(tmp_path: Path) -> None:
    result = SCOPEDecoderTrainer(
        _config(steps=1), checkpoint_path=tmp_path / "scope.pt"
    ).fit(_records(), role="fewshot_train", resume_from=None)
    row = result.trace[0]
    assert row["intervention"] > 0.0
    assert row["residual_locality"] > 0.0
    assert row["grad_density_intervention"] > 0.0
    assert row["grad_degree_intervention"] > 0.0
    assert row["grad_residual_locality"] > 0.0


def test_v24_trainer_hashes_local_controls_and_uses_new_checkpoint_identity(tmp_path: Path) -> None:
    from topogenfound.scope.hard_projection import HardProjectionConfig

    edges = [
        (0, 1), (0, 2), (0, 3), (0, 6),
        (1, 3), (1, 4), (1, 5), (1, 6),
        (2, 5), (2, 6), (3, 6), (4, 5), (5, 6),
    ]
    records = []
    for index in range(2):
        adjacency = torch.zeros(7, 7)
        for left, right in edges:
            adjacency[left, right] = adjacency[right, left] = 1.0
        if index == 1:
            permutation = torch.tensor([4, 2, 6, 0, 5, 1, 3])
            adjacency = adjacency[permutation][:, permutation]
        records.append(GraphRecord(adjacency, torch.ones(7, 1), "MUTAG", f"MUTAG:v24:{index}"))

    config = SCOPETrainingConfig(
        target_dataset="MUTAG",
        optimizer_steps=1,
        batch_size=2,
        learning_rate=1e-3,
        seed=42,
        model=SCOPEConfig(
            max_nodes=7,
            node_noise_dim=4,
            context_dim=8,
            node_hidden_dim=8,
            pair_hidden_dim=12,
            projection=ProjectionConfig(iterations=64, tolerance=2e-3),
            hard_projection=HardProjectionConfig(
                mode="degree_clustering_dclr_feasible",
                local_closure_swap_rounds=2,
                local_closure_candidate_edges=32,
            ),
        ),
    )
    path = tmp_path / "scope_v24.pt"
    result = SCOPEDecoderTrainer(config, checkpoint_path=path).fit(
        records, role="fewshot_train", resume_from=None
    )
    payload = load_scope_checkpoint(path)
    assert payload["schema_version"] == 9
    assert payload["model_family"] == "scope_v2_4_dclr"
    assert result.trace[0]["local_closure"] >= 0.0
    assert result.trace[0]["grad_local_closure_profile"] > 0.0
    if "local_closure_intervention" in result.trace[0]:
        assert result.trace[0]["local_closure_intervention"] >= 0.0

def test_v233_checkpoint_identity_remains_unchanged_after_v24_addition(tmp_path: Path) -> None:
    path = tmp_path / "scope_v233.pt"
    SCOPEDecoderTrainer(_config(steps=1), checkpoint_path=path).fit(
        _records(), role="fewshot_train", resume_from=None
    )
    payload = load_scope_checkpoint(path)
    assert payload["schema_version"] == 8
    assert payload["model_family"] == "scope_v2_3_3_symmetry_preserving_projection"
