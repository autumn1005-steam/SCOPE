from pathlib import Path

import torch

from topogenfound.data.graph_batch import GraphRecord
from topogenfound.scope.decoder import SCOPEConfig
from topogenfound.scope.hard_projection import HardProjectionConfig
from topogenfound.scope.projection import ProjectionConfig
from topogenfound.scope.protocol import SCOPEMechanismProtocol, build_scope_jobs, scope_protocol_hash
from topogenfound.scope.trainer import SCOPETrainingConfig, SCOPEDecoderTrainer, load_scope_checkpoint


def _records():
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
        records.append(GraphRecord(adjacency, torch.ones(7, 1), "MUTAG", f"MUTAG:v241:{index}"))
    return records


def test_v241_training_skips_stage_b_but_keeps_soft_local_loss(tmp_path: Path, monkeypatch) -> None:
    from topogenfound.scope import hard_projection as hp

    def forbidden(*args, **kwargs):
        raise AssertionError("DCLR Stage-B must not execute during v2.4.1 training")

    monkeypatch.setattr(hp, "_degree_preserving_local_closure_redistribution", forbidden)
    config = SCOPETrainingConfig(
        target_dataset="MUTAG", optimizer_steps=1, batch_size=2,
        learning_rate=1e-3, seed=42,
        training_local_closure_redistribution=False,
        model=SCOPEConfig(
            max_nodes=7, node_noise_dim=4, context_dim=8,
            node_hidden_dim=8, pair_hidden_dim=12,
            projection=ProjectionConfig(iterations=64, tolerance=2e-3),
            hard_projection=HardProjectionConfig(
                mode="degree_clustering_dclr_feasible",
                local_closure_swap_rounds=2,
                local_closure_candidate_edges=32,
            ),
        ),
    )
    path = tmp_path / "scope_v241.pt"
    result = SCOPEDecoderTrainer(config, checkpoint_path=path).fit(
        _records(), role="fewshot_train", resume_from=None
    )
    payload = load_scope_checkpoint(path)
    assert payload["schema_version"] == 10
    assert payload["model_family"] == "scope_v2_4_1_dclr_train_stage_a"
    assert result.trace[0]["local_closure"] >= 0.0
    assert result.trace[0]["grad_local_closure_profile"] > 0.0


def test_v241_protocol_is_new_while_v233_and_v24_hashes_stay_frozen(tmp_path: Path) -> None:
    v233 = SCOPEMechanismProtocol.from_yaml(Path("configs/scope_target_only.yaml"))
    v24 = SCOPEMechanismProtocol.from_yaml(Path("configs/scope_target_only_v24.yaml"))
    v241 = SCOPEMechanismProtocol.from_yaml(Path("configs/scope_target_only_v241.yaml"))
    assert scope_protocol_hash(v233) == "ab3c4d868f81568b950532397e88033487eb064b34fa56e35f58d9a6b12c127c"
    assert scope_protocol_hash(v24) == "10e9d20c195ac58933b09ed628f5bcfb671f9a83c2edcc884025a7ca11fbb4a9"
    assert scope_protocol_hash(v241) == "89f776621debd1fcf33e35e9d46926d38db7fe54ffb763d353712e9bfb303d7c"
    assert v241.training_local_closure_redistribution == "disabled"
    jobs = build_scope_jobs(v241, data_root=Path("data/tu"), output_root=tmp_path / "v241")
    assert all(job.training_local_closure_redistribution == "disabled" for job in jobs)
